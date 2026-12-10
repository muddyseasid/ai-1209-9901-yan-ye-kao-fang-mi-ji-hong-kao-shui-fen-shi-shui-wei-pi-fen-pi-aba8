"""SQLite WAL persistence for curing rule versions, idempotent batches, and rollbacks."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
import time
from typing import Dict, Iterator, List, Tuple

from flue_cure_align.barn_rack_intake.contracts import VALID_ZONES
from flue_cure_align.curing_ckpt_wal.contracts import (
    ActiveCheckpointRecord,
    AuditSnapshot,
    BatchCommitReceipt,
    OptimisticLockConflictError,
    RetractionReceipt,
    RuleNotFoundError,
)
from flue_cure_align.damper_grad_step.contracts import DamperControlState
from flue_cure_align.exhaust_resume_guard.contracts import (
    ExhaustGuardState,
    ExhaustMode,
    ExhaustResumeDecision,
)
from flue_cure_align.exhaust_resume_guard.service import initial_guard_state
from flue_cure_align.flue_zone_reduce.contracts import (
    RuleVersionMismatchError,
    ShardZoneContribution,
    ZoneFixedAccumulator,
    ZoneReductionState,
)
from flue_cure_align.flue_zone_reduce.service import compute_state_digest, empty_reduction_state
from flue_cure_align.scald_drift_gate.contracts import CuringCurveRule

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS barn_rules ("
    "rule_version INTEGER PRIMARY KEY, stage_name TEXT NOT NULL, target_dry_c REAL NOT NULL, "
    "target_wet_c REAL NOT NULL, target_loss_rate REAL NOT NULL, scald_temp_limit_c REAL NOT NULL, "
    "scald_wet_limit_c REAL NOT NULL, green_fix_min_c REAL NOT NULL, soft_drift_threshold REAL NOT NULL, "
    "quarantine_threshold REAL NOT NULL, weight_temperature REAL NOT NULL, "
    "is_active INTEGER NOT NULL DEFAULT 0, lock_version INTEGER NOT NULL DEFAULT 1, created_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cure_batches ("
    "batch_key TEXT PRIMARY KEY, rule_version INTEGER NOT NULL, watermark_ts INTEGER NOT NULL, "
    "active_samples INTEGER NOT NULL, masked_samples INTEGER NOT NULL, quarantined_shards_json TEXT NOT NULL, "
    "checkpoint_digest TEXT NOT NULL, status TEXT NOT NULL, committed_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS zone_checkpoints ("
    "checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version INTEGER NOT NULL, lock_version INTEGER NOT NULL, "
    "watermark_ts INTEGER NOT NULL, canonical_digest TEXT NOT NULL, reduction_state_json TEXT NOT NULL, "
    "damper_state_json TEXT NOT NULL, quarantined_shards_json TEXT NOT NULL, "
    "is_current INTEGER NOT NULL DEFAULT 1, updated_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS retraction_log ("
    "retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, shard_id TEXT NOT NULL, rule_version INTEGER NOT NULL, "
    "prev_digest TEXT NOT NULL, new_digest TEXT NOT NULL, reason TEXT NOT NULL, retracted_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS exhaust_decision_log ("
    "decision_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version INTEGER NOT NULL, lock_version INTEGER NOT NULL, "
    "mode TEXT NOT NULL, blocking_reasons_json TEXT NOT NULL, trusted_total_samples INTEGER NOT NULL, "
    "excluded_quarantined_samples INTEGER NOT NULL, quarantined_shards_json TEXT NOT NULL, "
    "zone_basis_json TEXT NOT NULL, checkpoint_digest TEXT NOT NULL, trigger_source TEXT NOT NULL, "
    "decided_ts INTEGER NOT NULL)",
)


def _column_names(cur: sqlite3.Cursor, table: str) -> set[str]:
    return {str(row[1]) for row in cur.execute(f"PRAGMA table_info({table})").fetchall()}


def default_curing_rule(rule_version: int = 1) -> CuringCurveRule:
    """Return baseline yellow-leaf curing stage curve rule."""
    return CuringCurveRule(
        rule_version=rule_version, stage_name="yellowing_stage_v1",
        target_dry_c=42.0, target_wet_c=37.0, target_loss_rate=1.8,
        scald_temp_limit_c=68.0, scald_wet_limit_c=43.0, green_fix_min_c=34.0,
        soft_drift_threshold=4.0, quarantine_threshold=12.0, weight_temperature=2.0,
    )


def _acc_to_dict(acc: ZoneFixedAccumulator | ShardZoneContribution) -> dict:
    return {
        "n": acc.active_count, "loss": str(acc.sum_loss_rate_q),
        "dry": str(acc.sum_dry_bulb_q), "wet": str(acc.sum_wet_bulb_q),
        "dep": str(acc.sum_depression_q), "moist": str(acc.sum_moisture_q),
    }


def _serialize_reduction(state: ZoneReductionState) -> str:
    payload = {
        "rv": state.rule_version, "retracted": list(state.retracted_shards),
        "zones": {z: _acc_to_dict(state.zone_accumulators[z]) for z in VALID_ZONES},
        "shards": [{"sid": c.shard_id, "z": c.zone, **_acc_to_dict(c)} for (_, _), c in sorted(state.shard_contributions.items())],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _deserialize_reduction(raw_json: str) -> ZoneReductionState:
    data = json.loads(raw_json)
    rv = int(data["rv"])
    zones = {
        z: ZoneFixedAccumulator(
            zone=z, rule_version=rv, active_count=int(d["n"]), sum_loss_rate_q=int(d["loss"]),
            sum_dry_bulb_q=int(d["dry"]), sum_wet_bulb_q=int(d["wet"]),
            sum_depression_q=int(d["dep"]), sum_moisture_q=int(d["moist"]),
        )
        for z, d in data["zones"].items()
    }
    shards: Dict[Tuple[str, str], ShardZoneContribution] = {}
    for s in data.get("shards", []):
        c = ShardZoneContribution(
            shard_id=str(s["sid"]), zone=str(s["z"]), rule_version=rv, active_count=int(s["n"]),
            sum_loss_rate_q=int(s["loss"]), sum_dry_bulb_q=int(s["dry"]), sum_wet_bulb_q=int(s["wet"]),
            sum_depression_q=int(s["dep"]), sum_moisture_q=int(s["moist"]),
        )
        shards[(c.shard_id, c.zone)] = c
    return ZoneReductionState(
        rule_version=rv, zone_accumulators=zones, shard_contributions=shards,
        retracted_shards=tuple(data.get("retracted", [])), canonical_digest=compute_state_digest(rv, zones),
    )


def _serialize_damper(state: DamperControlState) -> str:
    return json.dumps(
        {"rv": state.rule_version, "step": state.step_index, "in": state.intake_damper_pct, "ex": state.exhaust_damper_pct, "fan": state.fan_hz_offset},
        sort_keys=True, separators=(",", ":"),
    )


def _deserialize_damper(raw_json: str) -> DamperControlState:
    d = json.loads(raw_json)
    return DamperControlState(
        rule_version=int(d["rv"]), step_index=int(d["step"]),
        intake_damper_pct=float(d["in"]), exhaust_damper_pct=float(d["ex"]), fan_hz_offset=float(d["fan"]),
    )


def _serialize_guard(state: ExhaustGuardState) -> str:
    return json.dumps(
        {
            "rv": state.rule_version, "mode": state.mode.value,
            "reasons": list(state.blocking_reasons), "evals": state.evaluation_count,
            "suspends": state.suspend_count, "last": state.last_decision_reason,
        },
        sort_keys=True, separators=(",", ":"),
    )


def _deserialize_guard(raw_json: str | None, rule_version: int) -> ExhaustGuardState:
    if not raw_json:
        return initial_guard_state(rule_version)
    d = json.loads(raw_json)
    return ExhaustGuardState(
        rule_version=int(d["rv"]), mode=ExhaustMode(str(d["mode"])),
        blocking_reasons=tuple(str(r) for r in d.get("reasons", [])),
        evaluation_count=int(d.get("evals", 0)), suspend_count=int(d.get("suspends", 0)),
        last_decision_reason=str(d.get("last", "")),
    )


def _serialize_decision(decision: ExhaustResumeDecision) -> str:
    return json.dumps(
        {
            "rv": decision.rule_version, "mode": decision.mode.value,
            "reasons": list(decision.blocking_reasons),
            "trusted_total": decision.trusted_total_samples,
            "excluded_total": decision.excluded_quarantined_samples,
            "quarantined": list(decision.quarantined_shards),
            "target_loss": decision.target_loss_rate,
            "min_trusted": decision.min_trusted_samples,
            "band_ratio": decision.loss_band_ratio,
            "digest": decision.decided_from_digest,
            "zones": {
                z: {
                    "trusted_count": b.trusted_count, "excluded_count": b.excluded_count,
                    "mean_loss_rate": b.mean_loss_rate, "mean_dry_bulb_c": b.mean_dry_bulb_c,
                    "mean_wet_bulb_c": b.mean_wet_bulb_c,
                    "lower_loss_band": b.lower_loss_band, "upper_loss_band": b.upper_loss_band,
                    "in_loss_band": b.in_loss_band, "alert_kind": b.alert_kind,
                }
                for z, b in sorted(decision.zone_basis.items())
            },
        },
        sort_keys=True, separators=(",", ":"),
    )


class CuringCheckpointWalStore:
    """Thread-safe SQLite WAL store for curing curve versions and batch checkpoints."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def _init_schema(self) -> str:
        with self._lock:
            cur = self._conn.cursor()
            row = cur.execute("PRAGMA journal_mode=WAL").fetchone()
            mode = str(row[0]).lower() if row else "memory"
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA busy_timeout=5000")
        with self._immediate_tx() as cur:
            for ddl in _SCHEMA_SQL:
                cur.execute(ddl)
            # Migrate pre-resume-guard databases: add the guard column in place.
            if "exhaust_guard_json" not in _column_names(cur, "zone_checkpoints"):
                cur.execute("ALTER TABLE zone_checkpoints ADD COLUMN exhaust_guard_json TEXT")
            if cur.execute("SELECT COUNT(*) FROM barn_rules").fetchone()[0] == 0:
                self._insert_rule(cur, default_curing_rule(1), is_active=1, lock_version=1)
                self._insert_ckpt(
                    cur, 1, 1, 0, empty_reduction_state(1), DamperControlState(1),
                    initial_guard_state(1), (),
                )
        return mode

    @staticmethod
    def _insert_rule(cur: sqlite3.Cursor, rule: CuringCurveRule, is_active: int, lock_version: int) -> None:
        cur.execute(
            "INSERT INTO barn_rules VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                rule.rule_version, rule.stage_name, rule.target_dry_c, rule.target_wet_c,
                rule.target_loss_rate, rule.scald_temp_limit_c, rule.scald_wet_limit_c,
                rule.green_fix_min_c, rule.soft_drift_threshold, rule.quarantine_threshold,
                rule.weight_temperature, is_active, lock_version, int(time.time()),
            ),
        )

    @staticmethod
    def _insert_ckpt(
        cur: sqlite3.Cursor, rv: int, lock_ver: int, watermark_ts: int,
        red: ZoneReductionState, damper: DamperControlState,
        guard: ExhaustGuardState, quarantined: Tuple[str, ...],
    ) -> None:
        cur.execute("UPDATE zone_checkpoints SET is_current = 0 WHERE is_current = 1")
        cur.execute(
            "INSERT INTO zone_checkpoints (rule_version, lock_version, watermark_ts, canonical_digest, "
            "reduction_state_json, damper_state_json, quarantined_shards_json, exhaust_guard_json, "
            "is_current, updated_ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
            (rv, lock_ver, watermark_ts, red.canonical_digest, _serialize_reduction(red),
             _serialize_damper(damper), json.dumps(list(quarantined)), _serialize_guard(guard),
             int(time.time())),
        )

    def _record_decision(
        self, cur: sqlite3.Cursor, lock_ver: int, decision: ExhaustResumeDecision,
        trigger_source: str,
    ) -> None:
        cur.execute(
            "INSERT INTO exhaust_decision_log (rule_version, lock_version, mode, blocking_reasons_json, "
            "trusted_total_samples, excluded_quarantined_samples, quarantined_shards_json, zone_basis_json, "
            "checkpoint_digest, trigger_source, decided_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                decision.rule_version, lock_ver, decision.mode.value,
                json.dumps(list(decision.blocking_reasons)), decision.trusted_total_samples,
                decision.excluded_quarantined_samples, json.dumps(list(decision.quarantined_shards)),
                _serialize_decision(decision), decision.decided_from_digest, trigger_source,
                int(time.time()),
            ),
        )

    @staticmethod
    def _row_to_rule(r: sqlite3.Row) -> CuringCurveRule:
        return CuringCurveRule(
            rule_version=int(r["rule_version"]), stage_name=str(r["stage_name"]),
            target_dry_c=float(r["target_dry_c"]), target_wet_c=float(r["target_wet_c"]),
            target_loss_rate=float(r["target_loss_rate"]), scald_temp_limit_c=float(r["scald_temp_limit_c"]),
            scald_wet_limit_c=float(r["scald_wet_limit_c"]), green_fix_min_c=float(r["green_fix_min_c"]),
            soft_drift_threshold=float(r["soft_drift_threshold"]), quarantine_threshold=float(r["quarantine_threshold"]),
            weight_temperature=float(r["weight_temperature"]),
        )

    def load_active_checkpoint(self) -> ActiveCheckpointRecord:
        with self._lock:
            rule_row = self._conn.execute("SELECT * FROM barn_rules WHERE is_active = 1 LIMIT 1").fetchone()
            ckpt_row = self._conn.execute("SELECT * FROM zone_checkpoints WHERE is_current = 1 ORDER BY checkpoint_id DESC LIMIT 1").fetchone()
            if rule_row is None or ckpt_row is None:
                raise RuleNotFoundError("Active curing rule or checkpoint not found")
            return ActiveCheckpointRecord(
                rule=self._row_to_rule(rule_row), lock_version=int(ckpt_row["lock_version"]),
                watermark_ts=int(ckpt_row["watermark_ts"]),
                reduction_state=_deserialize_reduction(str(ckpt_row["reduction_state_json"])),
                damper_state=_deserialize_damper(str(ckpt_row["damper_state_json"])),
                exhaust_guard_state=_deserialize_guard(
                    ckpt_row["exhaust_guard_json"] if "exhaust_guard_json" in ckpt_row.keys() else None,
                    int(rule_row["rule_version"]),
                ),
                quarantined_shards=tuple(json.loads(str(ckpt_row["quarantined_shards_json"]))),
                canonical_digest=str(ckpt_row["canonical_digest"]),
            )

    def register_rule(self, rule: CuringCurveRule, activate: bool = False) -> ActiveCheckpointRecord:
        with self._immediate_tx() as cur:
            if cur.execute("SELECT 1 FROM barn_rules WHERE rule_version = ?", (rule.rule_version,)).fetchone():
                raise ValueError(f"Rule version {rule.rule_version} already exists")
            ckpt = cur.execute("SELECT lock_version, watermark_ts FROM zone_checkpoints WHERE is_current = 1 LIMIT 1").fetchone()
            next_lock = int(ckpt["lock_version"]) + 1 if ckpt else 1
            wm = int(ckpt["watermark_ts"]) if ckpt else 0
            if activate:
                cur.execute("UPDATE barn_rules SET is_active = 0 WHERE is_active = 1")
                self._insert_rule(cur, rule, is_active=1, lock_version=next_lock)
                self._insert_ckpt(
                    cur, rule.rule_version, next_lock, wm,
                    empty_reduction_state(rule.rule_version), DamperControlState(rule.rule_version),
                    initial_guard_state(rule.rule_version), (),
                )
            else:
                self._insert_rule(cur, rule, is_active=0, lock_version=1)
        return self.load_active_checkpoint()

    def commit_batch_checkpoint(
        self, batch_key: str, expected_lock_version: int, watermark_ts: int,
        reduction_state: ZoneReductionState, damper_state: DamperControlState,
        active_samples: int, masked_samples: int, quarantined_shards: Tuple[str, ...],
        exhaust_guard_state: ExhaustGuardState | None = None,
        exhaust_decision: ExhaustResumeDecision | None = None,
    ) -> BatchCommitReceipt:
        with self._immediate_tx() as cur:
            existing = cur.execute("SELECT * FROM cure_batches WHERE batch_key = ?", (batch_key,)).fetchone()
            ckpt = cur.execute("SELECT * FROM zone_checkpoints WHERE is_current = 1 ORDER BY checkpoint_id DESC LIMIT 1").fetchone()
            if ckpt is None:
                raise RuleNotFoundError("Missing active checkpoint")
            cur_rv, cur_lock = int(ckpt["rule_version"]), int(ckpt["lock_version"])
            if existing is not None:
                if int(existing["rule_version"]) != reduction_state.rule_version:
                    raise RuleVersionMismatchError(f"Batch key {batch_key} belongs to rule v{existing['rule_version']}")
                return BatchCommitReceipt(
                    batch_key=batch_key, rule_version=int(existing["rule_version"]), lock_version=cur_lock,
                    checkpoint_digest=str(existing["checkpoint_digest"]), replayed=True,
                    active_samples=int(existing["active_samples"]), masked_samples=int(existing["masked_samples"]),
                )
            if cur_lock != expected_lock_version:
                raise OptimisticLockConflictError(f"Lock conflict: expected {expected_lock_version}, actual {cur_lock}")
            if reduction_state.rule_version != cur_rv or damper_state.rule_version != cur_rv:
                raise RuleVersionMismatchError(f"Commit version mismatch against active rule v{cur_rv}")
            guard_state = exhaust_guard_state or initial_guard_state(cur_rv)
            if guard_state.rule_version != cur_rv:
                raise RuleVersionMismatchError(f"Guard state version v{guard_state.rule_version} != active rule v{cur_rv}")
            next_lock, resolved_wm = cur_lock + 1, max(int(ckpt["watermark_ts"]), watermark_ts)
            cur.execute("UPDATE barn_rules SET lock_version = ? WHERE rule_version = ?", (next_lock, cur_rv))
            self._insert_ckpt(cur, cur_rv, next_lock, resolved_wm, reduction_state, damper_state, guard_state, quarantined_shards)
            cur.execute(
                "INSERT INTO cure_batches VALUES (?, ?, ?, ?, ?, ?, ?, 'committed', ?)",
                (batch_key, cur_rv, resolved_wm, active_samples, masked_samples, json.dumps(list(quarantined_shards)), reduction_state.canonical_digest, int(time.time())),
            )
            if exhaust_decision is not None and exhaust_decision.rule_version == cur_rv:
                self._record_decision(cur, next_lock, exhaust_decision, trigger_source="batch_commit")
            return BatchCommitReceipt(
                batch_key=batch_key, rule_version=cur_rv, lock_version=next_lock,
                checkpoint_digest=reduction_state.canonical_digest, replayed=False,
                active_samples=active_samples, masked_samples=masked_samples,
            )

    def record_shard_retraction(
        self, shard_id: str, expected_lock_version: int, updated_reduction: ZoneReductionState,
        damper_state: DamperControlState, quarantined_shards: Tuple[str, ...], reason: str = "late_shard_retraction",
        exhaust_guard_state: ExhaustGuardState | None = None,
        exhaust_decision: ExhaustResumeDecision | None = None,
    ) -> RetractionReceipt:
        with self._immediate_tx() as cur:
            ckpt = cur.execute("SELECT * FROM zone_checkpoints WHERE is_current = 1 ORDER BY checkpoint_id DESC LIMIT 1").fetchone()
            if ckpt is None:
                raise RuleNotFoundError("Missing active checkpoint")
            cur_lock, cur_rv = int(ckpt["lock_version"]), int(ckpt["rule_version"])
            if cur_lock != expected_lock_version:
                raise OptimisticLockConflictError(f"Retraction lock conflict: expected {expected_lock_version}, actual {cur_lock}")
            if updated_reduction.rule_version != cur_rv:
                raise RuleVersionMismatchError(f"Retraction version mismatch: v{updated_reduction.rule_version} != v{cur_rv}")
            guard_state = exhaust_guard_state or _deserialize_guard(
                ckpt["exhaust_guard_json"] if "exhaust_guard_json" in ckpt.keys() else None, cur_rv
            )
            prev_digest, next_lock = str(ckpt["canonical_digest"]), cur_lock + 1
            cur.execute("UPDATE barn_rules SET lock_version = ? WHERE rule_version = ?", (next_lock, cur_rv))
            self._insert_ckpt(cur, cur_rv, next_lock, int(ckpt["watermark_ts"]), updated_reduction, damper_state, guard_state, quarantined_shards)
            cur.execute(
                "INSERT INTO retraction_log (shard_id, rule_version, prev_digest, new_digest, reason, retracted_ts) VALUES (?, ?, ?, ?, ?, ?)",
                (shard_id, cur_rv, prev_digest, updated_reduction.canonical_digest, reason, int(time.time())),
            )
            if exhaust_decision is not None and exhaust_decision.rule_version == cur_rv:
                self._record_decision(cur, next_lock, exhaust_decision, trigger_source=f"retraction:{reason}")
            return RetractionReceipt(
                shard_id=shard_id, rule_version=cur_rv, lock_version=next_lock,
                previous_digest=prev_digest, new_digest=updated_reduction.canonical_digest, reason=reason,
            )

    def rollback_to_rule_version(self, target_rule_version: int, expected_lock_version: int | None = None) -> ActiveCheckpointRecord:
        with self._immediate_tx() as cur:
            if cur.execute("SELECT 1 FROM barn_rules WHERE rule_version = ?", (target_rule_version,)).fetchone() is None:
                raise RuleNotFoundError(f"Rule version {target_rule_version} not found")
            ckpt = cur.execute("SELECT lock_version, watermark_ts FROM zone_checkpoints WHERE is_current = 1 ORDER BY checkpoint_id DESC LIMIT 1").fetchone()
            cur_lock = int(ckpt["lock_version"]) if ckpt else 0
            wm = int(ckpt["watermark_ts"]) if ckpt else 0
            if expected_lock_version is not None and cur_lock != expected_lock_version:
                raise OptimisticLockConflictError(f"Rollback lock conflict: expected {expected_lock_version}, actual {cur_lock}")
            next_lock = cur_lock + 1
            cur.execute("UPDATE barn_rules SET is_active = 0 WHERE is_active = 1")
            cur.execute("UPDATE barn_rules SET is_active = 1, lock_version = ? WHERE rule_version = ?", (next_lock, target_rule_version))
            self._insert_ckpt(
                cur, target_rule_version, next_lock, wm,
                empty_reduction_state(target_rule_version), DamperControlState(target_rule_version),
                initial_guard_state(target_rule_version), (),
            )
        return self.load_active_checkpoint()

    def list_audit_snapshot(self, limit: int = 30) -> AuditSnapshot:
        safe_limit = max(1, min(limit, 200))
        with self._lock:
            ckpt = self.load_active_checkpoint()
            b_rows = self._conn.execute("SELECT * FROM cure_batches ORDER BY committed_ts DESC, batch_key DESC LIMIT ?", (safe_limit,)).fetchall()
            r_rows = self._conn.execute("SELECT * FROM retraction_log ORDER BY retraction_id DESC LIMIT ?", (safe_limit,)).fetchall()
            rule_rows = self._conn.execute("SELECT rule_version, stage_name, target_dry_c, target_wet_c, target_loss_rate, is_active, lock_version FROM barn_rules ORDER BY rule_version ASC").fetchall()
            batches: List[dict] = [
                {"batch_key": str(r["batch_key"]), "rule_version": int(r["rule_version"]), "watermark_ts": int(r["watermark_ts"]),
                 "active_samples": int(r["active_samples"]), "masked_samples": int(r["masked_samples"]),
                 "quarantined_shards": json.loads(str(r["quarantined_shards_json"])), "checkpoint_digest": str(r["checkpoint_digest"]), "status": str(r["status"])}
                for r in b_rows
            ]
            retractions: List[dict] = [
                {"retraction_id": int(r["retraction_id"]), "shard_id": str(r["shard_id"]), "rule_version": int(r["rule_version"]),
                 "prev_digest": str(r["prev_digest"]), "new_digest": str(r["new_digest"]), "reason": str(r["reason"])}
                for r in r_rows
            ]
            rules: List[dict] = [
                {"rule_version": int(r["rule_version"]), "stage_name": str(r["stage_name"]), "target_dry_c": float(r["target_dry_c"]),
                 "target_wet_c": float(r["target_wet_c"]), "target_loss_rate": float(r["target_loss_rate"]), "is_active": bool(r["is_active"]), "lock_version": int(r["lock_version"])}
                for r in rule_rows
            ]
            d_rows = self._conn.execute(
                "SELECT * FROM exhaust_decision_log ORDER BY decision_id DESC LIMIT ?", (safe_limit,)
            ).fetchall()
            decisions: List[dict] = [
                {
                    "decision_id": int(r["decision_id"]), "rule_version": int(r["rule_version"]),
                    "lock_version": int(r["lock_version"]), "mode": str(r["mode"]),
                    "blocking_reasons": json.loads(str(r["blocking_reasons_json"])),
                    "trusted_total_samples": int(r["trusted_total_samples"]),
                    "excluded_quarantined_samples": int(r["excluded_quarantined_samples"]),
                    "quarantined_shards": json.loads(str(r["quarantined_shards_json"])),
                    "zone_basis": json.loads(str(r["zone_basis_json"])),
                    "checkpoint_digest": str(r["checkpoint_digest"]),
                    "trigger_source": str(r["trigger_source"]),
                }
                for r in d_rows
            ]
            return AuditSnapshot(
                active_rule_version=ckpt.rule.rule_version, active_lock_version=ckpt.lock_version,
                journal_mode=self._journal_mode, recent_batches=tuple(batches),
                recent_retractions=tuple(retractions), registered_rules=tuple(rules),
                recent_exhaust_decisions=tuple(decisions),
            )
