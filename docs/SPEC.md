# Technical Specification (`flue_cure_align`)

## 1. Runtime & Constraints

- **Language**: Python 3.11+ standard library only (`sqlite3`, `http.server`, `dataclasses`, `decimal`, `hashlib`, `tracemalloc`, `argparse`, `unittest`, `json`, `math`, `threading`).
- **External Dependencies**: None (`requirements.txt` contains comments only; `pyproject.toml` declares `dependencies = []`).
- **Storage**: Embedded SQLite in WAL mode (`PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, `PRAGMA foreign_keys=ON`).
- **Memory Complexity**: O(N) streaming chunk processing with bounded per-chunk buffer size (`IntakePolicy.max_chunk_size`) and bounded audit queries (`limit <= 200`).

## 1a. Automatic Exhaust Resume Contract

- **Trusted-only aggregation**: The resume decision is computed from per-zone moisture-loss means that exclude every shard quarantined by `scald_drift_gate`. Gated readings are subtracted via exact `10**9` fixed-point integer algebra and reported as `excluded_count`; they never enter a trusted mean or evidence count.
- **Deterministic, order-invariant decision**: `ExhaustResumeGuardService.evaluate` is a pure function of the merged `ZoneReductionState` (its canonical digest) plus the quarantine set. A whole-window batch, micro-batches, out-of-order shuffled splits, and shard-grouped partitions that converge to the same reduction state produce identical `mode`, `blocking_reasons`, trusted sample counts, and per-zone basis.
- **Modes**: `active` (automatic exhaust may step the exhaust damper) or `suspended` (all damper steps are frozen until trusted evidence clears). Block reason codes: `no_active_evidence`, `quarantined_shard_present` (only while trusted evidence is below `min_trusted_samples`), `insufficient_trusted_evidence`, `scald_risk_in_trusted_view`, `green_lock_risk_in_trusted_view`, `zone_loss_out_of_band`.
- **System-decided resume**: Resume requires no thermal alert in the trusted view, every evidence-bearing zone inside the target-loss band (`target_loss_rate * (1 ± loss_band_ratio)`), and at least `ExhaustResumePolicy.min_trusted_samples` non-quarantined samples. A retained quarantined shard stays on record but stops blocking once evidence is sufficient; any recurring scald/green-lock drift re-suspends immediately.
- **Persistence & restart**: The guard mode, counters, and last reason are serialized into `zone_checkpoints.exhaust_guard_json`; every evaluation appends an evidence row to `exhaust_decision_log`. Reopening a file-backed database restores the prior disposition and basis. Rule activation/rollback resets the guard for the new generation. Pre-guard databases are migrated in place via `ALTER TABLE`.

## 2. Numerical Acceptance Criteria

| Property | Requirement |
| --- | --- |
| Multi-mode parity (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`) | Max absolute delta `<= 1e-12` and identical canonical SHA-256 digest |
| Large-offset feature scaling (`offset = 10^8 .. 10^9`) | Variance error `<= 1e-12`; no catastrophic cancellation |
| Zero-variance & empty-zone handling | Safe `std = 1.0`, `z_score = 0.0`, guard flags set, zero `NaN`/`ZeroDivisionError` |
| Mask isolation (padding, inactive, faulty probe, non-finite, sentinel) | Exact zero contribution to moments, zone totals, shard weights, and gradients |
| Causal watermark fence | Records with `event_ts > watermark_ts` strictly excluded (`future_fenced_count` tracked) |
| Extreme drift trust weighting (`affinity in [-10^6, +10^6]`) | Finite normalized weights summing to `1.0` over non-quarantined shards; quarantined weight `== 0.0` |
| Late-shard retraction | Exact restoration of pre-shard integer totals and canonical digest |
| Version switching & rollback | Cross-version merges/steps raise `RuleVersionMismatchError`; rollback resets stale accumulators |

## 3. SQLite WAL Schema Specification

- `barn_rules`: Versioned curing curve targets (`target_dry_c`, `target_wet_c`, `target_loss_rate`, scald/green-lock thresholds), `is_active`, and `lock_version`.
- `cure_batches`: Unique `batch_key` ledger recording `rule_version`, `watermark_ts`, active/masked counts, quarantined shards, and `checkpoint_digest` for idempotent replay.
- `zone_checkpoints`: Current and historical checkpoints storing serialized exact integer `ZoneReductionState`, `DamperControlState`, and `ExhaustGuardState` (`exhaust_guard_json`), guarded by `lock_version` under `BEGIN IMMEDIATE`.
- `retraction_log`: Append-only audit trail of retracted `shard_id`, `prev_digest`, `new_digest`, and reason.
- `exhaust_decision_log`: Append-only audit trail of each automatic-exhaust resume/suspend decision: mode, blocking reasons, trusted/excluded sample counts, quarantine set, full per-zone trusted basis, checkpoint digest, and trigger source.

## 4. CLI Specification

- `python3 -m flue_cure_align demo [--db PATH]` (alias `run`): Executes end-to-end curing alignment with synthetic faults and scald outlier shard; outputs structured JSON summary.
- `python3 -m flue_cure_align bench [--items N] [--batches B]`: Measures throughput, P95 batch latency (ms), and `tracemalloc` peak memory (KB).
- `python3 -m flue_cure_align fault-replay` (alias `fuzz`): Runs six-mode parity matrix at large offset (`10^7`) plus WAL fault-replay (idempotency, late retraction, optimistic lock rejection, version rollback isolation).
- `python3 -m flue_cure_align serve [--host HOST] [--port PORT] [--db PATH]`: Starts `ThreadingHTTPServer`.

## 5. HTTP API Contract

- `GET /healthz` -> `200 OK`: `{"status": "ok", "service": "flue_cure_align", "active_rule_version": int, "lock_version": int}`
- `GET /routes` -> `200 OK`: `{"routes": [...]}`
- `POST /api/v1/curing/batches` -> `200 OK` / `400` / `409`: Accepts `batch_key`, `watermark_ts`, `records[]`, optional `apply_step`, `expected_lock_version`. The response embeds an `exhaust_resume` object (mode, blocking reasons, trusted/excluded counts, per-zone trusted loss basis, and persisted counters). Damper steps are skipped while the mode is `suspended`.
- `GET /api/v1/curing/state` -> `200 OK`: Returns active rule version, lock version, watermark, digest, zone summaries, damper targets, quarantined/retracted shards, and the current `exhaust_resume` disposition.
- `GET /api/v1/curing/audit?limit=30` -> `200 OK`: Returns bounded audit snapshot including `recent_exhaust_decisions` with the evidence behind each resume/suspend disposition.
- `POST /api/v1/curing/rollback` -> `200 OK` / `404` / `409`: Supports registering/activating a new curing curve rule or rolling back to `target_rule_version`.
- `POST /api/v1/curing/retract` -> `200 OK` / `409`: Retracts `shard_id` from active checkpoint.

## 6. Phase-2 Extension Contracts

- **Packed Ragged Frame Contract**: Reserve `frame_id` and per-slot bitmask extensions on `IntakePolicy` without breaking `CanonicalRackRecord.canonical_key`.
- **Shadow Rule Lane Contract**: Reserve `shadow_rule_version` column on `zone_checkpoints` to run canary curing curves side-by-side without mutating production `DamperControlState`.
- **Snapshot Compaction Contract**: Reserve `checkpoint_epoch` boundary markers in `retraction_log` to allow truncating archived shard maps while retaining exact zone integer sums.
