"""HTTP/pipeline-level tests for automatic exhaust resume reporting and parity."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest

from flue_cure_align.http_api import CuringApiRouter
from flue_cure_align.pipeline import FlueCurePipeline


def _sample(sample_id: str, shard: str, zone: str, dry: float, wet: float, ts: int) -> dict:
    return {
        "sample_id": sample_id, "rack_id": f"rack-{sample_id}", "zone": zone,
        "shard_id": shard, "event_ts": ts, "dry_bulb_c": dry, "wet_bulb_c": wet,
        "leaf_moisture_pct": 62.0, "prev_moisture_pct": 64.0,
    }


class TestExhaustResumeHttpFlow(unittest.TestCase):
    """The batches endpoint decides resume on trusted zone loss and records evidence."""

    def setUp(self) -> None:
        self.pipeline = FlueCurePipeline(db_path=":memory:")
        self.router = CuringApiRouter(self.pipeline)
        self.base_ts = 1700000000

    def tearDown(self) -> None:
        self.pipeline.close()

    def _post(self, batch_key: str, records: list) -> dict:
        body = json.dumps(
            {"batch_key": batch_key, "watermark_ts": self.base_ts, "records": records}
        ).encode("utf-8")
        code, payload = self.router.dispatch("POST", "/api/v1/curing/batches", body)
        self.assertEqual(code, 200, payload)
        return payload

    def _healthy(self, prefix: str, count: int) -> list:
        zones = ("upper", "middle", "lower")
        return [
            _sample(f"{prefix}-{i}", f"shard-{i % 3}", zones[i % 3], 42.0, 37.0, self.base_ts - 500 + i)
            for i in range(count)
        ]

    def _scald(self, sample_id: str) -> dict:
        return _sample(sample_id, "shard-scald", "upper", 75.0, 48.0, self.base_ts - 400)

    def test_scald_batch_suspends_exhaust_and_freezes_damper_step(self) -> None:
        res = self._post("seg-scald", self._healthy("h", 2) + [self._scald("sc-1")])
        decision = res["exhaust_resume"]
        self.assertEqual(decision["mode"], "suspended")
        self.assertFalse(decision["automatic_exhaust_enabled"])
        self.assertIn("quarantined_shard_present", decision["blocking_reasons"])
        self.assertIn("insufficient_trusted_evidence", decision["blocking_reasons"])
        # Gated scald reading excluded from the trusted zone mean.
        upper = decision["trusted_zones"]["upper"]
        self.assertEqual(upper["excluded_count"], 1)
        self.assertLessEqual(upper["mean_loss_rate"], upper["upper_loss_band"])
        self.assertFalse(res["step_applied"])

        code, state = self.router.dispatch("GET", "/api/v1/curing/state")
        self.assertEqual(code, 200)
        self.assertEqual(state["exhaust_resume"]["mode"], "suspended")
        self.assertEqual(state["damper_state"]["step_index"], 0)

        code, audit = self.router.dispatch("GET", "/api/v1/curing/audit?limit=10")
        self.assertEqual(code, 200)
        log = audit["recent_exhaust_decisions"]
        self.assertEqual(len(log), 1)
        self.assertEqual(log[0]["mode"], "suspended")
        self.assertEqual(log[0]["trigger_source"], "batch_commit")
        self.assertEqual(log[0]["excluded_quarantined_samples"], 1)

    def test_clean_evidence_resumes_exhaust_and_steps_damper(self) -> None:
        self._post("seg-hold", self._healthy("h1", 2) + [self._scald("sc-2")])
        resume = self._post("seg-clean", self._healthy("h2", 9))
        self.assertEqual(resume["exhaust_resume"]["mode"], "active")
        self.assertEqual(resume["exhaust_resume"]["blocking_reasons"], [])
        # The earlier quarantined shard remains on record but no longer blocks.
        self.assertIn("shard-scald", resume["exhaust_resume"]["quarantined_shards"])
        self.assertTrue(resume["step_applied"])

    def test_whole_batch_and_out_of_order_splits_share_one_resume_decision(self) -> None:
        whole = self._healthy("w", 12) + [self._scald("sc-whole")]
        full = self._post("whole-segment", whole)
        full_decision = full["exhaust_resume"]

        # Second pipeline: same readings delivered as two out-of-order split batches.
        split_pipe = FlueCurePipeline(db_path=":memory:")
        split_router = CuringApiRouter(split_pipe)
        try:
            shuffled = list(whole)
            import random
            random.Random(5511).shuffle(shuffled)
            half = len(shuffled) // 2
            b1 = json.dumps(
                {"batch_key": "split-1", "watermark_ts": self.base_ts, "records": shuffled[:half]}
            ).encode("utf-8")
            b2 = json.dumps(
                {"batch_key": "split-2", "watermark_ts": self.base_ts, "records": shuffled[half:]}
            ).encode("utf-8")
            code, first = split_router.dispatch("POST", "/api/v1/curing/batches", b1)
            self.assertEqual(code, 200, first)
            code, second = split_router.dispatch("POST", "/api/v1/curing/batches", b2)
            self.assertEqual(code, 200, second)
        finally:
            split_pipe.close()

        for key in (
            "mode", "blocking_reasons", "trusted_total_samples",
            "excluded_quarantined_samples", "quarantined_shards",
        ):
            self.assertEqual(second["exhaust_resume"][key], full_decision[key])
        self.assertEqual(
            second["exhaust_resume"]["trusted_zones"], full_decision["trusted_zones"]
        )
        self.assertEqual(second["checkpoint_digest"], full["checkpoint_digest"])

    def test_idempotent_replay_keeps_original_decision_and_lock(self) -> None:
        records = self._healthy("idem", 2) + [self._scald("sc-idem")]
        first = self._post("idem-seg", records)
        replay = self._post("idem-seg", records)
        self.assertTrue(replay["replayed"])
        self.assertEqual(replay["lock_version"], first["lock_version"])
        # Replay must not flip the disposition or move the actuators.
        self.assertEqual(replay["exhaust_resume"]["mode"], "suspended")
        self.assertEqual(
            replay["exhaust_resume"]["blocking_reasons"],
            first["exhaust_resume"]["blocking_reasons"],
        )
        self.assertEqual(replay["damper_state"]["step_index"], first["damper_state"]["step_index"])
        # The decision ledger still holds exactly one entry for the one real commit.
        _, audit = self.router.dispatch("GET", "/api/v1/curing/audit?limit=10")
        self.assertEqual(len(audit["recent_exhaust_decisions"]), 1)


class TestLegacySchemaMigration(unittest.TestCase):
    """A database created before the resume guard must migrate without losing data."""

    def test_pre_guard_database_opens_with_active_default_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = os.path.join(tmpdir, "legacy.db")
            conn = sqlite3.connect(db_file)
            # Minimal legacy checkpoint row shape lacking exhaust_guard_json.
            conn.execute("CREATE TABLE zone_checkpoints (checkpoint_id INTEGER PRIMARY KEY, rule_version INTEGER, lock_version INTEGER, watermark_ts INTEGER, canonical_digest TEXT, reduction_state_json TEXT, damper_state_json TEXT, quarantined_shards_json TEXT, is_current INTEGER, updated_ts INTEGER)")
            conn.execute("CREATE TABLE barn_rules (rule_version INTEGER PRIMARY KEY, stage_name TEXT, target_dry_c REAL, target_wet_c REAL, target_loss_rate REAL, scald_temp_limit_c REAL, scald_wet_limit_c REAL, green_fix_min_c REAL, soft_drift_threshold REAL, quarantine_threshold REAL, weight_temperature REAL, is_active INTEGER, lock_version INTEGER, created_ts INTEGER)")
            conn.execute("CREATE TABLE cure_batches (batch_key TEXT PRIMARY KEY, rule_version INTEGER, watermark_ts INTEGER, active_samples INTEGER, masked_samples INTEGER, quarantined_shards_json TEXT, checkpoint_digest TEXT, status TEXT, committed_ts INTEGER)")
            conn.execute("CREATE TABLE retraction_log (retraction_id INTEGER PRIMARY KEY, shard_id TEXT, rule_version INTEGER, prev_digest TEXT, new_digest TEXT, reason TEXT, retracted_ts INTEGER)")
            conn.close()

            pipe = FlueCurePipeline(db_file)
            try:
                state = pipe.get_state()
                self.assertEqual(state["exhaust_resume"]["mode"], "active")
                self.assertTrue(state["exhaust_resume"]["automatic_exhaust_enabled"])
            finally:
                pipe.close()


if __name__ == "__main__":
    unittest.main()
