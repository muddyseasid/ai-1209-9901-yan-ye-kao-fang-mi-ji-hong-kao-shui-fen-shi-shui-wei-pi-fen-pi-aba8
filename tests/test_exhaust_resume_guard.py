"""Unit tests for automatic exhaust resume gating on trusted zone aggregation."""

from __future__ import annotations

import os
import tempfile
import unittest

from flue_cure_align.exhaust_resume_guard import (
    ExhaustBlockReason,
    ExhaustMode,
    ExhaustResumeGuardService,
    ExhaustResumePolicy,
    initial_guard_state,
    summarize_trusted_zones,
)
from flue_cure_align.flue_zone_reduce import FlueZoneReduceService, RuleVersionMismatchError
from flue_cure_align.leaf_moisture_scale import ScaledRackRecord
from flue_cure_align.scald_drift_gate import CuringCurveRule, ScaldDriftGateService


def _rec(idx: int, shard: str, zone: str, dry: float, wet: float, loss: float) -> ScaledRackRecord:
    return ScaledRackRecord(
        sample_id=f"r-{idx}", rack_id=f"rack-{idx % 7}", zone=zone, shard_id=shard,
        event_ts=1000 + idx, dry_bulb_c=dry, wet_bulb_c=wet,
        wet_bulb_depression_c=dry - wet, leaf_moisture_pct=65.0, loss_rate_pct_per_hr=loss,
        dry_z_score=0.0, wet_z_score=0.0, loss_z_score=0.0,
        mask_weight=1, is_late_arrival=False,
    )


def _default_rule(rule_version: int = 1) -> CuringCurveRule:
    return CuringCurveRule(
        rule_version=rule_version, stage_name="yellowing_v1",
        target_dry_c=42.0, target_wet_c=37.0, target_loss_rate=1.8,
    )


class TestTrustedZoneAggregation(unittest.TestCase):
    """Quarantined readings must never enter the trusted zone moisture-loss mean."""

    def setUp(self) -> None:
        self.reducer = FlueZoneReduceService()
        self.gate = ScaldDriftGateService()
        self.guard = ExhaustResumeGuardService()
        self.rule = _default_rule()
        self.policy = ExhaustResumePolicy()

    def test_quarantined_shard_excluded_from_zone_mean(self) -> None:
        good = [_rec(i, "shard-good", "upper", 42.0, 37.0, 1.8) for i in range(4)]
        scald = [_rec(100 + j, "shard-scald", "upper", 75.0, 48.0, 7.0) for j in range(3)]
        state = self.reducer.reduce_records(good + scald, rule_version=1)
        raw = self.reducer.summarize_zones(state)
        # Raw zone mean is inflated by the scald readings.
        self.assertGreater(raw["upper"].mean_loss_rate, 3.5)

        report = self.gate.evaluate_state(state, self.rule)
        self.assertEqual(report.quarantined_shards, ("shard-scald",))
        basis = summarize_trusted_zones(state, self.rule, report.quarantined_shards, self.policy)
        upper = basis["upper"]
        self.assertEqual(upper.trusted_count, 4)
        self.assertEqual(upper.excluded_count, 3)
        self.assertAlmostEqual(upper.mean_loss_rate, 1.8, places=12)
        self.assertEqual(upper.alert_kind, "none")
        self.assertTrue(upper.in_loss_band)

    def test_trusted_aggregation_is_order_and_partition_invariant(self) -> None:
        good = [_rec(i, f"shard-{i % 3}", ("upper", "middle", "lower")[i % 3], 42.0, 37.0, 1.8) for i in range(9)]
        scald = [_rec(200, "shard-scald", "upper", 74.0, 47.0, 6.5)]
        full = self.reducer.reduce_records(good + scald, 1)
        parts = [self.reducer.reduce_records(chunk, 1) for chunk in (good[:4], good[4:] + scald)]
        merged = self.reducer.merge_many(parts, 1)
        self.assertEqual(full.canonical_digest, merged.canonical_digest)
        b1 = summarize_trusted_zones(full, self.rule, ("shard-scald",), self.policy)
        b2 = summarize_trusted_zones(merged, self.rule, ("shard-scald",), self.policy)
        self.assertEqual(b1, b2)

    def test_rule_version_mismatch_rejected(self) -> None:
        state = self.reducer.reduce_records([_rec(1, "s", "upper", 42.0, 37.0, 1.8)], rule_version=2)
        with self.assertRaises(RuleVersionMismatchError):
            summarize_trusted_zones(state, self.rule, (), self.policy)


class TestExhaustResumeDecision(unittest.TestCase):
    """Covers suspend triggers, evidence-based resume, and deterministic mode."""

    def setUp(self) -> None:
        self.reducer = FlueZoneReduceService()
        self.gate = ScaldDriftGateService()
        self.guard = ExhaustResumeGuardService(ExhaustResumePolicy(min_trusted_samples=6, loss_band_ratio=0.4))
        self.rule = _default_rule()

    def _eval(self, records, previous=None):
        state = self.reducer.reduce_records(records, rule_version=1)
        report = self.gate.evaluate_state(state, self.rule)
        return self.guard.evaluate(state, self.rule, report.quarantined_shards, previous=previous)

    def test_clean_barn_runs_active(self) -> None:
        recs = [_rec(i, f"shard-{i % 3}", ("upper", "middle", "lower")[i % 3], 42.0, 37.0, 1.8) for i in range(9)]
        decision, guard = self._eval(recs)
        self.assertEqual(decision.mode, ExhaustMode.ACTIVE)
        self.assertTrue(decision.automatic_exhaust_enabled)
        self.assertEqual(decision.blocking_reasons, ())
        self.assertEqual(guard.evaluation_count, 1)
        self.assertEqual(guard.suspend_count, 0)

    def test_scald_quarantine_suspends_until_enough_trusted_evidence_then_resumes(self) -> None:
        # First window: only a couple of good samples behind a quarantined shard -> hold.
        few_good = [_rec(i, "shard-good", "upper", 42.0, 37.0, 1.8) for i in range(2)]
        scald = [_rec(90, "shard-scald", "upper", 75.0, 48.0, 7.0)]
        d1, g1 = self._eval(few_good + scald)
        self.assertEqual(d1.mode, ExhaustMode.SUSPENDED)
        self.assertIn(ExhaustBlockReason.QUARANTINED_SHARD_PRESENT.value, d1.blocking_reasons)
        self.assertIn(ExhaustBlockReason.INSUFFICIENT_TRUSTED_EVIDENCE.value, d1.blocking_reasons)
        self.assertEqual(d1.excluded_quarantined_samples, 1)
        self.assertFalse(d1.automatic_exhaust_enabled)

        # Later window: ample clean evidence, quarantined shard retained but no
        # longer blocking; trusted view shows no recurring drift -> resume.
        more_good = [_rec(i, "shard-good", ("upper", "middle", "lower")[i % 3], 42.0, 37.0, 1.8) for i in range(9)]
        d2, g2 = self._eval(more_good + scald, previous=g1)
        self.assertEqual(d2.mode, ExhaustMode.ACTIVE)
        self.assertEqual(d2.blocking_reasons, ())
        self.assertEqual(d2.quarantined_shards, ("shard-scald",))
        self.assertEqual(d2.excluded_quarantined_samples, 1)
        self.assertEqual(g2.evaluation_count, 2)
        self.assertEqual(g2.suspend_count, 1)

    def test_recurring_green_lock_in_trusted_view_keeps_suspending(self) -> None:
        # Relaxed quarantine rule keeps cold/slow shards inside the trusted view
        # while the thermal classifier still flags green-lock risk.
        relaxed_rule = CuringCurveRule(
            rule_version=1, stage_name="relaxed_v1", target_dry_c=42.0, target_wet_c=37.0,
            target_loss_rate=1.8, soft_drift_threshold=4.0, quarantine_threshold=40.0,
        )
        green = [
            _rec(i, f"shard-{i % 2}", ("upper", "middle", "lower")[i % 3], 33.0, 32.0, 0.5)
            for i in range(8)
        ]
        state = self.reducer.reduce_records(green, rule_version=1)
        report = self.gate.evaluate_state(state, relaxed_rule)
        self.assertEqual(report.quarantined_shards, ())
        decision, _ = self.guard.evaluate(state, relaxed_rule, report.quarantined_shards)
        self.assertEqual(decision.mode, ExhaustMode.SUSPENDED)
        self.assertIn(ExhaustBlockReason.GREEN_LOCK_RISK_IN_TRUSTED_VIEW.value, decision.blocking_reasons)

    def test_out_of_band_loss_suspends(self) -> None:
        # Comfortable temperatures (no thermal alert) but loss rate far above target.
        recs = [
            _rec(i, f"shard-{i % 3}", ("upper", "middle", "lower")[i % 3], 42.0, 37.0, 4.5)
            for i in range(9)
        ]
        decision, _ = self._eval(recs)
        self.assertEqual(decision.mode, ExhaustMode.SUSPENDED)
        self.assertIn(ExhaustBlockReason.ZONE_LOSS_OUT_OF_BAND.value, decision.blocking_reasons)

    def test_no_active_evidence_reports_specific_reason(self) -> None:
        empty = self.reducer.reduce_records([], rule_version=1)
        decision, guard = self.guard.evaluate(empty, self.rule, (), previous=None)
        self.assertEqual(decision.mode, ExhaustMode.SUSPENDED)
        self.assertEqual(decision.blocking_reasons, (ExhaustBlockReason.NO_ACTIVE_EVIDENCE.value,))
        self.assertEqual(guard.evaluation_count, 1)

    def test_stateful_counter_version_isolation(self) -> None:
        with self.assertRaises(RuleVersionMismatchError):
            self.guard.evaluate(
                self.reducer.reduce_records([], rule_version=2),
                self.rule, (), previous=initial_guard_state(3),
            )
        reset = self.guard.reset_for_version(initial_guard_state(1), 2)
        self.assertEqual(reset.rule_version, 2)
        self.assertEqual(reset.mode, ExhaustMode.ACTIVE)
        self.assertEqual(reset.evaluation_count, 0)


class TestWholeVsShuffledSplitParity(unittest.TestCase):
    """The resume decision for one segment must be identical regardless of batching."""

    def setUp(self) -> None:
        self.reducer = FlueZoneReduceService()
        self.gate = ScaldDriftGateService()
        self.guard = ExhaustResumeGuardService()
        self.rule = _default_rule()

    def _dataset(self):
        good = [
            _rec(i, f"shard-{i % 3}", ("upper", "middle", "lower")[i % 3], 42.0 + 0.05 * (i % 4), 37.0, 1.8)
            for i in range(12)
        ]
        scald = [_rec(900, "shard-scald", "upper", 75.0, 48.0, 7.2)]
        green = [_rec(901, "shard-cold", "lower", 30.0, 28.0, 0.2)]
        return good, scald, green

    def _decision_for(self, records):
        state = self.reducer.reduce_records(records, rule_version=1)
        report = self.gate.evaluate_state(state, self.rule)
        decision, _ = self.guard.evaluate(state, self.rule, report.quarantined_shards)
        return decision, report.quarantined_shards, state.canonical_digest

    def test_same_decision_for_full_micro_shuffled_and_sharded_submission(self) -> None:
        good, scald, green = self._dataset()
        whole = good + scald + green

        d_full, q_full, digest_full = self._decision_for(whole)

        # Micro batches merged in arrival order.
        micro_states = [
            self.reducer.reduce_records(whole[:5], 1),
            self.reducer.reduce_records(whole[5:10], 1),
            self.reducer.reduce_records(whole[10:], 1),
        ]
        micro_merged = self.reducer.merge_many(micro_states, 1)
        report_micro = self.gate.evaluate_state(micro_merged, self.rule)
        d_micro, _ = self.guard.evaluate(micro_merged, self.rule, report_micro.quarantined_shards)

        # Out-of-order shuffled split batches.
        shuffled = list(whole)
        import random
        random.Random(20261210).shuffle(shuffled)
        split_states = [
            self.reducer.reduce_records(shuffled[:7], 1),
            self.reducer.reduce_records(shuffled[7:], 1),
        ]
        shuffled_merged = self.reducer.merge_many(split_states, 1)
        report_shuf = self.gate.evaluate_state(shuffled_merged, self.rule)
        d_shuf, _ = self.guard.evaluate(shuffled_merged, self.rule, report_shuf.quarantined_shards)

        # Shard-grouped partition.
        by_shard: dict[str, list] = {}
        for rec in whole:
            by_shard.setdefault(rec.shard_id, []).append(rec)
        shard_states = [self.reducer.reduce_records(v, 1) for v in by_shard.values()]
        shard_merged = self.reducer.merge_many(shard_states, 1)
        report_shard = self.gate.evaluate_state(shard_merged, self.rule)
        d_shard, _ = self.guard.evaluate(shard_merged, self.rule, report_shard.quarantined_shards)

        self.assertEqual(micro_merged.canonical_digest, digest_full)
        self.assertEqual(shuffled_merged.canonical_digest, digest_full)
        self.assertEqual(shard_merged.canonical_digest, digest_full)
        self.assertEqual(report_micro.quarantined_shards, q_full)
        self.assertEqual(report_shuf.quarantined_shards, q_full)
        self.assertEqual(report_shard.quarantined_shards, q_full)
        for decision in (d_micro, d_shuf, d_shard):
            self.assertEqual(decision.mode, d_full.mode)
            self.assertEqual(decision.blocking_reasons, d_full.blocking_reasons)
            self.assertEqual(decision.trusted_total_samples, d_full.trusted_total_samples)
            self.assertEqual(decision.excluded_quarantined_samples, d_full.excluded_quarantined_samples)
            self.assertEqual(decision.zone_basis, d_full.zone_basis)
            self.assertEqual(decision.decided_from_digest, digest_full)


class TestGuardPersistenceRestart(unittest.TestCase):
    """Interrupt/restart (including a reopened file DB) must retain mode and evidence."""

    def test_guard_state_round_trips_through_file_backed_wal(self) -> None:
        from flue_cure_align.pipeline import FlueCurePipeline

        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = os.path.join(tmpdir, "curing.db")
            pipe = FlueCurePipeline(db_file)
            base = 1700000000
            good = [
                _rec(i, f"shard-{i % 3}", ("upper", "middle", "lower")[i % 3], 42.0, 37.0, 1.8)
                for i in range(2)
            ]
            scald = [_rec(900, "shard-scald", "upper", 75.0, 48.0, 7.2)]
            from flue_cure_align.barn_rack_intake import RackSample

            def to_rack(rec):
                return RackSample(
                    rec.sample_id, rec.rack_id, rec.zone, rec.shard_id, rec.event_ts,
                    rec.dry_bulb_c, rec.wet_bulb_c, rec.leaf_moisture_pct, 67.0,
                )
            out = pipe.submit_batch("seg-1", [to_rack(r) for r in good + scald], watermark_ts=base)
            self.assertEqual(out["exhaust_resume"]["mode"], "suspended")
            self.assertFalse(out["step_applied"])
            audit_before = pipe.get_audit(10)
            self.assertTrue(audit_before["recent_exhaust_decisions"])
            pipe.close()

            # Reopen: a brand new process/object against the same SQLite file.
            reopened = FlueCurePipeline(db_file)
            try:
                state = reopened.get_state()
                self.assertEqual(state["exhaust_resume"]["mode"], "suspended")
                self.assertFalse(state["exhaust_resume"]["automatic_exhaust_enabled"])
                self.assertEqual(state["exhaust_resume"]["evaluation_count"], 1)
                self.assertEqual(state["exhaust_resume"]["suspend_count"], 1)
                self.assertIn("quarantined_shard_present", state["exhaust_resume"]["last_decision_reason"])
                self.assertEqual(state["damper_state"]["step_index"], 0)
                audit_after = reopened.get_audit(10)
                self.assertEqual(
                    audit_after["recent_exhaust_decisions"][0]["checkpoint_digest"],
                    audit_before["recent_exhaust_decisions"][0]["checkpoint_digest"],
                )
            finally:
                reopened.close()


if __name__ == "__main__":
    unittest.main()
