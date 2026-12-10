"""Trusted zone moisture-loss aggregation and automatic exhaust resume decisions.

Every aggregation in this module is derived from the exact fixed-point
``shard_contributions`` of a :class:`ZoneReductionState` after removing the
shards quarantined by the drift gate. Integer addition/subtraction makes the
trusted view a pure, order-invariant function of the merged reduction state, so
a whole-window batch and an out-of-order sequence of split batches that reach
the same reduction state always produce the same resume decision.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Dict, Mapping, Sequence, Tuple

from flue_cure_align.barn_rack_intake.contracts import VALID_ZONES
from flue_cure_align.exhaust_resume_guard.contracts import (
    ExhaustBlockReason,
    ExhaustGuardState,
    ExhaustMode,
    ExhaustResumeDecision,
    ExhaustResumePolicy,
    TrustedZoneSummary,
)
from flue_cure_align.flue_zone_reduce.contracts import (
    FIXED_SCALE,
    RuleVersionMismatchError,
    ShardZoneContribution,
    ZoneReductionState,
)
from flue_cure_align.scald_drift_gate.contracts import CuringCurveRule, DriftAlertKind
from flue_cure_align.scald_drift_gate.service import classify_thermal_risk


def _mean(fixed_sum: int, count: int) -> float:
    if count <= 0:
        return 0.0
    return float(Decimal(fixed_sum) / (Decimal(count) * Decimal(FIXED_SCALE)))


def summarize_trusted_zones(
    state: ZoneReductionState,
    rule: CuringCurveRule,
    quarantined_shards: Sequence[str],
    policy: ExhaustResumePolicy,
) -> Dict[str, TrustedZoneSummary]:
    """Aggregate per-zone means using only non-quarantined shard contributions.

    Quarantined shard readings are subtracted from the zone totals via exact
    integer algebra and reported separately as ``excluded_count`` so they can
    never enter the trusted mean or the resume evidence count.
    """
    if state.rule_version != rule.rule_version:
        raise RuleVersionMismatchError(
            f"Resume guard rule version mismatch: state v{state.rule_version} != rule v{rule.rule_version}"
        )
    blocked = frozenset(quarantined_shards)
    band = max(0.0, float(policy.loss_band_ratio))
    lower_band = rule.target_loss_rate * (1.0 - band)
    upper_band = rule.target_loss_rate * (1.0 + band)

    summaries: Dict[str, TrustedZoneSummary] = {}
    for zone in VALID_ZONES:
        zone_acc = state.zone_accumulators[zone]
        trusted_parts = [
            contrib
            for (shard_id, contrib_zone), contrib in state.shard_contributions.items()
            if contrib_zone == zone and shard_id not in blocked and contrib.active_count > 0
        ]
        excluded_count = zone_acc.active_count - sum(c.active_count for c in trusted_parts)
        trusted_count = sum(c.active_count for c in trusted_parts)
        if trusted_count <= 0:
            summaries[zone] = TrustedZoneSummary(
                zone=zone, rule_version=rule.rule_version, trusted_count=0,
                excluded_count=excluded_count, mean_loss_rate=0.0,
                mean_dry_bulb_c=0.0, mean_wet_bulb_c=0.0,
                lower_loss_band=lower_band, upper_loss_band=upper_band,
                in_loss_band=False, alert_kind=DriftAlertKind.NONE.value,
            )
            continue

        sum_loss_q = sum(c.sum_loss_rate_q for c in trusted_parts)
        sum_dry_q = sum(c.sum_dry_bulb_q for c in trusted_parts)
        sum_wet_q = sum(c.sum_wet_bulb_q for c in trusted_parts)
        mean_loss = _mean(sum_loss_q, trusted_count)
        mean_dry = _mean(sum_dry_q, trusted_count)
        mean_wet = _mean(sum_wet_q, trusted_count)
        alert = classify_thermal_risk(mean_dry, mean_wet, mean_loss, rule)
        summaries[zone] = TrustedZoneSummary(
            zone=zone, rule_version=rule.rule_version, trusted_count=trusted_count,
            excluded_count=excluded_count, mean_loss_rate=mean_loss,
            mean_dry_bulb_c=mean_dry, mean_wet_bulb_c=mean_wet,
            lower_loss_band=lower_band, upper_loss_band=upper_band,
            in_loss_band=(lower_band <= mean_loss <= upper_band),
            alert_kind=alert.value,
        )
    return summaries


def initial_guard_state(rule_version: int) -> ExhaustGuardState:
    """Return the default active guard state for a freshly activated rule."""
    return ExhaustGuardState(rule_version=rule_version, mode=ExhaustMode.ACTIVE)


class ExhaustResumeGuardService:
    """Evaluates automatic exhaust resume purely from trusted zone aggregation."""

    def __init__(self, policy: ExhaustResumePolicy | None = None) -> None:
        self._policy = policy or ExhaustResumePolicy()

    @property
    def policy(self) -> ExhaustResumePolicy:
        return self._policy

    def reset_for_version(
        self, previous_state: ExhaustGuardState | None, new_rule_version: int
    ) -> ExhaustGuardState:
        """Discard stale guard decisions when switching curing rule generations."""
        del previous_state  # decisions never cross rule generations
        return initial_guard_state(new_rule_version)

    def evaluate(
        self,
        state: ZoneReductionState,
        rule: CuringCurveRule,
        quarantined_shards: Sequence[str],
        previous: ExhaustGuardState | None = None,
    ) -> Tuple[ExhaustResumeDecision, ExhaustGuardState]:
        """Decide whether automatic exhaust may run and produce the next persisted state.

        The mode is a deterministic function of the merged reduction state plus
        the drift gate quarantine set; the previous state only carries the
        evaluation/suspend counters used for audit and restart continuity.
        """
        if state.rule_version != rule.rule_version:
            raise RuleVersionMismatchError(
                f"Resume guard version mismatch: state v{state.rule_version} != rule v{rule.rule_version}"
            )
        prev = previous or initial_guard_state(rule.rule_version)
        if prev.rule_version != rule.rule_version:
            raise RuleVersionMismatchError(
                f"Resume guard state v{prev.rule_version} != rule v{rule.rule_version}"
            )

        zone_basis = summarize_trusted_zones(state, rule, quarantined_shards, self._policy)
        total_active = sum(acc.active_count for acc in state.zone_accumulators.values())
        trusted_total = sum(z.trusted_count for z in zone_basis.values())
        excluded_total = sum(z.excluded_count for z in zone_basis.values())
        blocked = frozenset(quarantined_shards)

        reasons: list[ExhaustBlockReason] = []
        if total_active == 0:
            reasons.append(ExhaustBlockReason.NO_ACTIVE_EVIDENCE)
        else:
            insufficient = trusted_total < max(1, int(self._policy.min_trusted_samples))
            # A gated shard only forces a hold while there is too little clean
            # evidence to trust the barn again; once trusted evidence is ample
            # the quarantine stays on record but the system may resume, and any
            # recurring drift re-blocks through the trusted-view alerts below.
            if blocked and insufficient:
                reasons.append(ExhaustBlockReason.QUARANTINED_SHARD_PRESENT)
            if insufficient:
                reasons.append(ExhaustBlockReason.INSUFFICIENT_TRUSTED_EVIDENCE)
            for zone in VALID_ZONES:
                basis = zone_basis[zone]
                if basis.trusted_count <= 0:
                    continue
                if basis.alert_kind in (
                    DriftAlertKind.SCALD_RISK.value,
                    DriftAlertKind.COMBINED_DRIFT.value,
                ):
                    reasons.append(ExhaustBlockReason.SCALD_RISK_IN_TRUSTED_VIEW)
                elif basis.alert_kind == DriftAlertKind.GREEN_LOCK_RISK.value:
                    reasons.append(ExhaustBlockReason.GREEN_LOCK_RISK_IN_TRUSTED_VIEW)
                if self._policy.require_all_zones_band and not basis.in_loss_band:
                    reasons.append(ExhaustBlockReason.ZONE_LOSS_OUT_OF_BAND)

        # Deduplicate while preserving deterministic ordering of the enum.
        unique_reasons = tuple(dict.fromkeys(r.value for r in reasons))
        mode = ExhaustMode.ACTIVE if not unique_reasons else ExhaustMode.SUSPENDED
        evaluation_count = prev.evaluation_count + 1
        suspend_count = prev.suspend_count + (1 if mode is ExhaustMode.SUSPENDED else 0)
        last_reason = unique_reasons[0] if unique_reasons else ""
        next_state = ExhaustGuardState(
            rule_version=rule.rule_version, mode=mode,
            blocking_reasons=unique_reasons, evaluation_count=evaluation_count,
            suspend_count=suspend_count, last_decision_reason=last_reason,
        )
        decision = ExhaustResumeDecision(
            rule_version=rule.rule_version, mode=mode,
            automatic_exhaust_enabled=(mode is ExhaustMode.ACTIVE),
            blocking_reasons=unique_reasons, trusted_total_samples=trusted_total,
            excluded_quarantined_samples=excluded_total,
            quarantined_shards=tuple(sorted(blocked)), zone_basis=zone_basis,
            target_loss_rate=rule.target_loss_rate,
            min_trusted_samples=int(self._policy.min_trusted_samples),
            loss_band_ratio=float(self._policy.loss_band_ratio),
            decided_from_digest=state.canonical_digest,
        )
        return decision, next_state
