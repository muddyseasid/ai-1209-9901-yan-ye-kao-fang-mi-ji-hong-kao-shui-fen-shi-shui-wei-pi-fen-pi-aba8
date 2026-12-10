"""Public contracts for automatic exhaust (dehumidification) resume gating.

The resume guard decides whether automatic exhaust damper control may run based
on the *trusted* per-zone moisture-loss view: readings belonging to shards
quarantined by ``scald_drift_gate`` (suspected scald / green-lock drift) are
excluded from every mean and evidence count that feeds this decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Tuple


class ExhaustMode(str, Enum):
    """Operational mode of automatic exhaust (dehumidification) control."""

    ACTIVE = "active"
    """Automatic exhaust control is allowed to step the exhaust damper."""

    SUSPENDED = "suspended"
    """Automatic exhaust control is held until trusted evidence clears the gate."""


class ExhaustBlockReason(str, Enum):
    """Machine-readable reason codes explaining a suspend/hold decision."""

    QUARANTINED_SHARD_PRESENT = "quarantined_shard_present"
    """At least one shard carrying suspected scald/green-lock readings is gated."""

    SCALD_RISK_IN_TRUSTED_VIEW = "scald_risk_in_trusted_view"
    """Trusted (non-quarantined) zone aggregation still classifies scald risk."""

    GREEN_LOCK_RISK_IN_TRUSTED_VIEW = "green_lock_risk_in_trusted_view"
    """Trusted zone aggregation still classifies recurring green-lock risk."""

    ZONE_LOSS_OUT_OF_BAND = "zone_loss_out_of_band"
    """A trusted zone mean moisture-loss rate is outside the configured safe band."""

    INSUFFICIENT_TRUSTED_EVIDENCE = "insufficient_trusted_evidence"
    """Too few non-quarantined samples to justify resuming automatic exhaust."""

    NO_ACTIVE_EVIDENCE = "no_active_evidence"
    """No active telemetry exists yet in the current curing window."""


@dataclass(frozen=True)
class ExhaustResumePolicy:
    """Tunable hysteresis thresholds for the automatic exhaust resume gate."""

    min_trusted_samples: int = 6
    """Minimum non-quarantined samples required before resume is permitted."""

    loss_band_ratio: float = 0.4
    """Allowed fractional deviation of trusted zone mean loss around the rule target."""

    require_all_zones_band: bool = True
    """When True, every zone carrying trusted evidence must stay inside the band."""


@dataclass(frozen=True)
class TrustedZoneSummary:
    """Per-zone moisture-loss aggregation computed only from non-quarantined shards."""

    zone: str
    rule_version: int
    trusted_count: int
    excluded_count: int
    mean_loss_rate: float
    mean_dry_bulb_c: float
    mean_wet_bulb_c: float
    lower_loss_band: float
    upper_loss_band: float
    in_loss_band: bool
    alert_kind: str


@dataclass(frozen=True)
class ExhaustGuardState:
    """Persisted operational mode of the resume guard for one rule generation."""

    rule_version: int
    mode: ExhaustMode = ExhaustMode.ACTIVE
    blocking_reasons: Tuple[str, ...] = field(default_factory=tuple)
    evaluation_count: int = 0
    suspend_count: int = 0
    last_decision_reason: str = ""

    @property
    def automatic_exhaust_enabled(self) -> bool:
        return self.mode is ExhaustMode.ACTIVE


@dataclass(frozen=True)
class ExhaustResumeDecision:
    """Result of evaluating whether automatic exhaust may run, with full evidence."""

    rule_version: int
    mode: ExhaustMode
    automatic_exhaust_enabled: bool
    blocking_reasons: Tuple[str, ...]
    trusted_total_samples: int
    excluded_quarantined_samples: int
    quarantined_shards: Tuple[str, ...]
    zone_basis: Dict[str, TrustedZoneSummary]
    target_loss_rate: float
    min_trusted_samples: int
    loss_band_ratio: float
    decided_from_digest: str
