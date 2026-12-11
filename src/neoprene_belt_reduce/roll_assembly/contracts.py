"""Contracts for roll-scoped peel-strength assembly and multi-line coalescing.

A *roll* is the canonical production identity ``(roller_line, belt_lot)``.  All
gauge samples of one roll, however they are split into shard submissions,
reordered in transit, or replayed after a process restart, must assemble into the
same exact fixed-point strength statistics as a single whole-roll submission.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

ROLL_ASSEMBLY_STATE_VERSION: int = 1

#: Coalescing strategies for the multi-line trade-off gate.
STRATEGY_INDEPENDENT = "independent"
STRATEGY_BARRIER = "barrier"
STRATEGY_BOUNDED = "bounded"
COALESCE_STRATEGIES: tuple[str, ...] = (
    STRATEGY_INDEPENDENT,
    STRATEGY_BARRIER,
    STRATEGY_BOUNDED,
)

#: Existing verification budget (tests/test_calender_replay_kit.py).
DEFAULT_PEAK_MEMORY_KIB: float = 64_000.0
DEFAULT_COALESCE_MAX_WAIT_MS: float = 50.0
DEFAULT_MAX_BUFFERED_ITEMS: int = 100_000
DEFAULT_MAX_ELAPSED_MS: float = 10_000.0


class RollAssemblyError(ValueError):
    """Raised when roll assembly input violates its state contracts."""


@dataclass(frozen=True)
class RollKey:
    """Stable roll identity isolated per calender roller line and belt lot."""

    roller_line: str
    belt_lot: str

    def as_tuple(self) -> tuple[str, str]:
        return (self.roller_line, self.belt_lot)

    def as_str(self) -> str:
        return f"{self.roller_line}|{self.belt_lot}"

    @classmethod
    def from_str(cls, value: str) -> "RollKey":
        line, separator, lot = str(value).partition("|")
        if not separator or not line or not lot:
            raise RollAssemblyError(f"Invalid roll key {value!r}; expected 'roller_line|belt_lot'")
        return cls(line, lot)


@dataclass(frozen=True)
class RollShardEvidence:
    """Audit basis for one shard contribution to a roll receipt."""

    contribution_key: str
    shard_id: str
    submission_key: str
    payload_digest: str
    accepted_count: int
    rejected_count: int
    rejection_counts: dict[str, int] = field(default_factory=dict)
    digest_hash: str = ""
    gauge_seq_min: int | None = None
    gauge_seq_max: int | None = None
    received_at_ms: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "contribution_key": self.contribution_key,
            "shard_id": self.shard_id,
            "submission_key": self.submission_key,
            "payload_digest": self.payload_digest,
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "rejection_counts": dict(sorted(self.rejection_counts.items())),
            "digest_hash": self.digest_hash,
            "gauge_seq_min": self.gauge_seq_min,
            "gauge_seq_max": self.gauge_seq_max,
            "received_at_ms": self.received_at_ms,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "RollShardEvidence":
        raw_counts = data.get("rejection_counts", {})
        counts = {
            str(reason): int(count)
            for reason, count in dict(raw_counts).items()  # type: ignore[arg-type]
        } if isinstance(raw_counts, Mapping) else {}
        return cls(
            contribution_key=str(data["contribution_key"]),
            shard_id=str(data["shard_id"]),
            submission_key=str(data["submission_key"]),
            payload_digest=str(data["payload_digest"]),
            accepted_count=int(data["accepted_count"]),
            rejected_count=int(data["rejected_count"]),
            rejection_counts=counts,
            digest_hash=str(data.get("digest_hash", "")),
            gauge_seq_min=None if data.get("gauge_seq_min") is None else int(data["gauge_seq_min"]),  # type: ignore[arg-type]
            gauge_seq_max=None if data.get("gauge_seq_max") is None else int(data["gauge_seq_max"]),  # type: ignore[arg-type]
            received_at_ms=None if data.get("received_at_ms") is None else int(data["received_at_ms"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class RollStrengthReceipt:
    """Strength answer plus the exact basis it was derived from.

    ``strength_n_mm`` is the roller-weighted mean peel force in N/mm, quantized
    to 1e-6 with ``ROUND_HALF_EVEN`` from exact ``10^12`` integer sums.  The
    aliases ``peel_strength_n_mm`` and ``weighted_mean_peel`` carry the same
    value for entry-point compatibility.
    """

    roller_line: str
    belt_lot: str
    roll_key: str
    recipe_version: int
    strength_n_mm: float
    sample_count: int
    total_weight: float
    weight_sum_fp: int
    peel_weighted_fp: int
    digest_hash: str
    shard_count: int
    shard_ids: tuple[str, ...]
    contribution_keys: tuple[str, ...]
    complete: bool
    expected_shard_count: int | None
    rejected_count: int
    rejection_counts: dict[str, int]
    evidence: tuple[RollShardEvidence, ...]
    generated_at_ms: int

    @property
    def peel_strength_n_mm(self) -> float:
        return self.strength_n_mm

    @property
    def weighted_mean_peel(self) -> float:
        return self.strength_n_mm

    def derivation(self) -> dict[str, object]:
        """Human-readable exact derivation of the reported strength."""
        return {
            "formula": "strength_n_mm = sum(roller_weight_fp * peel_fp) / sum(roller_weight_fp) / 10^12",
            "weight_sum_fp": str(self.weight_sum_fp),
            "peel_weighted_fp": str(self.peel_weighted_fp),
            "scale": 10**12,
            "sample_count": self.sample_count,
            "shard_count": self.shard_count,
            "digest_hash": self.digest_hash,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "roller_line": self.roller_line,
            "belt_lot": self.belt_lot,
            "roll_key": self.roll_key,
            "recipe_version": self.recipe_version,
            "strength": self.strength_n_mm,
            "strength_n_mm": self.strength_n_mm,
            "peel_strength_n_mm": self.strength_n_mm,
            "weighted_mean_peel": self.strength_n_mm,
            "sample_count": self.sample_count,
            "total_weight": self.total_weight,
            "weight_sum_fp": str(self.weight_sum_fp),
            "peel_weighted_fp": str(self.peel_weighted_fp),
            "digest_hash": self.digest_hash,
            "shard_count": self.shard_count,
            "shard_ids": list(self.shard_ids),
            "contribution_keys": list(self.contribution_keys),
            "complete": self.complete,
            "expected_shard_count": self.expected_shard_count,
            "rejected_count": self.rejected_count,
            "rejection_counts": dict(sorted(self.rejection_counts.items())),
            "evidence": [item.to_dict() for item in self.evidence],
            "basis": self.derivation(),
            "generated_at_ms": self.generated_at_ms,
        }


@dataclass(frozen=True)
class CoalesceBudget:
    """Time and memory budgets for the multi-line coalescing trade-off."""

    max_wait_ms: float = DEFAULT_COALESCE_MAX_WAIT_MS
    max_buffered_items: int = DEFAULT_MAX_BUFFERED_ITEMS
    max_peak_memory_kib: float = DEFAULT_PEAK_MEMORY_KIB
    max_elapsed_ms: float = DEFAULT_MAX_ELAPSED_MS

    def validate(self) -> None:
        if self.max_wait_ms < 0 or not math.isfinite(self.max_wait_ms):
            raise RollAssemblyError("max_wait_ms must be a non-negative finite number")
        if self.max_buffered_items < 1:
            raise RollAssemblyError("max_buffered_items must be >= 1")
        if self.max_peak_memory_kib <= 0:
            raise RollAssemblyError("max_peak_memory_kib must be > 0")
        if self.max_elapsed_ms <= 0:
            raise RollAssemblyError("max_elapsed_ms must be > 0")


@dataclass(frozen=True)
class CoalesceEvent:
    """One line/roll readiness signal in a multi-line arrival stream."""

    roll_key: str
    now_ms: int
    item_count: int = 1


@dataclass(frozen=True)
class ReleaseDecision:
    """A single gate release decision with its wait-time evidence."""

    roll_key: str
    strategy: str
    released_at_ms: int
    arrived_at_ms: int
    wait_ms: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "roll_key": self.roll_key,
            "strategy": self.strategy,
            "released_at_ms": self.released_at_ms,
            "arrived_at_ms": self.arrived_at_ms,
            "wait_ms": round(float(self.wait_ms), 3),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CoalesceStrategyOutcome:
    """Deterministic release timeline for one coalescing strategy."""

    strategy: str
    releases: tuple[ReleaseDecision, ...]
    first_line_wait_ms: float
    max_wait_ms: float
    span_ms: int
    budget_pressure_flushes: int

    def to_dict(self) -> dict[str, object]:
        waits = [item.wait_ms for item in self.releases]
        return {
            "strategy": self.strategy,
            "releases": [item.to_dict() for item in self.releases],
            "first_line_wait_ms": round(self.first_line_wait_ms, 3),
            "max_wait_ms": round(self.max_wait_ms, 3),
            "span_ms": self.span_ms,
            "budget_pressure_flushes": self.budget_pressure_flushes,
        }
