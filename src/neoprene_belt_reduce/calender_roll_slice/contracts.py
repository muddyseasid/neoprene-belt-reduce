"""Data contracts for calendering roll readings and canonical belt slices."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

FEATURE_CHANNELS: tuple[str, ...] = (
    "cord_tension_n",
    "compound_mooney",
    "nip_gap_mm",
    "roll_temp_c",
)

CHANNEL_NAMES: tuple[str, ...] = FEATURE_CHANNELS + ("peel_force_n_mm",)


@dataclass(frozen=True)
class CalenderReading:
    """Raw sensor sample collected along a chloroprene timing belt calender pass."""

    roller_line: str
    belt_lot: str
    gauge_seq: int
    roller_id: str
    sample_ts_ms: int
    cord_tension_n: float
    compound_mooney: float
    nip_gap_mm: float
    roll_temp_c: float
    peel_force_n_mm: float
    roller_weight: float = 1.0
    is_splice: bool = False
    is_padding: bool = False
    recipe_version: int = 1
    is_empty_slot: bool = False
    expires_at_ms: int | None = None

    def canonical_key(self) -> tuple[str, str, int]:
        return (self.roller_line, self.belt_lot, self.gauge_seq)


@dataclass(frozen=True)
class CanonicalSlice:
    """Validated, causally eligible, non-masked calender reading ready for scaling."""

    roller_line: str
    belt_lot: str
    gauge_seq: int
    roller_id: str
    shard_id: str
    sample_ts_ms: int
    cord_tension_n: float
    compound_mooney: float
    nip_gap_mm: float
    roll_temp_c: float
    peel_force_n_mm: float
    roller_weight: float
    recipe_version: int

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        return (self.roller_line, self.belt_lot, self.gauge_seq)

    def channel_map(self) -> dict[str, float]:
        return {
            "cord_tension_n": self.cord_tension_n,
            "compound_mooney": self.compound_mooney,
            "nip_gap_mm": self.nip_gap_mm,
            "roll_temp_c": self.roll_temp_c,
            "peel_force_n_mm": self.peel_force_n_mm,
        }


@dataclass(frozen=True)
class SliceFilterPolicy:
    """Intake gating parameters for causal cutoff and shard bucketing."""

    cutoff_ts_ms: int | None = None
    num_shards: int = 4
    min_roller_weight: float = 1e-6
    deduplicate_canonical_key: bool = True
    allowed_recipe_version: int | None = None
    #: Evaluation clock for reading expiry; defaults to wall-clock at ingest.
    now_ms: int | None = None
    #: Reject readings older than this many milliseconds relative to ``now_ms``.
    max_reading_age_ms: int | None = None
    #: Compatibility aliases for the age window.
    max_age_ms: int | None = None
    ttl_ms: int | None = None

    def effective_max_age_ms(self) -> int | None:
        """Return the configured age window across the supported field aliases."""
        if self.max_reading_age_ms is not None:
            return self.max_reading_age_ms
        if self.max_age_ms is not None:
            return self.max_age_ms
        return self.ttl_ms


@dataclass(frozen=True)
class RejectionEntry:
    """Record describing why a raw reading was filtered from the active batch."""

    canonical_key: tuple[str, str, int]
    roller_id: str
    reason: str


@dataclass(frozen=True)
class SliceBatchResult:
    """Result of filtering, canonicalizing, and sharding a raw reading batch."""

    accepted: tuple[CanonicalSlice, ...]
    rejected: tuple[RejectionEntry, ...]
    shards: dict[str, tuple[CanonicalSlice, ...]]
    cutoff_ts_ms: int | None
    mask_counts: dict[str, int] = field(default_factory=dict)


def canonical_slice_to_dict(sl: CanonicalSlice) -> dict[str, object]:
    """Serialize a canonical slice to a JSON-safe dictionary for snapshot state."""
    return {
        "roller_line": sl.roller_line,
        "belt_lot": sl.belt_lot,
        "gauge_seq": sl.gauge_seq,
        "roller_id": sl.roller_id,
        "shard_id": sl.shard_id,
        "sample_ts_ms": sl.sample_ts_ms,
        "cord_tension_n": sl.cord_tension_n,
        "compound_mooney": sl.compound_mooney,
        "nip_gap_mm": sl.nip_gap_mm,
        "roll_temp_c": sl.roll_temp_c,
        "peel_force_n_mm": sl.peel_force_n_mm,
        "roller_weight": sl.roller_weight,
        "recipe_version": sl.recipe_version,
    }


def canonical_slice_from_dict(data: Mapping[str, object]) -> CanonicalSlice:
    """Rebuild a canonical slice from :func:`canonical_slice_to_dict` output."""
    return CanonicalSlice(
        roller_line=str(data["roller_line"]),
        belt_lot=str(data["belt_lot"]),
        gauge_seq=int(data["gauge_seq"]),
        roller_id=str(data["roller_id"]),
        shard_id=str(data["shard_id"]),
        sample_ts_ms=int(data["sample_ts_ms"]),
        cord_tension_n=float(data["cord_tension_n"]),
        compound_mooney=float(data["compound_mooney"]),
        nip_gap_mm=float(data["nip_gap_mm"]),
        roll_temp_c=float(data["roll_temp_c"]),
        peel_force_n_mm=float(data["peel_force_n_mm"]),
        roller_weight=float(data["roller_weight"]),
        recipe_version=int(data["recipe_version"]),
    )
