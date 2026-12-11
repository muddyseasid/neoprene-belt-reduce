"""Exact per-roll assembly, restart-safe state, and budget-aware line coalescing."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

from neoprene_belt_reduce.calender_roll_slice.contracts import (
    CanonicalSlice,
    RejectionEntry,
    SliceBatchResult,
)
from neoprene_belt_reduce.peel_force_norm.contracts import NormalizedSlice
from neoprene_belt_reduce.tooth_shard_reduce.service import ToothShardReduceService

from .contracts import (
    COALESCE_STRATEGIES,
    CoalesceBudget,
    CoalesceEvent,
    CoalesceStrategyOutcome,
    ReleaseDecision,
    RollKey,
    RollShardEvidence,
    RollStrengthReceipt,
    ROLL_ASSEMBLY_STATE_VERSION,
    STRATEGY_BARRIER,
    STRATEGY_BOUNDED,
    STRATEGY_INDEPENDENT,
    RollAssemblyError,
)

ClockFn = Callable[[], int]


def _now_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class _RollState:
    """Mutable per-roll accumulation state (not part of the public contract)."""

    key: RollKey
    recipe_version: int
    expected_shard_count: int | None = None
    contributions: dict[str, RollShardEvidence] = field(default_factory=dict)
    digests: dict[str, object] = field(default_factory=dict)  # ToothShardDigest
    rejection_counts: dict[str, int] = field(default_factory=dict)


class RollAssemblyService:
    """Assembles exact roll strength from arbitrary shard submissions.

    Contributions are upserted by stable ``contribution_key`` (the submission
    shard id scoped to the roll), so retried or replayed shards never double
    count.  Merging exact fixed-point digests is commutative and associative,
    which makes shard order and process restarts irrelevant to the result.
    """

    def __init__(self, recipe_version: int = 1, clock_ms: ClockFn | None = None) -> None:
        self._recipe_version = int(recipe_version)
        self._clock = clock_ms or _now_ms
        self._reducer = ToothShardReduceService(recipe_version=self._recipe_version)
        self._rolls: dict[RollKey, _RollState] = {}

    @property
    def recipe_version(self) -> int:
        return self._recipe_version

    def reset(self, recipe_version: int | None = None) -> None:
        if recipe_version is not None:
            self._recipe_version = int(recipe_version)
            self._reducer = ToothShardReduceService(recipe_version=self._recipe_version)
        self._rolls.clear()

    @staticmethod
    def strength_only_digest(
        slices: Sequence[CanonicalSlice], contribution_key: str, recipe_version: int
    ):
        """Reduce raw roll slices into a strength-only exact digest.

        Feature channels are zeroed because roll peel strength depends only on
        ``roller_weight`` and raw ``peel_force_n_mm``; keeping the reduction on
        raw targets makes the roll fingerprint independent of online feature
        normalization history.
        """
        normalized = tuple(
            NormalizedSlice(
                canonical_key=sl.canonical_key,
                shard_id=sl.shard_id,
                roller_id=sl.roller_id,
                sample_ts_ms=sl.sample_ts_ms,
                features=(0.0, 0.0, 0.0, 0.0),
                target_peel=sl.peel_force_n_mm,
                raw_peel=sl.peel_force_n_mm,
                roller_weight=sl.roller_weight,
                recipe_version=sl.recipe_version,
            )
            for sl in slices
        )
        return ToothShardReduceService(recipe_version=recipe_version).reduce_slices(
            normalized, shard_id=contribution_key, recipe_version=recipe_version
        )

    @staticmethod
    def _attribute_rejections(
        rejected: Sequence[RejectionEntry],
    ) -> dict[RollKey, dict[str, int]]:
        attributed: dict[RollKey, dict[str, int]] = {}
        for entry in rejected:
            line, lot, _seq = entry.canonical_key
            if not line or not lot:
                continue
            key = RollKey(line, lot)
            counts = attributed.setdefault(key, {})
            counts[entry.reason] = counts.get(entry.reason, 0) + 1
        return attributed

    def apply_slice_batch(
        self,
        batch: SliceBatchResult,
        *,
        submission_key: str,
        shard_id: str,
        payload_digest: str,
        received_at_ms: int | None = None,
        expected_shards: Mapping[str, int] | None = None,
    ) -> tuple[RollStrengthReceipt, ...]:
        """Apply one filtered intake batch to per-roll assembly state."""
        if not submission_key:
            raise RollAssemblyError("submission_key must be non-empty")
        resolved_shard = shard_id or f"sub-{submission_key}"
        received = received_at_ms if received_at_ms is not None else self._clock()

        grouped: dict[RollKey, list[CanonicalSlice]] = {}
        for sl in batch.accepted:
            grouped.setdefault(RollKey(sl.roller_line, sl.belt_lot), []).append(sl)
        rejection_by_roll = self._attribute_rejections(batch.rejected)

        receipts: list[RollStrengthReceipt] = []
        for key in sorted(grouped, key=lambda item: item.as_str()):
            slices = tuple(grouped[key])
            roll_text = key.as_str()
            contribution_key = f"{resolved_shard}::{roll_text}"
            state = self._rolls.get(key)
            if state is None:
                state = _RollState(key=key, recipe_version=self._recipe_version)
                self._rolls[key] = state
            expected = None
            if expected_shards is not None and roll_text in expected_shards:
                expected = int(expected_shards[roll_text])
                state.expected_shard_count = expected

            seqs = [sl.gauge_seq for sl in slices]
            roll_rejection_counts = dict(rejection_by_roll.get(key, {}))
            digest = self.strength_only_digest(
                slices, contribution_key, self._recipe_version
            )
            evidence = RollShardEvidence(
                contribution_key=contribution_key,
                shard_id=resolved_shard,
                submission_key=submission_key,
                payload_digest=payload_digest,
                accepted_count=len(slices),
                rejected_count=sum(roll_rejection_counts.values()),
                rejection_counts=roll_rejection_counts,
                digest_hash=digest.content_hash(),
                gauge_seq_min=min(seqs) if seqs else None,
                gauge_seq_max=max(seqs) if seqs else None,
                received_at_ms=received,
            )
            # Upsert by stable contribution key: replay/retry replaces the same
            # shard instead of appending a duplicate contribution.
            state.contributions[contribution_key] = evidence
            state.digests[contribution_key] = digest
            receipts.append(self._build_receipt(state, generated_at_ms=received))
        return tuple(receipts)

    def _merged_digest(self, state: _RollState):
        if not state.digests:
            from neoprene_belt_reduce.tooth_shard_reduce.contracts import empty_digest

            return empty_digest(f"roll:{state.key.as_str()}", state.recipe_version)
        return self._reducer.merge_digests(
            list(state.digests.values()), merged_shard_id=f"roll:{state.key.as_str()}"
        )

    def _build_receipt(
        self, state: _RollState, generated_at_ms: int | None = None
    ) -> RollStrengthReceipt:
        merged = self._merged_digest(state)
        summary = self._reducer.summarize_digest(merged)
        ordered_evidence = tuple(
            state.contributions[ckey]
            for ckey in sorted(state.contributions.keys())
            if ckey in state.contributions
        )
        rejection_totals: dict[str, int] = {}
        for ev in ordered_evidence:
            for reason, count in ev.rejection_counts.items():
                rejection_totals[reason] = rejection_totals.get(reason, 0) + count
        expected = state.expected_shard_count
        complete = expected is None or len(state.contributions) >= expected
        if generated_at_ms is None:
            stamps = [
                ev.received_at_ms
                for ev in ordered_evidence
                if ev.received_at_ms is not None
            ]
            # Deterministic receipt time: the latest contribution arrival rather
            # than a fresh wall-clock read on every query/restore.
            generated_at_ms = max(stamps) if stamps else self._clock()
        return RollStrengthReceipt(
            roller_line=state.key.roller_line,
            belt_lot=state.key.belt_lot,
            roll_key=state.key.as_str(),
            recipe_version=merged.recipe_version,
            strength_n_mm=summary.weighted_mean_peel,
            sample_count=merged.active_count,
            total_weight=summary.total_weight,
            weight_sum_fp=merged.weight_sum_fp,
            peel_weighted_fp=merged.target_sum_fp,
            digest_hash=merged.content_hash(),
            shard_count=len(state.contributions),
            shard_ids=tuple(dict.fromkeys(ev.shard_id for ev in ordered_evidence)),
            contribution_keys=tuple(sorted(state.contributions.keys())),
            complete=complete,
            expected_shard_count=expected,
            rejected_count=sum(rejection_totals.values()),
            rejection_counts=dict(sorted(rejection_totals.items())),
            evidence=ordered_evidence,
            generated_at_ms=generated_at_ms,
        )

    def receipt_for(self, key: RollKey) -> RollStrengthReceipt | None:
        state = self._rolls.get(key)
        if state is None:
            return None
        return self._build_receipt(state)

    def receipt_for_str(self, roll_key: str) -> RollStrengthReceipt | None:
        return self.receipt_for(RollKey.from_str(roll_key))

    def all_receipts(
        self, roller_line: str | None = None, belt_lot: str | None = None
    ) -> tuple[RollStrengthReceipt, ...]:
        receipts = [
            self._build_receipt(state)
            for key, state in sorted(self._rolls.items(), key=lambda item: item[0].as_str())
            if (roller_line is None or key.roller_line == roller_line)
            and (belt_lot is None or key.belt_lot == belt_lot)
        ]
        return tuple(receipts)

    def retract_contribution(self, contribution_key: str) -> RollKey | None:
        for key, state in self._rolls.items():
            if contribution_key in state.contributions:
                state.contributions.pop(contribution_key, None)
                state.digests.pop(contribution_key, None)
                if not state.contributions:
                    self._rolls.pop(key, None)
                return key
        return None

    def retract_submission_shard(self, submission_shard_id: str) -> tuple[RollStrengthReceipt, ...]:
        """Remove every roll contribution recorded under one submission shard id."""
        affected: list[RollKey] = []
        for key, state in list(self._rolls.items()):
            stale = [
                ckey
                for ckey, ev in state.contributions.items()
                if ev.shard_id == submission_shard_id
            ]
            if not stale:
                continue
            affected.append(key)
            for ckey in stale:
                state.contributions.pop(ckey, None)
                state.digests.pop(ckey, None)
            if not state.contributions:
                self._rolls.pop(key, None)
        return tuple(
            receipt
            for key in affected
            if (receipt := self.receipt_for(key)) is not None
        )

    def export_state(self) -> dict[str, object]:
        return {
            "state_version": ROLL_ASSEMBLY_STATE_VERSION,
            "recipe_version": self._recipe_version,
            "rolls": {
                key.as_str(): {
                    "roller_line": key.roller_line,
                    "belt_lot": key.belt_lot,
                    "expected_shard_count": state.expected_shard_count,
                    "contributions": {
                        ckey: ev.to_dict() for ckey, ev in sorted(state.contributions.items())
                    },
                    "digests": {
                        ckey: digest.to_dict()
                        for ckey, digest in sorted(state.digests.items())
                    },
                }
                for key, state in sorted(self._rolls.items(), key=lambda item: item[0].as_str())
            },
        }

    def restore_state(self, state: Mapping[str, object]) -> None:
        raw_rolls = state.get("rolls", {})
        if not isinstance(raw_rolls, Mapping):
            raise RollAssemblyError("roll assembly state missing 'rolls' mapping")
        version = int(state.get("recipe_version", self._recipe_version))
        self.reset(version)
        for roll_text, raw_state in raw_rolls.items():
            if not isinstance(raw_state, Mapping):
                continue
            key = RollKey.from_str(str(roll_text))
            contributions_raw = raw_state.get("contributions", {})
            digests_raw = raw_state.get("digests", {})
            state_obj = _RollState(
                key=key,
                recipe_version=version,
                expected_shard_count=(
                    None
                    if raw_state.get("expected_shard_count") is None
                    else int(raw_state["expected_shard_count"])  # type: ignore[arg-type]
                ),
            )
            if isinstance(contributions_raw, Mapping):
                for ckey, ev_raw in contributions_raw.items():
                    if isinstance(ev_raw, Mapping):
                        state_obj.contributions[str(ckey)] = RollShardEvidence.from_dict(ev_raw)
            if isinstance(digests_raw, Mapping):
                from neoprene_belt_reduce.tooth_shard_reduce.contracts import ToothShardDigest

                for ckey, dig_raw in digests_raw.items():
                    if isinstance(dig_raw, Mapping):
                        state_obj.digests[str(ckey)] = ToothShardDigest.from_dict(dig_raw)
            # Rebuild rejection totals from evidence so older snapshots stay valid.
            for ev in state_obj.contributions.values():
                for reason, count in ev.rejection_counts.items():
                    state_obj.rejection_counts[reason] = (
                        state_obj.rejection_counts.get(reason, 0) + count
                    )
            self._rolls[key] = state_obj

    def estimate_state_bytes(self) -> int:
        """Rough JSON-encoded state size used by memory-budget telemetry."""
        return len(json.dumps(self.export_state(), sort_keys=True, separators=(",", ":")))

    def __len__(self) -> int:
        return len(self._rolls)


class CoalescingGate:
    """Event-driven gate choosing when per-line receipts may be released.

    * ``independent`` releases each line immediately — fast lines are never
      blocked by slow siblings.
    * ``barrier`` holds every line until all expected lines have arrived.
    * ``bounded`` releases complete lines immediately unless siblings are
      pending, in which case it waits at most ``budget.max_wait_ms`` and then
      releases the ready line; item-budget pressure forces early release.
    """

    def __init__(
        self,
        strategy: str = STRATEGY_BOUNDED,
        budget: CoalesceBudget | None = None,
        expected_rolls: Iterable[str] | None = None,
    ) -> None:
        strategy = str(strategy).lower()
        if strategy not in COALESCE_STRATEGIES:
            raise RollAssemblyError(
                f"Unsupported coalescing strategy {strategy!r}; expected one of {COALESCE_STRATEGIES}"
            )
        self.strategy = strategy
        self.budget = budget or CoalesceBudget()
        self.budget.validate()
        self._expected = set(expected_rolls or ())
        self._first_seen: dict[str, int] = {}
        self._deadline: dict[str, int] = {}
        self._held_arrived_at: dict[str, int] = {}
        self._held_items: dict[str, int] = {}
        self.releases: list[ReleaseDecision] = []
        self.budget_pressure_flushes = 0

    @property
    def expected_rolls(self) -> frozenset[str]:
        return frozenset(self._expected)

    def register_expected(self, roll_keys: Iterable[str]) -> None:
        self._expected.update(str(key) for key in roll_keys)

    def _record_release(
        self, roll_key: str, released_at_ms: int, reason: str
    ) -> ReleaseDecision:
        arrived_at = self._held_arrived_at.pop(roll_key, released_at_ms)
        self._deadline.pop(roll_key, None)
        self._held_items.pop(roll_key, None)
        decision = ReleaseDecision(
            roll_key=roll_key,
            strategy=self.strategy,
            released_at_ms=int(released_at_ms),
            arrived_at_ms=int(arrived_at),
            wait_ms=max(0.0, float(released_at_ms - arrived_at)),
            reason=reason,
        )
        self.releases.append(decision)
        return decision

    def _release_all_held(self, now_ms: int, reason: str) -> list[ReleaseDecision]:
        decisions = [
            self._record_release(key, now_ms, reason)
            for key in sorted(self._held_arrived_at.keys())
        ]
        return decisions

    def next_deadline_ms(self) -> int | None:
        return min(self._deadline.values()) if self._deadline else None

    def pump(self, now_ms: int) -> tuple[ReleaseDecision, ...]:
        """Release bounded-wait lines whose deadline has elapsed."""
        if self.strategy != STRATEGY_BOUNDED:
            return ()
        due = sorted(key for key, deadline in self._deadline.items() if now_ms >= deadline)
        decisions = [
            self._record_release(key, self._deadline[key], "bounded_wait_deadline_flush")
            for key in due
        ]
        return tuple(decisions)

    def drain(self, now_ms: int) -> tuple[ReleaseDecision, ...]:
        """Force-release every still-held line at end of stream."""
        if not self._held_arrived_at:
            return ()
        if self.strategy == STRATEGY_BARRIER:
            reason = "barrier_end_of_stream"
        elif self.strategy == STRATEGY_BOUNDED:
            reason = "bounded_stream_drain"
        else:
            reason = "stream_drain"
        return tuple(self._release_all_held(now_ms, reason))

    def arrive(
        self, roll_key: str, now_ms: int, item_count: int = 0
    ) -> ReleaseDecision | None:
        """Register a line readiness event and return an immediate release."""
        key = str(roll_key)
        if key in self._held_arrived_at or any(d.roll_key == key for d in self.releases):
            # A line reports once per coalescing round; repeated signals are idle.
            return None
        self._first_seen.setdefault(key, int(now_ms))

        if self.strategy == STRATEGY_INDEPENDENT:
            self._held_arrived_at[key] = int(now_ms)
            self._held_items[key] = max(0, int(item_count))
            return self._record_release(key, now_ms, "per_line_immediate_flush")

        self._held_arrived_at[key] = int(now_ms)
        self._held_items[key] = max(0, int(item_count))

        if self.strategy == STRATEGY_BARRIER:
            if self._expected and self._expected.issubset(set(self._first_seen)):
                decisions = self._release_all_held(now_ms, "barrier_all_lines_arrived")
                return decisions[-1] if decisions else None
            return None

        # bounded
        all_siblings_seen = not self._expected or self._expected.issubset(set(self._first_seen))
        if all_siblings_seen:
            decisions = self._release_all_held(now_ms, "bounded_all_lines_ready_flush")
            return decisions[-1] if decisions else None

        deadline = int(now_ms + max(0.0, float(self.budget.max_wait_ms)))
        self._deadline[key] = deadline
        buffered = sum(self._held_items.values())
        if buffered > self.budget.max_buffered_items:
            self.budget_pressure_flushes += 1
            decisions = self._release_all_held(now_ms, "memory_budget_pressure_flush")
            return decisions[-1] if decisions else None
        return None

    def held_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._held_arrived_at.keys()))


class MultiLineRollCoordinator:
    """Combines :class:`RollAssemblyService` with a :class:`CoalescingGate`."""

    def __init__(
        self,
        strategy: str = STRATEGY_BOUNDED,
        budget: CoalesceBudget | None = None,
        recipe_version: int = 1,
        expected_rolls: Iterable[str] | None = None,
        clock_ms: ClockFn | None = None,
    ) -> None:
        self.assembly = RollAssemblyService(recipe_version=recipe_version, clock_ms=clock_ms)
        self.gate = CoalescingGate(
            strategy=strategy, budget=budget, expected_rolls=expected_rolls
        )

    def ingest_batch(
        self,
        batch: SliceBatchResult,
        *,
        submission_key: str,
        shard_id: str,
        payload_digest: str,
        now_ms: int,
        complete: Mapping[str, bool] | None = None,
        expected_shards: Mapping[str, int] | None = None,
    ) -> tuple[tuple[RollStrengthReceipt, ...], tuple[RollStrengthReceipt, ...]]:
        """Apply a batch, feed touched rolls to the gate, return (touched, released)."""
        touched = self.assembly.apply_slice_batch(
            batch,
            submission_key=submission_key,
            shard_id=shard_id,
            payload_digest=payload_digest,
            received_at_ms=now_ms,
            expected_shards=expected_shards,
        )
        before = len(self.gate.releases)
        for receipt in touched:
            is_complete = receipt.complete
            if complete is not None and receipt.roll_key in complete:
                is_complete = bool(complete[receipt.roll_key])
            # Only complete rolls signal line-readiness to the coalescing gate;
            # partial shards still accumulate in the exact assembly state.
            if is_complete:
                self.gate.arrive(receipt.roll_key, now_ms, item_count=receipt.sample_count)
        self.gate.pump(now_ms)
        new_decisions = self.gate.releases[before:]
        released: list[RollStrengthReceipt] = []
        seen: set[str] = set()
        for decision in new_decisions:
            if decision.roll_key in seen:
                continue
            seen.add(decision.roll_key)
            receipt = self.assembly.receipt_for_str(decision.roll_key)
            if receipt is not None:
                released.append(receipt)
        return touched, tuple(released)

    def advance(self, now_ms: int) -> tuple[RollStrengthReceipt, ...]:
        released = []
        for decision in self.gate.pump(now_ms):
            receipt = self.assembly.receipt_for_str(decision.roll_key)
            if receipt is not None:
                released.append(receipt)
        return tuple(released)

    def drain(self, now_ms: int) -> tuple[RollStrengthReceipt, ...]:
        released = []
        for decision in self.gate.drain(now_ms):
            receipt = self.assembly.receipt_for_str(decision.roll_key)
            if receipt is not None:
                released.append(receipt)
        return tuple(released)


def simulate_coalescing_strategies(
    events: Sequence[CoalesceEvent],
    budget: CoalesceBudget | None = None,
) -> dict[str, CoalesceStrategyOutcome]:
    """Run one deterministic arrival stream through all three gate strategies.

    Virtual clock only — no real sleeping — so the time trade-off is exact and
    reproducible in unit tests and replay reports.
    """
    if not events:
        raise RollAssemblyError("at least one coalesce event is required")
    budget = budget or CoalesceBudget()
    budget.validate()
    ordered = sorted(events, key=lambda event: (event.now_ms, event.roll_key))
    expected = {event.roll_key for event in ordered}
    outcomes: dict[str, CoalesceStrategyOutcome] = {}

    for strategy in COALESCE_STRATEGIES:
        gate = CoalescingGate(strategy=strategy, budget=budget, expected_rolls=expected)
        for event in ordered:
            # Pump deadlines at their exact virtual instant before the event.
            while True:
                deadline = gate.next_deadline_ms()
                if deadline is None or deadline > event.now_ms:
                    break
                gate.pump(deadline)
            gate.pump(event.now_ms)
            gate.arrive(event.roll_key, event.now_ms, item_count=event.item_count)
        last_t = ordered[-1].now_ms
        while gate.held_keys():
            deadline = gate.next_deadline_ms()
            if deadline is None:
                gate.drain(last_t)
                break
            gate.pump(deadline)
        gate.drain(last_t)
        releases = tuple(gate.releases)
        waits = [item.wait_ms for item in releases]
        released_times = [item.released_at_ms for item in releases]
        # "First line" = the release whose arrival happened earliest; its wait is
        # the latency the data-first line actually suffered.
        earliest = min(releases, key=lambda item: (item.arrived_at_ms, item.roll_key)) if releases else None
        first_wait = earliest.wait_ms if earliest is not None else 0.0
        outcomes[strategy] = CoalesceStrategyOutcome(
            strategy=strategy,
            releases=releases,
            first_line_wait_ms=first_wait,
            max_wait_ms=max(waits) if waits else 0.0,
            span_ms=(
                max(released_times) - min(item.arrived_at_ms for item in releases)
                if releases
                else 0
            ),
            budget_pressure_flushes=gate.budget_pressure_flushes,
        )
    return outcomes
