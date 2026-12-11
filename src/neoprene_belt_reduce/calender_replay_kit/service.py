"""Six-mode parity engine, fault-injection replay suite, and streaming benchmark runner."""

from __future__ import annotations

import hashlib
import os
import random
import shutil
import tempfile
import time
import tracemalloc
from dataclasses import dataclass
from typing import Sequence

from neoprene_belt_reduce.belt_snapshot_db import (
    BeltSnapshotDbService,
    ConcurrencyConflictError,
    IdempotencyConflictError,
)
from neoprene_belt_reduce.calender_roll_slice import (
    CHANNEL_NAMES,
    CalenderReading,
    CalenderRollSliceService,
    CanonicalSlice,
    SliceFilterPolicy,
)
from neoprene_belt_reduce.delam_drift_fence import DelamDriftFenceService, DriftFenceConfig
from neoprene_belt_reduce.elastomer_grad_step import ElastomerGradStepService, GradStepConfig
from neoprene_belt_reduce.peel_force_norm import PeelForceNormService
from neoprene_belt_reduce.roll_assembly import (
    DEFAULT_COALESCE_MAX_WAIT_MS,
    DEFAULT_MAX_ELAPSED_MS,
    DEFAULT_PEAK_MEMORY_KIB,
    CoalesceBudget,
    CoalesceEvent,
    RollKey,
    simulate_coalescing_strategies,
)
from neoprene_belt_reduce.tooth_shard_reduce import ToothShardReduceService

from .contracts import (
    BenchmarkReport,
    FaultReplayReport,
    FaultScenarioResult,
    ModeOutcome,
    RollReplayCheck,
    RollShardReplayReport,
    SixModeParityReport,
)

_LINES = ("CAL-LINE-01", "CAL-LINE-02", "CAL-LINE-03")
_ROLLERS = ("TOP-NIP-A", "MID-CAL-B", "BOT-FRIC-C")

#: Fixed causal/expiry clock for the deterministic roll-shard recovery scenario.
ROLL_SCENARIO_NOW_MS = 1_700_000_010_000
ROLL_SCENARIO_BASE_TS = 1_700_000_000_000
ROLL_SCENARIO_MAX_AGE_MS = 60_000


@dataclass(frozen=True)
class RollScenarioRoll:
    """One line/roll fixture with valid samples plus empty/expired decoys."""

    tag: str
    roller_line: str
    belt_lot: str
    readings: tuple[CalenderReading, ...]
    empty_slot: CalenderReading
    expired_reading: CalenderReading

    @property
    def key(self) -> RollKey:
        return RollKey(self.roller_line, self.belt_lot)

    @property
    def key_str(self) -> str:
        return self.key.as_str()


def _scenario_reading(
    roller_line: str,
    belt_lot: str,
    gauge_seq: int,
    sample_ts_ms: int,
    mooney: float,
    peel: float,
    weight: float,
    rng: random.Random,
    roller_id: str | None = None,
    **extra: object,
) -> CalenderReading:
    tension = round(240.0 + rng.uniform(-6.0, 6.0), 4)
    nip_gap = round(1.45 + rng.uniform(-0.05, 0.05), 4)
    temp_c = round(78.5 + rng.uniform(-2.0, 2.0), 4)
    return CalenderReading(
        roller_line=roller_line,
        belt_lot=belt_lot,
        gauge_seq=gauge_seq,
        roller_id=roller_id or _ROLLERS[gauge_seq % len(_ROLLERS)],
        sample_ts_ms=sample_ts_ms,
        cord_tension_n=tension,
        compound_mooney=mooney,
        nip_gap_mm=nip_gap,
        roll_temp_c=temp_c,
        peel_force_n_mm=peel,
        roller_weight=weight,
        is_splice=False,
        is_padding=False,
        recipe_version=1,
        **extra,  # type: ignore[arg-type]
    )


def build_roll_shard_scenario(seed: int = 42) -> tuple[RollScenarioRoll, ...]:
    """Build mixed-line rolls: two normal CR lines and one high-Mooney line.

    Each roll also carries one explicit empty-slot marker and one expired
    reading so rejection accounting is exercised together with recovery.
    """
    rng = random.Random(seed + 2611)
    specs = (
        ("A", "CAL-LINE-01", "CR-ROLL-A", 48.0, 18.60, 10),
        ("B", "CAL-LINE-02", "CR-ROLL-B", 51.0, 18.10, 10),
        ("HM", "CAL-LINE-03", "CR-ROLL-HM", 85.0, 13.90, 8),
    )
    rolls: list[RollScenarioRoll] = []
    for roll_idx, (tag, line, lot, mooney_base, peel_base, count) in enumerate(specs):
        readings: list[CalenderReading] = []
        for i in range(count):
            seq = i + 1
            mooney = round(mooney_base + rng.uniform(-1.2, 1.2), 4)
            peel = round(peel_base + rng.uniform(-0.18, 0.18), 4)
            weight = round(rng.uniform(0.9, 1.3), 4)
            readings.append(
                _scenario_reading(
                    line, lot, seq, ROLL_SCENARIO_BASE_TS + (i + 1) * 250,
                    mooney, peel, weight, rng,
                )
            )
        empty_slot = CalenderReading(
            roller_line=line, belt_lot=lot, gauge_seq=9000 + roll_idx * 10 + 1,
            roller_id="EMPTY-SLOT", sample_ts_ms=ROLL_SCENARIO_BASE_TS + 5000,
            cord_tension_n=0.0, compound_mooney=0.0, nip_gap_mm=0.0, roll_temp_c=0.0,
            peel_force_n_mm=0.0, roller_weight=1.0, is_empty_slot=True,
        )
        expired = _scenario_reading(
            line, lot, 8000 + roll_idx * 10 + 1,
            ROLL_SCENARIO_NOW_MS - 120_000,
            mooney_base, peel_base - 0.4, 1.0, rng, roller_id="LAB-RETEST-EXPIRED",
        )
        rolls.append(
            RollScenarioRoll(tag, line, lot, tuple(readings), empty_slot, expired)
        )
    return tuple(rolls)


def build_roll_shard_events(
    rolls: Sequence[RollScenarioRoll], seed: int = 42
) -> tuple[dict[str, object], ...]:
    """Split every roll into three pieces, attach decoys, and shuffle arrival."""
    events: list[dict[str, object]] = []
    for roll in rolls:
        items = list(roll.readings)
        cuts = (0, len(items) // 3, 2 * len(items) // 3, len(items))
        pieces = [items[cuts[i]:cuts[i + 1]] for i in range(3) if cuts[i + 1] > cuts[i]]
        for piece_idx, piece in enumerate(pieces):
            rows = list(piece)
            if piece_idx == 0:
                rows.append(roll.empty_slot)
            if piece_idx == len(pieces) - 1:
                rows.append(roll.expired_reading)
            tag = roll.tag
            events.append(
                {
                    "roll_tag": tag,
                    "roll_key": roll.key_str,
                    "piece_index": piece_idx + 1,
                    "submission_key": f"roll-{tag}-piece-{piece_idx + 1}",
                    "shard_id": f"roll-{tag}-piece-{piece_idx + 1}",
                    "rows": tuple(rows),
                    "valid_count": len(piece),
                }
            )
    order_rng = random.Random(seed + 777)
    shuffled = list(events)
    order_rng.shuffle(shuffled)
    return tuple(shuffled)


def generate_calender_dataset(
    num_items: int = 24,
    seed: int = 42,
    recipe_version: int = 1,
    base_ts_ms: int = 1_700_000_000_000,
    offset_shift: float = 0.0,
) -> tuple[CalenderReading, ...]:
    """Synthesize deterministic chloroprene timing belt calender sensor readings."""
    rng = random.Random(seed)
    items: list[CalenderReading] = []
    for idx in range(num_items):
        tension = round(240.0 + offset_shift + rng.uniform(-14.5, 14.5), 4)
        mooney = round(48.0 + rng.uniform(-3.2, 3.2), 4)
        nip_gap = round(1.45 + rng.uniform(-0.08, 0.08), 4)
        temp_c = round(78.5 + rng.uniform(-4.0, 4.0), 4)
        peel = round(
            18.4 + 0.04 * (tension - (240.0 + offset_shift)) - 0.25 * (mooney - 48.0)
            - 2.1 * (nip_gap - 1.45) + 0.08 * (temp_c - 78.5) + rng.uniform(-0.35, 0.35),
            4,
        )
        items.append(
            CalenderReading(
                _LINES[idx % 3], f"CR-2026-B{(idx // 12) + 1:02d}", idx + 1, _ROLLERS[idx % 3],
                base_ts_ms + idx * 250, tension, mooney, nip_gap, temp_c, peel,
                round(rng.uniform(0.8, 1.4), 4), False, False, recipe_version,
            )
        )
    return tuple(items)


class CalenderReplayKitService:
    """Executes parity audits, fault-injection replays, and bounded-memory benchmarks."""

    def __init__(
        self, grad_config: GradStepConfig | None = None, drift_config: DriftFenceConfig | None = None
    ) -> None:
        self._slicer = CalenderRollSliceService(default_num_shards=4)
        self._grad_cfg = grad_config or GradStepConfig()
        self._drift_cfg = drift_config or DriftFenceConfig()

    def _run_partitioned_mode(
        self, mode: str, chunks: Sequence[Sequence[CanonicalSlice]], ver: int
    ) -> ModeOutcome:
        norm = PeelForceNormService(recipe_version=ver)
        reducer = ToothShardReduceService(recipe_version=ver)
        grad = ElastomerGradStepService(config=self._grad_cfg, recipe_version=ver)
        drift = DelamDriftFenceService(config=self._drift_cfg, recipe_version=ver)
        for chunk in chunks:
            if chunk:
                norm.fit_slices(chunk)
        snap = norm.export_snapshot()
        digests = []
        for idx, chunk in enumerate(chunks):
            if not chunk:
                continue
            dig = reducer.reduce_slices(norm.transform_slices(chunk, snapshot=snap), f"{mode}-p-{idx:03d}", ver)
            digests.append(dig)
            grad.accumulate_digest(dig)
        merged = reducer.merge_digests(digests, merged_shard_id=f"{mode}-merged")
        summary, step, verdict = reducer.summarize_digest(merged), grad.commit_step(), drift.evaluate_digest(merged)
        return ModeOutcome(
            mode, merged.active_count, summary.content_hash, summary.weighted_mean_peel,
            step.weights, step.bias, verdict.drift_score,
            {ch: snap.channels[ch].mean_value() for ch in CHANNEL_NAMES},
            {ch: snap.channels[ch].std_value() for ch in CHANNEL_NAMES},
        )

    def run_six_mode_parity(
        self, readings: Sequence[CalenderReading] | None = None, micro_batch_size: int = 3, seed: int = 42
    ) -> SixModeParityReport:
        """Verify bit-identical outputs across six ingestion and batching topologies."""
        base = readings if readings is not None else generate_calender_dataset(24, seed=seed)
        if not base:
            raise ValueError("readings must be non-empty")
        ver, cutoff = base[0].recipe_version, max(r.sample_ts_ms for r in base)
        policy = SliceFilterPolicy(cutoff_ts_ms=cutoff, num_shards=4, allowed_recipe_version=ver)
        slices = self._slicer.ingest_batch(base, policy=policy).accepted
        shuffled_raw = list(base)
        random.Random(seed + 17).shuffle(shuffled_raw)
        shuf_slices = self._slicer.ingest_batch(shuffled_raw, policy=policy).accepted

        padded_raw = list(base) + [
            CalenderReading("CAL-LINE-02", "FUTURE-LOT", 9999, "MID-CAL-B", cutoff + 5000, 500.0, 70.0, 2.5, 110.0, 2.0, recipe_version=ver)
        ]
        for idx in range(4):
            padded_raw.insert(
                idx * 2,
                CalenderReading(
                    "CAL-LINE-01", "PAD-LOT", 9000 + idx, "TOP-NIP-A", cutoff - 10,
                    9999.0, 999.0, 9.9, 400.0, 0.01, is_padding=(idx % 2 == 0), is_splice=(idx % 2 == 1), recipe_version=ver,
                ),
            )
        pad_slices = self._slicer.ingest_batch(padded_raw, policy=policy).accepted
        mb = max(1, micro_batch_size)
        outcomes = {
            "single": self._run_partitioned_mode("single", self._slicer.partition_micro_batches(slices, 1), ver),
            "micro": self._run_partitioned_mode("micro", self._slicer.partition_micro_batches(slices, mb), ver),
            "full": self._run_partitioned_mode("full", (slices,), ver),
            "shuffled": self._run_partitioned_mode("shuffled", self._slicer.partition_micro_batches(shuf_slices, mb), ver),
            "sharded": self._run_partitioned_mode("sharded", list(self._slicer.partition_by_roller_line(slices).values()), ver),
            "padded": self._run_partitioned_mode("padded", (pad_slices,), ver),
        }
        ref = outcomes["full"]
        ref_key = (ref.digest_hash, ref.weights, ref.bias, ref.drift_score, ref.channel_means, ref.channel_stds)
        mismatches = tuple(
            f"{name}: parity mismatch"
            for name, out in sorted(outcomes.items())
            if (out.digest_hash, out.weights, out.bias, out.drift_score, out.channel_means, out.channel_stds) != ref_key
        )
        return SixModeParityReport(not mismatches, "full", ref.digest_hash, mismatches, outcomes)

    def run_fault_replay(self, seed: int = 42) -> FaultReplayReport:
        """Execute parity, idempotency, late retraction, rollback purge, and quarantine checks."""
        parity = self.run_six_mode_parity(seed=seed)
        scenarios = [FaultScenarioResult("six_mode_parity", parity.all_equal, f"hash={parity.reference_digest_hash[:16]}")]
        db = BeltSnapshotDbService(":memory:")
        try:
            g = db.ensure_genesis({"recipe_version": 1})
            da, db_hex = hashlib.sha256(b"a").hexdigest(), hashlib.sha256(b"b").hexdigest()
            r1 = db.commit_submission("key-01", da, "shard-a", 6, {"v": 2}, expected_generation=g.generation)
            r2 = db.commit_submission("key-01", da, "shard-a", 6, {"v": 2})
            conflict_ok = False
            try:
                db.commit_submission("key-01", db_hex, "shard-a", 6, {"v": 3})
            except IdempotencyConflictError:
                conflict_ok = True
            scenarios.append(FaultScenarioResult(
                "idempotent_replay_and_conflict",
                r1.status == "committed" and r2.status == "duplicate_noop" and conflict_ok,
                f"first={r1.status} replay={r2.status} conflict={conflict_ok}",
            ))

            data = generate_calender_dataset(12, seed=seed + 3)
            slices = self._slicer.ingest_batch(data).accepted
            norm = PeelForceNormService(recipe_version=1)
            normed = norm.transform_slices(slices, snapshot=norm.fit_slices(slices))
            red = ToothShardReduceService(recipe_version=1)
            d1, d2 = red.reduce_slices(normed[:6], "shard-keep"), red.reduce_slices(normed[6:], "shard-late")
            red.register_shard(d1)
            red.register_shard(d2)
            red.revoke_shard("shard-late")
            scenarios.append(FaultScenarioResult(
                "late_roller_retraction_exact",
                red.active_digest.content_hash() == d1.content_hash(),
                f"remaining={red.active_digest.active_count}",
            ))

            grad = ElastomerGradStepService(config=self._grad_cfg, recipe_version=1)
            v1_opt = grad.export_snapshot()
            grad.accumulate_digest(d1)
            rb = db.rollback_to_version(1, expected_generation=r1.generation)
            grad.restore_snapshot(v1_opt)
            stale_blocked = False
            try:
                db.commit_submission("key-stale", db_hex, "shard-x", 1, {"v": 9}, expected_generation=g.generation)
            except ConcurrencyConflictError:
                stale_blocked = True
            scenarios.append(FaultScenarioResult(
                "rollback_pending_purge_and_fence",
                grad.pending_samples == 0 and rb.new_generation > r1.generation and stale_blocked,
                f"pending={grad.pending_samples} new_gen={rb.new_generation}",
            ))

            outliers = list(data) + [
                CalenderReading("CAL-LINE-03", "CR-OUT", 500 + i, "OUTLIER-ROLL-Z", 1_700_000_100_000 + i * 100, 240.0, 48.0, 1.45, 78.5, 3.2)
                for i in range(3)
            ]
            o_sl = self._slicer.ingest_batch(outliers).accepted
            o_norm = PeelForceNormService(recipe_version=1)
            o_dig = ToothShardReduceService(recipe_version=1).reduce_slices(
                o_norm.transform_slices(o_sl, snapshot=o_norm.fit_slices(o_sl)), "outlier-mix"
            )
            verdict = DelamDriftFenceService(config=self._drift_cfg, recipe_version=1).evaluate_digest(o_dig)
            q_ok = (
                "OUTLIER-ROLL-Z" in verdict.quarantined_rollers
                and "OUTLIER-ROLL-Z" not in verdict.active_weights
                and abs(sum(verdict.active_weights.values()) - 1.0) < 1e-6
            )
            scenarios.append(FaultScenarioResult("outlier_roller_quarantine", q_ok, f"quarantined={list(verdict.quarantined_rollers)}"))
        finally:
            db.close()

        roll_report = self.run_roll_shard_replay(seed=seed)
        scenarios.append(
            FaultScenarioResult(
                "roll_shard_recovery_line_isolation",
                roll_report.all_passed,
                f"checks={sum(1 for c in roll_report.checks if c.passed)}/"
                f"{len(roll_report.checks)} mem={roll_report.peak_memory_kib:.1f}KiB",
            )
        )
        return FaultReplayReport(all(s.passed for s in scenarios), tuple(scenarios))

    def run_roll_shard_replay(self, seed: int = 42) -> RollShardReplayReport:
        """Audit shard interruption/restart parity, line isolation, rejection, and coalescing."""
        from neoprene_belt_reduce.pipeline import CalenderPipeline

        checks: list[RollReplayCheck] = []

        def add_check(name: str, passed: bool, detail: str) -> None:
            checks.append(RollReplayCheck(name, bool(passed), detail))

        rolls = build_roll_shard_scenario(seed=seed)
        events = build_roll_shard_events(rolls, seed=seed)
        budget = CoalesceBudget(
            max_wait_ms=DEFAULT_COALESCE_MAX_WAIT_MS,
            max_peak_memory_kib=DEFAULT_PEAK_MEMORY_KIB,
            max_elapsed_ms=DEFAULT_MAX_ELAPSED_MS,
        )

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t_start = time.perf_counter()
        tmpdir = tempfile.mkdtemp(prefix="neoprene-roll-replay-")
        db_path = os.path.join(tmpdir, "roll_ledger.db")
        try:
            # ---- Reference: every roll submitted whole through the same entry ----
            ref_pipeline = CalenderPipeline(":memory:")
            ref_receipts: dict[str, dict[str, object]] = {}
            try:
                for roll in rolls:
                    rows = list(roll.readings) + [roll.empty_slot, roll.expired_reading]
                    res = ref_pipeline.submit_batch(
                        f"whole-{roll.tag}", rows, shard_id=f"whole-{roll.tag}",
                        cutoff_ts_ms=ROLL_SCENARIO_NOW_MS,
                        now_ts_ms=ROLL_SCENARIO_NOW_MS,
                        max_reading_age_ms=ROLL_SCENARIO_MAX_AGE_MS,
                    )
                    receipts = res["roll_receipts"]
                    if len(receipts) != 1:
                        raise AssertionError(f"whole submission for {roll.key_str} returned {len(receipts)} receipts")
                    ref_receipts[roll.key_str] = receipts[0]
            finally:
                ref_pipeline.close()

            # A genuinely isolated LINE-02 run on its own fresh ledger/assembly.
            b_roll = rolls[1]
            iso_pipeline = CalenderPipeline(":memory:")
            try:
                iso_res = iso_pipeline.submit_batch(
                    "iso-LINE-02-ONLY",
                    list(b_roll.readings) + [b_roll.empty_slot, b_roll.expired_reading],
                    shard_id="iso-LINE-02-ONLY",
                    cutoff_ts_ms=ROLL_SCENARIO_NOW_MS,
                    now_ts_ms=ROLL_SCENARIO_NOW_MS,
                    max_reading_age_ms=ROLL_SCENARIO_MAX_AGE_MS,
                )
                iso_b_receipt = iso_res["roll_receipts"][0]
            finally:
                iso_pipeline.close()

            # ---- Sharded, shuffled, with two process restarts on a file ledger ----
            pipeline = CalenderPipeline(db_path)
            partial: dict[str, tuple[float, str, int]] = {}
            mask_totals: dict[str, int] = {}
            audit_sample_by_key: dict[str, int] = {}
            duplicate_ok = False
            duplicate_strength_ok = False
            restart_restore_ok = True
            restart_detail = "no restart checkpoint"
            try:
                for idx, event in enumerate(events):
                    res = pipeline.submit_batch(
                        str(event["submission_key"]),
                        event["rows"],  # type: ignore[arg-type]
                        shard_id=str(event["shard_id"]),
                        cutoff_ts_ms=ROLL_SCENARIO_NOW_MS,
                        now_ts_ms=ROLL_SCENARIO_NOW_MS,
                        max_reading_age_ms=ROLL_SCENARIO_MAX_AGE_MS,
                    )
                    if res["status"] != "committed":
                        raise AssertionError(
                            f"event {event['submission_key']} status {res['status']}"
                        )
                    for reason, count in res["mask_counts"].items():
                        mask_totals[reason] = mask_totals.get(reason, 0) + int(count)
                    audit_sample_by_key[str(event["submission_key"])] = int(res["accepted_count"])
                    for receipt in res["roll_receipts"]:
                        partial[str(receipt["roll_key"])] = (
                            float(receipt["strength_n_mm"]),
                            str(receipt["digest_hash"]),
                            int(receipt["sample_count"]),
                        )

                    if idx == 2 or idx == 5:
                        pipeline.close()
                        pipeline = CalenderPipeline(db_path)
                        restored = {
                            item["roll_key"]: item for item in pipeline.get_roll_receipts()
                        }
                        mismatches = []
                        for key_str, (strength, digest_hash, count) in partial.items():
                            got = restored.get(key_str)
                            if got is None:
                                mismatches.append(f"{key_str}:missing")
                                continue
                            if (
                                abs(float(got["strength_n_mm"]) - strength) > 1e-12
                                or str(got["digest_hash"]) != digest_hash
                                or int(got["sample_count"]) != count
                            ):
                                mismatches.append(key_str)
                        restart_restore_ok = not mismatches
                        restart_detail = (
                            f"restored {len(restored)} rolls after restart#{idx // 3 + 1}"
                            if restart_restore_ok
                            else f"mismatch={mismatches}"
                        )

                        if idx == 2:
                            # Replay the first committed shard after the restart:
                            # must be a no-op and carry the full strength receipt.
                            first = events[0]
                            dup = pipeline.submit_batch(
                                str(first["submission_key"]),
                                first["rows"],  # type: ignore[arg-type]
                                shard_id=str(first["shard_id"]),
                                cutoff_ts_ms=ROLL_SCENARIO_NOW_MS,
                                now_ts_ms=ROLL_SCENARIO_NOW_MS,
                                max_reading_age_ms=ROLL_SCENARIO_MAX_AGE_MS,
                            )
                            duplicate_ok = dup["status"] == "duplicate_noop"
                            first_roll = str(first["roll_key"])
                            dup_receipt = next(
                                (r for r in dup["roll_receipts"] if r["roll_key"] == first_roll),
                                None,
                            )
                            prior = partial.get(first_roll)
                            duplicate_strength_ok = (
                                dup_receipt is not None
                                and prior is not None
                                and abs(float(dup_receipt["strength_n_mm"]) - prior[0]) < 1e-12
                                and str(dup_receipt["digest_hash"]) == prior[1]
                            )
            finally:
                pipeline.close()

            final_receipts: dict[str, dict[str, object]] = {}
            # Reopen once more purely to read final durable roll state.
            reader = CalenderPipeline(db_path)
            try:
                final_receipts = {item["roll_key"]: item for item in reader.get_roll_receipts()}
                ledger = reader.get_ledger_state()
            finally:
                reader.close()

            # ---- Compare sharded/restarted assembly against whole-roll reference ----
            roll_rows: list[dict[str, object]] = []
            parity_ok = True
            isolation_ok = True
            rejection_ok = True
            for roll in rolls:
                ref = ref_receipts[roll.key_str]
                got = final_receipts.get(roll.key_str)
                row_match = False
                iso_match = True
                if got is None:
                    parity_ok = False
                    row = {
                        "roll_key": roll.key_str, "tag": roll.tag, "match": False,
                        "reference_strength_n_mm": ref["strength_n_mm"],
                        "sharded_strength_n_mm": None,
                    }
                else:
                    strength_eq = abs(
                        float(got["strength_n_mm"]) - float(ref["strength_n_mm"])
                    ) < 1e-9
                    hash_eq = str(got["digest_hash"]) == str(ref["digest_hash"])
                    count_eq = int(got["sample_count"]) == int(ref["sample_count"]) == len(roll.readings)
                    rej_eq = dict(got["rejection_counts"]) == dict(ref["rejection_counts"])
                    row_match = strength_eq and hash_eq and count_eq and rej_eq
                    parity_ok = parity_ok and row_match
                    if roll.tag == "B" and iso_b_receipt is not None:
                        iso_match = (
                            abs(
                                float(got["strength_n_mm"])
                                - float(iso_b_receipt["strength_n_mm"])
                            ) < 1e-9
                            and str(got["digest_hash"]) == str(iso_b_receipt["digest_hash"])
                        )
                        isolation_ok = isolation_ok and iso_match
                    rejection_ok = rejection_ok and rej_eq
                    row = {
                        "roll_key": roll.key_str,
                        "tag": roll.tag,
                        "roller_line": roll.roller_line,
                        "belt_lot": roll.belt_lot,
                        "match": row_match,
                        "reference_strength_n_mm": float(ref["strength_n_mm"]),
                        "sharded_strength_n_mm": float(got["strength_n_mm"]),
                        "isolated_line_strength_n_mm": (
                            None
                            if iso_b_receipt is None or roll.tag != "B"
                            else float(iso_b_receipt["strength_n_mm"])
                        ),
                        "reference_digest_hash": str(ref["digest_hash"]),
                        "sharded_digest_hash": str(got["digest_hash"]),
                        "sample_count": int(got["sample_count"]),
                        "reference_sample_count": int(ref["sample_count"]),
                        "shard_count": int(got["shard_count"]),
                        "rejection_counts": dict(got["rejection_counts"]),
                        "reference_rejection_counts": dict(ref["rejection_counts"]),
                    }
                roll_rows.append(row)

            total_valid = sum(len(roll.readings) for roll in rolls)
            ledger_count_ok = int(ledger["active_sample_count"]) == total_valid
            audit_count_ok = int(ledger["audit_count"]) == len(events)
            recent = list(ledger["recent_submissions"])
            audit_sum_ok = (
                len(recent) == len(events)
                and sum(int(row["sample_count"]) for row in recent) == total_valid
                and all(
                    int(row["sample_count"]) == audit_sample_by_key.get(str(row["submission_key"]), -1)
                    for row in recent
                )
            )
            accounting_ok = ledger_count_ok and audit_count_ok and audit_sum_ok

            empty_total = sum(
                int(row.get("rejection_counts", {}).get("empty_slot", 0)) for row in roll_rows
            )
            expired_total = sum(
                int(row.get("rejection_counts", {}).get("expired_reading", 0)) for row in roll_rows
            )
            masks_ok = (
                mask_totals.get("empty_slot", 0) == len(rolls)
                and mask_totals.get("expired_reading", 0) == len(rolls)
                and empty_total == len(rolls)
                and expired_total == len(rolls)
            )

            # High-Mooney line must be clearly separated from the normal lines.
            hm_row = next(row for row in roll_rows if row["tag"] == "HM")
            a_row = next(row for row in roll_rows if row["tag"] == "A")
            contrast_ok = (
                hm_row.get("sharded_strength_n_mm") is not None
                and a_row.get("sharded_strength_n_mm") is not None
                and abs(
                    float(a_row["sharded_strength_n_mm"])
                    - float(hm_row["sharded_strength_n_mm"])
                ) > 1.0
            )

            # ---- Multi-line coalescing trade-off on a virtual clock ----
            coalesce_events = (
                CoalesceEvent("CAL-LINE-01|CR-ROLL-A", 0, item_count=10),
                CoalesceEvent("CAL-LINE-02|CR-ROLL-B", 40, item_count=10),
                CoalesceEvent("CAL-LINE-03|CR-ROLL-HM", 120, item_count=8),
            )
            outcomes = simulate_coalescing_strategies(coalesce_events, budget)
            indep = outcomes["independent"]
            barrier = outcomes["barrier"]
            bounded = outcomes["bounded"]
            coalesce_ok = (
                indep.first_line_wait_ms == 0.0
                and barrier.first_line_wait_ms == 120.0
                and bounded.first_line_wait_ms == budget.max_wait_ms
                and bounded.max_wait_ms <= budget.max_wait_ms + 1e-9
                and barrier.max_wait_ms > bounded.max_wait_ms
            )
            coalescing_payload = {
                "events": [
                    {"roll_key": e.roll_key, "now_ms": e.now_ms, "item_count": e.item_count}
                    for e in coalesce_events
                ],
                "strategies": {name: outcome.to_dict() for name, outcome in outcomes.items()},
                "tradeoff": (
                    "independent flushes the first line immediately; barrier blocks it until the "
                    "slow high-Mooney line arrives at t=120ms; bounded releases it at the "
                    f"{budget.max_wait_ms:g}ms deadline, preserving fast-line latency while still "
                    "allowing sibling coalescing within budget."
                ),
            }

            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            peak_kib = peak_bytes / 1024.0
            memory_ok = peak_kib < budget.max_peak_memory_kib
            time_ok = elapsed_ms < budget.max_elapsed_ms
            budget_ok = memory_ok and time_ok

            add_check(
                "shard_recovery_matches_whole_roll",
                parity_ok,
                "strength+digest+count+rejections identical across whole/sharded/restart/shuffled",
            )
            add_check("restart_state_restored", restart_restore_ok, restart_detail)
            add_check(
                "duplicate_replay_after_restart_is_noop_with_receipt",
                duplicate_ok and duplicate_strength_ok,
                f"noop={duplicate_ok} strength_basis={duplicate_strength_ok}",
            )
            add_check(
                "empty_slots_and_expired_readings_rejected",
                masks_ok,
                f"mask_totals={dict(sorted(mask_totals.items()))} empty={empty_total} expired={expired_total}",
            )
            add_check(
                "mixed_batch_neighbor_line_isolation",
                isolation_ok and contrast_ok,
                f"LINE-02 sharded==isolated={isolation_ok}; HM contrast={contrast_ok}",
            )
            add_check(
                "audit_accounts_exclude_rejected",
                accounting_ok,
                f"active_count={ledger.get('active_sample_count')}/{total_valid} "
                f"audit_count={ledger.get('audit_count')}/{len(events)}",
            )
            add_check(
                "multi_line_coalescing_time_tradeoff",
                coalesce_ok,
                f"waits independent={indep.first_line_wait_ms:g} "
                f"barrier={barrier.first_line_wait_ms:g} bounded={bounded.first_line_wait_ms:g}ms",
            )
            add_check(
                "roll_replay_within_time_and_memory_budget",
                budget_ok,
                f"elapsed={elapsed_ms:.1f}ms<{budget.max_elapsed_ms:g} "
                f"peak={peak_kib:.1f}KiB<{budget.max_peak_memory_kib:g}",
            )
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        report_budget = {
            "max_wait_ms": budget.max_wait_ms,
            "max_buffered_items": budget.max_buffered_items,
            "max_peak_memory_kib": budget.max_peak_memory_kib,
            "max_elapsed_ms": budget.max_elapsed_ms,
        }
        return RollShardReplayReport(
            all_passed=all(check.passed for check in checks),
            checks=tuple(checks),
            rolls=tuple(roll_rows),
            coalescing=coalescing_payload,
            elapsed_ms=elapsed_ms,
            peak_memory_kib=peak_kib,
            budget=report_budget,
        )

    def run_benchmark(self, items: int = 400, batches: int = 20, seed: int = 42) -> BenchmarkReport:
        """Benchmark streaming micro-batch throughput, P95 latency, and peak memory."""
        if items < 1 or batches < 1:
            raise ValueError("items and batches must be >= 1")
        per_batch = max(1, items // batches)
        norm, reducer = PeelForceNormService(1), ToothShardReduceService(1)
        grad = ElastomerGradStepService(config=self._grad_cfg, recipe_version=1)
        drift = DelamDriftFenceService(config=self._drift_cfg, recipe_version=1)

        latencies_ms, processed = [], 0
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t_start = time.perf_counter()
        for b_idx in range(batches):
            count = items - processed if b_idx == batches - 1 else min(per_batch, items - processed)
            if count <= 0:
                break
            batch = generate_calender_dataset(count, seed=seed + b_idx, base_ts_ms=1_700_000_000_000 + b_idx * 100_000)
            t0 = time.perf_counter()
            sliced = self._slicer.ingest_batch(batch).accepted
            dig = reducer.reduce_slices(norm.transform_slices(sliced, snapshot=norm.fit_slices(sliced)), f"bench-{b_idx:04d}")
            reducer.register_shard(dig)
            grad.accumulate_digest(dig)
            grad.commit_step()
            drift.evaluate_digest(dig)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            processed += count

        total_ms = max((time.perf_counter() - t_start) * 1000.0, 1e-6)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        ordered = sorted(latencies_ms)
        p95_idx = min(len(ordered) - 1, max(0, int(0.95 * (len(ordered) - 1))))
        return BenchmarkReport(
            processed, len(latencies_ms), round(total_ms, 3),
            round(processed / (total_ms / 1000.0), 2), round(ordered[p95_idx], 3),
            round(peak_bytes / 1024.0, 2), reducer.active_digest.content_hash(),
        )
