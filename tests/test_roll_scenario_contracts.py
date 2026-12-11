"""Task-contract tests: roll shard recovery, line isolation, slot/expiry rejection,
restart-safe receipts, and the bounded multi-line coalescing trade-off.

These tests exercise the same calendering submit entry point documented in
README.md (Python pipeline, HTTP router dispatch, and CLI), plus the new
``roll_assembly`` primitives.
"""

from __future__ import annotations

import io
import json
import os
import random
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout

from neoprene_belt_reduce.calender_roll_slice import (
    CalenderReading,
    CalenderRollSliceService,
    SliceFilterPolicy,
)
from neoprene_belt_reduce.cli import main as cli_main
from neoprene_belt_reduce.http_api import CalenderHttpRouter
from neoprene_belt_reduce.pipeline import CalenderPipeline
from neoprene_belt_reduce.roll_assembly import (
    CoalesceBudget,
    CoalesceEvent,
    CoalescingGate,
    RollAssemblyService,
    RollKey,
    simulate_coalescing_strategies,
)
from neoprene_belt_reduce.calender_replay_kit import CalenderReplayKitService

NOW_MS = 1_700_000_010_000
BASE_TS = 1_700_000_000_000
TTL_MS = 60_000


def sample(
    seq: int = 1,
    line: str = "CAL-LINE-01",
    lot: str = "CR-ROLL-A",
    peel: float = 18.6,
    mooney: float = 48.0,
    ts: int | None = None,
    weight: float = 1.0,
    roller: str = "TOP-NIP-A",
    **extra: object,
) -> CalenderReading:
    return CalenderReading(
        roller_line=line,
        belt_lot=lot,
        gauge_seq=seq,
        roller_id=roller,
        sample_ts_ms=BASE_TS + seq * 250 if ts is None else ts,
        cord_tension_n=240.0 + 0.1 * seq,
        compound_mooney=mooney,
        nip_gap_mm=1.45,
        roll_temp_c=78.0,
        peel_force_n_mm=peel,
        roller_weight=weight,
        **extra,  # type: ignore[arg-type]
    )


def dict_row(line: str, lot: str, seq: int, peel: float = 18.6, mooney: float = 48.0, **kw: object) -> dict[str, object]:
    row: dict[str, object] = {
        "roller_line": line,
        "belt_lot": lot,
        "gauge_seq": seq,
        "roller_id": "TOP-NIP-A",
        "sample_ts_ms": BASE_TS + seq * 250,
        "cord_tension_n": 240.0,
        "compound_mooney": mooney,
        "nip_gap_mm": 1.45,
        "roll_temp_c": 78.0,
        "peel_force_n_mm": peel,
        "roller_weight": 1.0,
    }
    row.update(kw)
    return row


class TestEmptySlotAndExpiryGate(unittest.TestCase):
    def setUp(self) -> None:
        self.slicer = CalenderRollSliceService()

    def test_explicit_empty_slot_marker_is_rejected_not_fatal(self) -> None:
        rows = [
            sample(seq=1),
            {
                "roller_line": "CAL-LINE-01",
                "belt_lot": "CR-ROLL-A",
                "gauge_seq": 9001,
                "roller_id": "EMPTY-SLOT",
                "sample_ts_ms": BASE_TS + 1000,
                "is_empty_slot": True,
            },
        ]
        parsed = self.slicer.parse_readings(rows)
        result = self.slicer.ingest_batch(parsed, SliceFilterPolicy())
        self.assertEqual(len(result.accepted), 1)
        self.assertEqual(result.mask_counts.get("empty_slot"), 1)
        self.assertEqual(result.rejected[0].reason, "empty_slot")
        self.assertEqual(result.rejected[0].canonical_key, ("CAL-LINE-01", "CR-ROLL-A", 9001))

    def test_row_without_measurements_is_treated_as_empty_slot(self) -> None:
        rows = [
            dict_row("CAL-LINE-01", "CR-ROLL-A", 1),
            {
                "roller_line": "CAL-LINE-01",
                "belt_lot": "CR-ROLL-A",
                "gauge_seq": 9002,
                "roller_id": "EMPTY-SLOT",
                "sample_ts_ms": BASE_TS,
                "cord_tension_n": None,
                "compound_mooney": None,
                "nip_gap_mm": None,
                "roll_temp_c": None,
                "peel_force_n_mm": None,
            },
        ]
        result = self.slicer.ingest_batch(self.slicer.parse_readings(rows), SliceFilterPolicy())
        self.assertEqual(len(result.accepted), 1)
        self.assertEqual(result.mask_counts.get("empty_slot"), 1)

    def test_ttl_boundary_is_inclusive_and_older_readings_expire(self) -> None:
        policy = SliceFilterPolicy(now_ms=10_000, max_reading_age_ms=5_000)
        fresh = sample(seq=1, ts=5_000)   # age exactly 5000 -> still valid
        stale = sample(seq=2, ts=4_999)   # age 5001 -> expired
        result = self.slicer.ingest_batch([fresh, stale], policy)
        self.assertEqual([s.gauge_seq for s in result.accepted], [1])
        self.assertEqual(result.mask_counts.get("expired_reading"), 1)

    def test_per_reading_expires_at_deadline(self) -> None:
        valid = sample(seq=1, ts=1_000, expires_at_ms=10_000)  # now == deadline
        expired = sample(seq=2, ts=1_000, expires_at_ms=9_999)
        result = self.slicer.ingest_batch(
            [valid, expired], SliceFilterPolicy(now_ms=10_000)
        )
        self.assertEqual([s.gauge_seq for s in result.accepted], [1])
        self.assertEqual(result.mask_counts.get("expired_reading"), 1)

    def test_age_window_field_aliases(self) -> None:
        rows = [sample(seq=1, ts=1_000), sample(seq=2, ts=1)]
        for policy in (
            SliceFilterPolicy(now_ms=1_000, max_age_ms=500),
            SliceFilterPolicy(now_ms=1_000, ttl_ms=500),
        ):
            result = self.slicer.ingest_batch(rows, policy)
            self.assertEqual([s.gauge_seq for s in result.accepted], [1])
            self.assertEqual(result.mask_counts.get("expired_reading"), 1)


class TestRollAssemblyExactParity(unittest.TestCase):
    def setUp(self) -> None:
        self.slicer = CalenderRollSliceService()
        self.policy = SliceFilterPolicy(
            cutoff_ts_ms=NOW_MS, now_ms=NOW_MS, max_reading_age_ms=TTL_MS
        )

    def _batch(self, rows: list[CalenderReading]):
        return self.slicer.ingest_batch(rows, policy=self.policy)

    def test_shuffled_shards_match_whole_roll_strength_and_hash(self) -> None:
        rows = [sample(seq=i, peel=18.0 + 0.1 * i) for i in range(1, 11)]
        whole_batch = self._batch(rows)
        assembly = RollAssemblyService(recipe_version=1)
        whole = assembly.apply_slice_batch(
            whole_batch, submission_key="whole", shard_id="whole", payload_digest="d-whole"
        )
        self.assertEqual(len(whole), 1)
        ref = whole[0]

        pieces = [rows[0:3], rows[3:7], rows[7:10]]
        shard_assembly = RollAssemblyService(recipe_version=1)
        order = [2, 0, 1]  # deliberately out of order
        for idx in order:
            batch = self._batch(pieces[idx])
            shard_assembly.apply_slice_batch(
                batch,
                submission_key=f"k-{idx}",
                shard_id=f"piece-{idx}",
                payload_digest=f"d-{idx}",
            )
        got = shard_assembly.receipt_for(RollKey("CAL-LINE-01", "CR-ROLL-A"))
        assert got is not None
        self.assertEqual(got.sample_count, 10)
        self.assertEqual(got.strength_n_mm, ref.strength_n_mm)
        self.assertEqual(got.digest_hash, ref.digest_hash)
        self.assertEqual(got.shard_count, 3)
        # Exact integer basis reconciles with the reported strength.
        self.assertGreater(got.weight_sum_fp, 0)
        self.assertAlmostEqual(
            got.peel_weighted_fp / got.weight_sum_fp,
            got.strength_n_mm,
            places=6,
        )

    def test_same_shard_replay_is_upserted_not_double_counted(self) -> None:
        rows = [sample(seq=i, peel=18.5) for i in range(1, 5)]
        assembly = RollAssemblyService()
        batch = self._batch(rows)
        kwargs = dict(submission_key="k", shard_id="shard", payload_digest="d")
        first = assembly.apply_slice_batch(batch, **kwargs)
        second = assembly.apply_slice_batch(batch, **kwargs)
        self.assertEqual(first[0].sample_count, 4)
        self.assertEqual(second[0].sample_count, 4)
        self.assertEqual(second[0].shard_count, 1)
        self.assertEqual(first[0].digest_hash, second[0].digest_hash)

    def test_mixed_high_mooney_batch_does_not_move_neighbor_line(self) -> None:
        normal_b = [sample(seq=i, line="CAL-LINE-02", lot="CR-ROLL-B", peel=18.1) for i in range(1, 7)]
        high_mooney = [
            sample(seq=i, line="CAL-LINE-03", lot="CR-HM", peel=13.9, mooney=85.0)
            for i in range(1, 6)
        ]
        mixed = self._batch(normal_b + high_mooney)
        assembly = RollAssemblyService()
        receipts = assembly.apply_slice_batch(
            mixed, submission_key="mix", shard_id="mix-1", payload_digest="d"
        )
        self.assertEqual({r.roll_key for r in receipts}, {"CAL-LINE-02|CR-ROLL-B", "CAL-LINE-03|CR-HM"})

        isolated = RollAssemblyService()
        iso_b = isolated.apply_slice_batch(
            self._batch(normal_b), submission_key="iso", shard_id="iso-b", payload_digest="d2"
        )[0]
        mixed_b = assembly.receipt_for(RollKey("CAL-LINE-02", "CR-ROLL-B"))
        assert mixed_b is not None
        self.assertEqual(mixed_b.strength_n_mm, iso_b.strength_n_mm)
        self.assertEqual(mixed_b.digest_hash, iso_b.digest_hash)
        mixed_hm = assembly.receipt_for(RollKey("CAL-LINE-03", "CR-HM"))
        assert mixed_hm is not None
        self.assertGreater(abs(mixed_hm.strength_n_mm - mixed_b.strength_n_mm), 3.0)

    def test_state_export_restore_round_trip(self) -> None:
        rows = [sample(seq=i) for i in range(1, 6)]
        assembly = RollAssemblyService()
        assembly.apply_slice_batch(
            self._batch(rows[:3]), submission_key="k1", shard_id="s1", payload_digest="d1"
        )
        assembly.apply_slice_batch(
            self._batch(rows[3:]), submission_key="k2", shard_id="s2", payload_digest="d2"
        )
        before = assembly.receipt_for(RollKey("CAL-LINE-01", "CR-ROLL-A"))
        assert before is not None
        restored = RollAssemblyService()
        restored.restore_state(assembly.export_state())
        after = restored.receipt_for(RollKey("CAL-LINE-01", "CR-ROLL-A"))
        assert after is not None
        self.assertEqual(after.to_dict(), before.to_dict())

    def test_retract_submission_shard_recomputes_roll(self) -> None:
        rows = [sample(seq=i, peel=18.0 + i) for i in range(1, 7)]
        assembly = RollAssemblyService()
        assembly.apply_slice_batch(
            self._batch(rows[:3]), submission_key="k1", shard_id="keep", payload_digest="d1"
        )
        assembly.apply_slice_batch(
            self._batch(rows[3:]), submission_key="k2", shard_id="late", payload_digest="d2"
        )
        affected = assembly.retract_submission_shard("late")
        self.assertEqual(len(affected), 1)
        remaining = assembly.receipt_for(RollKey("CAL-LINE-01", "CR-ROLL-A"))
        reference = RollAssemblyService()
        reference.apply_slice_batch(
            self._batch(rows[:3]), submission_key="k1", shard_id="keep", payload_digest="d1"
        )
        ref = reference.receipt_for(RollKey("CAL-LINE-01", "CR-ROLL-A"))
        assert remaining is not None and ref is not None
        self.assertEqual(remaining.digest_hash, ref.digest_hash)
        self.assertEqual(remaining.sample_count, 3)


class TestCoalescingGateTradeoff(unittest.TestCase):
    def setUp(self) -> None:
        self.events = (
            CoalesceEvent("CAL-LINE-01|CR-A", 0, 10),
            CoalesceEvent("CAL-LINE-02|CR-B", 40, 10),
            CoalesceEvent("CAL-LINE-03|CR-HM", 120, 8),
        )
        self.budget = CoalesceBudget(max_wait_ms=50.0)

    def test_strategy_timelines_match_time_tradeoff(self) -> None:
        outcomes = simulate_coalescing_strategies(self.events, self.budget)
        independent = outcomes["independent"]
        barrier = outcomes["barrier"]
        bounded = outcomes["bounded"]
        self.assertEqual([r.wait_ms for r in independent.releases], [0.0, 0.0, 0.0])
        self.assertEqual(independent.first_line_wait_ms, 0.0)
        # Fast first line is blocked until the slow third line arrives.
        self.assertEqual(barrier.first_line_wait_ms, 120.0)
        self.assertEqual(max(r.wait_ms for r in barrier.releases), 120.0)
        # Bounded gate releases the first line at its 50ms deadline.
        self.assertEqual(bounded.first_line_wait_ms, 50.0)
        self.assertLessEqual(bounded.max_wait_ms, 50.0 + 1e-9)
        self.assertLess(bounded.max_wait_ms, barrier.max_wait_ms)
        reasons = {r.roll_key: r.reason for r in bounded.releases}
        self.assertIn("bounded_wait_deadline_flush", reasons.values())

    def test_barrier_holds_until_expected_set_complete(self) -> None:
        gate = CoalescingGate("barrier", expected_rolls={"L1|R1", "L2|R2"})
        self.assertIsNone(gate.arrive("L1|R1", 0))
        self.assertEqual(gate.held_keys(), ("L1|R1",))
        released = gate.arrive("L2|R2", 30)
        assert released is not None
        self.assertEqual(released.reason, "barrier_all_lines_arrived")
        self.assertEqual({d.roll_key for d in gate.releases}, {"L1|R1", "L2|R2"})

    def test_bounded_deadline_pump_and_memory_pressure(self) -> None:
        cohort = {"L1|R1", "L2|R2"}
        gate = CoalescingGate(
            "bounded", CoalesceBudget(max_wait_ms=10.0, max_buffered_items=5),
            expected_rolls=cohort,
        )
        gate.arrive("L1|R1", 0, item_count=3)
        self.assertEqual(gate.held_keys(), ("L1|R1",))
        self.assertEqual(gate.pump(9), ())
        decisions = gate.pump(10)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0].reason, "bounded_wait_deadline_flush")

        pressure = CoalescingGate(
            "bounded",
            CoalesceBudget(max_wait_ms=1000.0, max_buffered_items=5),
            expected_rolls={"L1|R1", "L2|R2", "L3|R3"},
        )
        pressure.arrive("L1|R1", 0, item_count=3)
        decision = pressure.arrive("L2|R2", 1, item_count=4)
        # 7 buffered items > budget while a sibling line is still missing ->
        # budget pressure forces an early flush instead of waiting.
        assert decision is not None
        self.assertEqual(decision.reason, "memory_budget_pressure_flush")
        self.assertEqual(pressure.budget_pressure_flushes, 1)

    def test_invalid_strategy_and_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CoalescingGate("never-wait")
        with self.assertRaises(ValueError):
            CoalesceBudget(max_wait_ms=-1).validate()


class TestPipelineRestartAndReceipts(unittest.TestCase):
    def _roll_rows(self) -> dict[str, list[CalenderReading]]:
        rng = random.Random(2611)
        rolls: dict[str, list[CalenderReading]] = {}
        specs = [
            ("CAL-LINE-01", "CR-ROLL-A", 10, 18.6),
            ("CAL-LINE-02", "CR-ROLL-B", 10, 18.1),
            ("CAL-LINE-03", "CR-ROLL-HM", 8, 13.9),
        ]
        for line, lot, count, base_peel in specs:
            rolls[f"{line}|{lot}"] = [
                sample(
                    seq=i + 1, line=line, lot=lot,
                    peel=round(base_peel + rng.uniform(-0.15, 0.15), 4),
                    mooney=85.0 if "HM" in lot else 48.0 + rng.uniform(-1, 1),
                    weight=round(rng.uniform(0.9, 1.3), 4),
                )
                for i in range(count)
            ]
        return rolls

    def test_file_db_restart_shuffled_shards_match_whole_roll(self) -> None:
        rolls = self._roll_rows()
        with tempfile.TemporaryDirectory(prefix="roll-test-") as tmp:
            db_path = os.path.join(tmp, "ledger.db")

            ref = CalenderPipeline(":memory:")
            ref_receipts: dict[str, dict] = {}
            try:
                for key, rows in rolls.items():
                    line, lot = key.split("|", 1)
                    res = ref.submit_batch(
                        f"whole-{key}", rows, shard_id=f"whole-{key}",
                        cutoff_ts_ms=NOW_MS, now_ts_ms=NOW_MS, max_reading_age_ms=TTL_MS,
                    )
                    self.assertEqual(len(res["roll_receipts"]), 1)
                    ref_receipts[key] = res["roll_receipts"][0]
            finally:
                ref.close()

            # Build three pieces per roll with stable keys; shuffle arrival.
            pieces: list[dict[str, object]] = []
            for key, rows in rolls.items():
                cuts = (0, len(rows) // 3, 2 * len(rows) // 3, len(rows))
                for idx in range(3):
                    part = rows[cuts[idx]:cuts[idx + 1]]
                    if not part:
                        continue
                    pieces.append(
                        {
                            "key": f"k-{key}-{idx}",
                            "shard": f"shard-{key}-{idx}",
                            "rows": part,
                            "roll": key,
                        }
                    )
            arrival = pieces[:]
            random.Random(99).shuffle(arrival)

            pipeline = CalenderPipeline(db_path)
            first = arrival[0]
            try:
                for idx, event in enumerate(arrival):
                    res = pipeline.submit_batch(
                        str(event["key"]), event["rows"],  # type: ignore[arg-type]
                        shard_id=str(event["shard"]),
                        cutoff_ts_ms=NOW_MS, now_ts_ms=NOW_MS, max_reading_age_ms=TTL_MS,
                    )
                    self.assertEqual(res["status"], "committed")
                    self.assertTrue(res["roll_receipts"])
                    if idx in (2, 5):
                        pipeline.close()
                        pipeline = CalenderPipeline(db_path)
                # Replay the very first shard against the restarted ledger.
                dup = pipeline.submit_batch(
                    str(first["key"]), first["rows"],  # type: ignore[arg-type]
                    shard_id=str(first["shard"]),
                    cutoff_ts_ms=NOW_MS, now_ts_ms=NOW_MS, max_reading_age_ms=TTL_MS,
                )
                self.assertEqual(dup["status"], "duplicate_noop")
                self.assertIsNotNone(dup.get("weighted_mean_peel"))
                self.assertTrue(dup.get("roll_receipts"))
                ledger = pipeline.get_ledger_state()
                self.assertEqual(ledger["active_sample_count"], sum(len(r) for r in rolls.values()))
                self.assertEqual(ledger["audit_count"], len(pieces))
            finally:
                pipeline.close()

            # Fresh reader proves the roll basis survived in the WAL snapshots.
            reader = CalenderPipeline(db_path)
            try:
                final = {r["roll_key"]: r for r in reader.get_roll_receipts()}
                self.assertEqual(set(final), set(rolls))
                for key, ref_receipt in ref_receipts.items():
                    got = final[key]
                    self.assertAlmostEqual(
                        float(got["strength_n_mm"]), float(ref_receipt["strength_n_mm"]), places=9
                    )
                    self.assertEqual(got["digest_hash"], ref_receipt["digest_hash"])
                    self.assertEqual(got["sample_count"], ref_receipt["sample_count"])
                    # Receipt carries strength and explicit basis/evidence.
                    self.assertIn("basis", got)
                    self.assertTrue(got["evidence"])
                    self.assertEqual(
                        got["basis"]["weight_sum_fp"], ref_receipt["basis"]["weight_sum_fp"]
                    )
            finally:
                reader.close()

    def test_submit_rejects_empty_and_expired_through_dict_entry(self) -> None:
        pipeline = CalenderPipeline(":memory:")
        router = CalenderHttpRouter(pipeline=pipeline)
        try:
            body = {
                "submission_key": "dict-gate-1",
                "cutoff_ts_ms": NOW_MS,
                "now_ts_ms": NOW_MS,
                "max_reading_age_ms": TTL_MS,
                "readings": [
                    dict_row("CAL-LINE-01", "CR-ROLL-A", 1, 18.6),
                    dict_row("CAL-LINE-01", "CR-ROLL-A", 2, 18.8),
                    dict_row("CAL-LINE-03", "CR-HM", 1, 13.9, mooney=85.0),
                    {
                        "roller_line": "CAL-LINE-01", "belt_lot": "CR-ROLL-A",
                        "gauge_seq": 9100, "roller_id": "EMPTY",
                        "sample_ts_ms": NOW_MS - 1000, "is_empty_slot": True,
                    },
                    dict_row(
                        "CAL-LINE-02", "CR-ROLL-B", 1, 18.2,
                        sample_ts_ms=NOW_MS - 120_000,
                    ),
                ],
            }
            status, res = router.dispatch(
                "POST", "/api/v1/calender/submit", json.dumps(body).encode("utf-8")
            )
            self.assertEqual(status, 200, msg=res)
            self.assertEqual(res["accepted_count"], 3)
            self.assertEqual(res["rejected_count"], 2)
            self.assertEqual(res["mask_counts"].get("empty_slot"), 1)
            self.assertEqual(res["mask_counts"].get("expired_reading"), 1)
            keys = {r["roll_key"] for r in res["roll_receipts"]}
            self.assertEqual(keys, {"CAL-LINE-01|CR-ROLL-A", "CAL-LINE-03|CR-HM"})
            # The expired LINE-02 sample never formed a roll or entered accounts.
            self.assertNotIn("CAL-LINE-02|CR-ROLL-B", res["roll_strengths"])

            st, rolls = router.dispatch(
                "GET", "/api/v1/calender/rolls?roller_line=CAL-LINE-01", b""
            )
            self.assertEqual(st, 200)
            self.assertEqual(rolls["roll_count"], 1)
            self.assertEqual(rolls["rolls"][0]["belt_lot"], "CR-ROLL-A")
        finally:
            pipeline.close()

    def test_request_alias_kwargs_and_receipt_strength_key(self) -> None:
        pipeline = CalenderPipeline(":memory:")
        try:
            rows = [
                dict_row("CAL-LINE-01", "CR-ALIAS", 1, 18.0, sample_ts_ms=1000),
                dict_row("CAL-LINE-01", "CR-ALIAS", 2, 18.2, sample_ts_ms=1000),
                dict_row("CAL-LINE-01", "CR-ALIAS", 3, 18.4, sample_ts_ms=1),
            ]
            res = pipeline.submit_batch(
                "alias-k", rows, now_ms=1_000, max_age_ms=500,
            )
            self.assertEqual(res["accepted_count"], 2)
            self.assertEqual(res["mask_counts"].get("expired_reading"), 1)
            receipt = res["roll_receipts"][0]
            self.assertEqual(receipt["strength"], receipt["strength_n_mm"])
            self.assertEqual(res["roll_peel_strengths"], res["roll_strengths"])
            self.assertAlmostEqual(receipt["strength"], 18.1, places=6)
        finally:
            pipeline.close()

    def test_roll_replay_endpoint_and_cli_pass(self) -> None:
        kit = CalenderReplayKitService()
        report = kit.run_roll_shard_replay(seed=42)
        self.assertTrue(report.all_passed, msg=[c.detail for c in report.checks if not c.passed])
        self.assertLess(report.peak_memory_kib, 64_000.0)
        self.assertGreater(len(report.checks), 5)

        pipeline = CalenderPipeline(":memory:")
        router = CalenderHttpRouter(pipeline=pipeline, replay_kit=kit)
        try:
            st, body = router.dispatch(
                "POST",
                "/api/v1/calender/replay",
                json.dumps({"mode": "roll", "seed": 42}).encode("utf-8"),
            )
            self.assertEqual(st, 200)
            self.assertTrue(body["all_passed"])
        finally:
            pipeline.close()

        for argv in (["roll-replay", "--seed", "42"], ["shard-replay", "--seed", "1"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["all_passed"])
            self.assertIn("coalescing", payload)


if __name__ == "__main__":
    unittest.main()
