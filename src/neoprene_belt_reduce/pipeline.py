"""End-to-end orchestration pipeline propagating version state and rollbacks."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Mapping, Sequence

from neoprene_belt_reduce.belt_snapshot_db import (
    BeltSnapshotDbService,
    ConcurrencyConflictError,
)
from neoprene_belt_reduce.calender_roll_slice import (
    CalenderReading,
    CalenderRollSliceService,
    CanonicalSlice,
    SliceFilterPolicy,
    canonical_slice_from_dict,
    canonical_slice_to_dict,
)
from neoprene_belt_reduce.delam_drift_fence import (
    DelamDriftFenceService,
    DriftFenceConfig,
    DriftSnapshot,
)
from neoprene_belt_reduce.elastomer_grad_step import (
    ElastomerGradStepService,
    GradStepConfig,
    OptimizerSnapshot,
)
from neoprene_belt_reduce.peel_force_norm import NormSnapshot, PeelForceNormService
from neoprene_belt_reduce.roll_assembly import RollAssemblyService, RollKey
from neoprene_belt_reduce.tooth_shard_reduce import ToothShardReduceService

DEFAULT_CONFIG: dict[str, object] = {
    "min_channel_std": 1e-9,
    "learning_rate": 0.05,
    "l2_penalty": 0.001,
    "diag_beta": 0.9,
    "diag_eps": 1e-8,
    "grad_clip_abs": 2.5,
    "quarantine_z_limit": 3.5,
    "drift_alert_threshold": 0.65,
    "default_recipe_tag": "CR-TOOTH-STD-V1",
    "roll_peak_memory_kib": 64_000.0,
    "roll_coalesce_max_wait_ms": 50.0,
}


def load_pipeline_config(config_path: str | Path | None = None) -> dict[str, object]:
    """Load default JSON configuration with safe built-in fallbacks."""
    merged = dict(DEFAULT_CONFIG)
    target = Path(config_path) if config_path is not None else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if target.is_file():
        loaded = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            merged.update(loaded)
    return merged


def _readings_payload_digest(readings: Sequence[CalenderReading], cutoff_ts_ms: int | None) -> str:
    rows = [
        [
            r.roller_line, r.belt_lot, r.gauge_seq, r.roller_id, r.sample_ts_ms,
            r.cord_tension_n, r.compound_mooney, r.nip_gap_mm, r.roll_temp_c,
            r.peel_force_n_mm, r.roller_weight, r.is_splice, r.is_padding, r.recipe_version,
            r.is_empty_slot, r.expires_at_ms,
        ]
        for r in readings
    ]
    raw = json.dumps({"cutoff_ts_ms": cutoff_ts_ms, "readings": rows}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _coerce_empty_slot_markers(
    empty_slots: Sequence[Mapping[str, object] | tuple[object, ...]] | None,
) -> tuple[CalenderReading, ...]:
    """Convert optional top-level empty-slot descriptors into marker readings."""
    markers: list[CalenderReading] = []
    for idx, slot in enumerate(empty_slots or ()):
        if isinstance(slot, CalenderReading):
            markers.append(slot)
            continue
        if isinstance(slot, tuple):
            line, lot, seq = slot[0], slot[1], slot[2]
            roller_id = str(slot[3]) if len(slot) > 3 else "EMPTY-SLOT"
            ts = int(slot[4]) if len(slot) > 4 else 0
        elif isinstance(slot, Mapping):
            line = slot.get("roller_line", "")
            lot = slot.get("belt_lot", "")
            seq = slot.get("gauge_seq", idx)
            roller_id = str(slot.get("roller_id", "EMPTY-SLOT"))
            raw_ts = slot.get("sample_ts_ms", 0)
            ts = int(raw_ts) if raw_ts is not None else 0
        else:
            raise ValueError(f"Unsupported empty_slots entry at index {idx}: {slot!r}")
        markers.append(
            CalenderReading(
                roller_line=str(line), belt_lot=str(lot), gauge_seq=int(seq),
                roller_id=roller_id, sample_ts_ms=ts,
                cord_tension_n=0.0, compound_mooney=0.0, nip_gap_mm=0.0,
                roll_temp_c=0.0, peel_force_n_mm=0.0,
                is_empty_slot=True,
            )
        )
    return tuple(markers)


class CalenderPipeline:
    """Coordinates intake, scaling, exact reduction, gradient updates, drift, and WAL snapshots."""

    def __init__(
        self, db_path: str = ":memory:", config_path: str | Path | None = None, recipe_version: int = 1
    ) -> None:
        cfg = load_pipeline_config(config_path)
        self._lock = threading.RLock()
        self._recipe_tag = str(cfg["default_recipe_tag"])
        self._slicer = CalenderRollSliceService(default_num_shards=4)
        self._norm = PeelForceNormService(recipe_version=recipe_version, min_std=float(cfg["min_channel_std"]))
        self._reducer = ToothShardReduceService(recipe_version=recipe_version)
        self._grad = ElastomerGradStepService(
            config=GradStepConfig(
                float(cfg["learning_rate"]), float(cfg["l2_penalty"]), float(cfg["diag_beta"]),
                float(cfg["diag_eps"]), float(cfg["grad_clip_abs"]),
            ),
            recipe_version=recipe_version,
        )
        self._drift = DelamDriftFenceService(
            config=DriftFenceConfig(float(cfg["quarantine_z_limit"]), float(cfg["drift_alert_threshold"])),
            recipe_version=recipe_version,
        )
        self._db = BeltSnapshotDbService(db_path=db_path)
        self._rolls = RollAssemblyService(recipe_version=recipe_version)
        self._shard_slices: dict[str, tuple[CanonicalSlice, ...]] = {}
        genesis = self._db.ensure_genesis(self._capture_state(), recipe_tag=self._recipe_tag)
        self._restore_from_state_json(genesis.state_json)

    def _capture_state(self) -> dict[str, object]:
        return {
            "norm": self._norm.export_snapshot().to_dict(),
            "reducer": self._reducer.export_state(),
            "optimizer": self._grad.export_snapshot().to_dict(),
            "drift": self._drift.export_snapshot().to_dict(),
            "rolls": self._rolls.export_state(),
            "shard_slices": {
                shard_id: [canonical_slice_to_dict(sl) for sl in slices]
                for shard_id, slices in sorted(self._shard_slices.items())
            },
        }

    def _restore_from_state_json(self, state_json: str) -> None:
        state = json.loads(state_json)
        self._norm.restore_snapshot(NormSnapshot.from_dict(state["norm"]))
        self._reducer.restore_state(state["reducer"])
        self._grad.restore_snapshot(OptimizerSnapshot.from_dict(state["optimizer"]))
        self._drift.restore_snapshot(DriftSnapshot.from_dict(state["drift"]))
        rolls_state = state.get("rolls")
        if isinstance(rolls_state, Mapping):
            self._rolls.restore_state(rolls_state)
        else:
            self._rolls.reset(recipe_version=self._norm.recipe_version)
        raw_shard_slices = state.get("shard_slices", {})
        restored_slices: dict[str, tuple[CanonicalSlice, ...]] = {}
        if isinstance(raw_shard_slices, Mapping):
            for shard_id, rows in raw_shard_slices.items():
                if isinstance(rows, list):
                    restored_slices[str(shard_id)] = tuple(
                        canonical_slice_from_dict(row) for row in rows
                    )
        self._shard_slices = restored_slices

    def _roll_receipt_payloads(
        self, roll_keys: Sequence[RollKey] | None = None
    ) -> tuple[list[dict[str, object]], dict[str, float]]:
        """Serialize current per-roll strength receipts for the given keys."""
        if roll_keys is None:
            receipts = self._rolls.all_receipts()
        else:
            receipts = tuple(
                receipt
                for key in roll_keys
                if (receipt := self._rolls.receipt_for(key)) is not None
            )
        payloads = [receipt.to_dict() for receipt in receipts]
        strengths = {receipt.roll_key: receipt.strength_n_mm for receipt in receipts}
        return payloads, strengths

    @staticmethod
    def _rejected_entries_payload(sliced_result: object) -> list[dict[str, object]]:
        return [
            {
                "canonical_key": list(entry.canonical_key),
                "roller_id": entry.roller_id,
                "reason": entry.reason,
            }
            for entry in sliced_result.rejected  # type: ignore[attr-defined]
        ]

    def submit_batch(
        self,
        submission_key: str,
        readings: Sequence[CalenderReading] | Sequence[Mapping[str, object]],
        cutoff_ts_ms: int | None = None,
        shard_id: str | None = None,
        expected_generation: int | None = None,
        commit_optimizer: bool = True,
        recipe_tag: str | None = None,
        now_ts_ms: int | None = None,
        max_reading_age_ms: int | None = None,
        empty_slots: Sequence[Mapping[str, object] | tuple[object, ...]] | None = None,
        roll_expected_shards: Mapping[str, int] | None = None,
        now_ms: int | None = None,
        max_age_ms: int | None = None,
        ttl_ms: int | None = None,
    ) -> dict[str, object]:
        """Process a calendering submission through the single压延 entry.

        The same entry serves whole-roll submissions and interrupted/shuffled
        shard replays.  In addition to the global versioned reduction it keeps
        exact per-roll ``(roller_line, belt_lot)`` strength receipts with full
        shard evidence, so recovery and reordering cannot change a roll's
        reported peel strength or leak one line's compound batch into another.
        """
        if not readings:
            raise ValueError("readings must be non-empty")
        effective_now_ms = now_ts_ms if now_ts_ms is not None else now_ms
        if max_reading_age_ms is not None:
            effective_age_ms = max_reading_age_ms
        elif max_age_ms is not None:
            effective_age_ms = max_age_ms
        else:
            effective_age_ms = ttl_ms
        parsed: tuple[CalenderReading, ...] = (
            tuple(readings)  # type: ignore[arg-type]
            if isinstance(readings[0], CalenderReading)
            else self._slicer.parse_readings(readings)  # type: ignore[arg-type]
        )
        parsed = parsed + _coerce_empty_slot_markers(empty_slots)
        payload_digest = _readings_payload_digest(parsed, cutoff_ts_ms)
        policy = SliceFilterPolicy(
            cutoff_ts_ms=cutoff_ts_ms,
            num_shards=4,
            allowed_recipe_version=self._norm.recipe_version,
            now_ms=effective_now_ms,
            max_reading_age_ms=effective_age_ms,
        )
        with self._lock:
            dup = self._db.check_submission(submission_key, payload_digest)
            if dup is not None:
                # Idempotent replay after restart/interruption: return the full
                # current receipt (strength + basis), never a strength-less stub.
                replay_sliced = self._slicer.ingest_batch(parsed, policy=policy)
                touched_keys = sorted(
                    {RollKey(sl.roller_line, sl.belt_lot) for sl in replay_sliced.accepted},
                    key=lambda key: key.as_str(),
                )
                roll_payloads, roll_strengths = self._roll_receipt_payloads(touched_keys)
                opt = self._grad.export_snapshot()
                summary = self._reducer.summarize_digest(self._reducer.active_digest)
                return {
                    "status": dup.status, "submission_key": dup.submission_key,
                    "version_id": dup.version_id, "generation": dup.generation,
                    "shard_id": dup.shard_id, "accepted_count": dup.sample_count,
                    "rejected_count": len(replay_sliced.rejected),
                    "mask_counts": dict(replay_sliced.mask_counts),
                    "rejected_entries": self._rejected_entries_payload(replay_sliced),
                    "digest_hash": summary.content_hash,
                    "weighted_mean_peel": summary.weighted_mean_peel,
                    "weights": list(opt.weights), "bias": opt.bias,
                    "pending_samples": self._grad.pending_samples,
                    "roll_receipts": roll_payloads,
                    "rolls": roll_payloads,
                    "roll_strengths": roll_strengths,
                    "roll_peel_strengths": roll_strengths,
                }
            active_snap = self._db.get_active_snapshot()
            if expected_generation is not None and active_snap.generation != expected_generation:
                raise ConcurrencyConflictError(
                    f"Expected generation {expected_generation}, found {active_snap.generation}"
                )
            backup_json = json.dumps(self._capture_state(), sort_keys=True)
            try:
                sliced = self._slicer.ingest_batch(parsed, policy=policy)
                resolved_shard = shard_id or f"sub-{submission_key}"
                roll_receipts = self._rolls.apply_slice_batch(
                    sliced,
                    submission_key=submission_key,
                    shard_id=resolved_shard,
                    payload_digest=payload_digest,
                    received_at_ms=int(time.time() * 1000),
                    expected_shards=roll_expected_shards,
                )
                roll_payloads = [receipt.to_dict() for receipt in roll_receipts]
                roll_strengths = {receipt.roll_key: receipt.strength_n_mm for receipt in roll_receipts}
                snap = self._norm.fit_slices(sliced.accepted)
                digest = self._reducer.reduce_slices(
                    self._norm.transform_slices(sliced.accepted, snapshot=snap),
                    shard_id=resolved_shard,
                    recipe_version=self._norm.recipe_version,
                )
                self._reducer.register_shard(digest)
                self._shard_slices[resolved_shard] = sliced.accepted
                self._grad.accumulate_digest(digest)
                step_or_opt = self._grad.commit_step() if commit_optimizer else self._grad.export_snapshot()
                verdict = self._drift.evaluate_digest(self._reducer.active_digest)
                summary = self._reducer.summarize_digest(self._reducer.active_digest)
                receipt = self._db.commit_submission(
                    submission_key, payload_digest, resolved_shard, len(sliced.accepted),
                    self._capture_state(), recipe_tag=recipe_tag, expected_generation=expected_generation,
                )
            except Exception:
                self._restore_from_state_json(backup_json)
                raise
            return {
                "status": receipt.status, "submission_key": receipt.submission_key,
                "version_id": receipt.version_id, "generation": receipt.generation,
                "shard_id": receipt.shard_id, "accepted_count": len(sliced.accepted),
                "rejected_count": len(sliced.rejected), "mask_counts": dict(sliced.mask_counts),
                "rejected_entries": self._rejected_entries_payload(sliced),
                "digest_hash": summary.content_hash, "weighted_mean_peel": summary.weighted_mean_peel,
                "weights": list(step_or_opt.weights), "bias": step_or_opt.bias,
                "pending_samples": self._grad.pending_samples, "drift_score": verdict.drift_score,
                "alert_triggered": verdict.alert_triggered,
                "quarantined_rollers": list(verdict.quarantined_rollers),
                "roll_receipts": roll_payloads,
                "rolls": roll_payloads,
                "roll_strengths": roll_strengths,
                "roll_peel_strengths": roll_strengths,
            }

    def get_roll_receipt(self, roller_line: str, belt_lot: str) -> dict[str, object] | None:
        """Return the exact strength receipt for one roll, or ``None``."""
        with self._lock:
            receipt = self._rolls.receipt_for(RollKey(roller_line, belt_lot))
            return receipt.to_dict() if receipt is not None else None

    def get_roll_receipts(
        self, roller_line: str | None = None, belt_lot: str | None = None
    ) -> list[dict[str, object]]:
        """Return all assembled roll strength receipts (optionally filtered)."""
        with self._lock:
            return [
                receipt.to_dict()
                for receipt in self._rolls.all_receipts(roller_line=roller_line, belt_lot=belt_lot)
            ]

    def retract_shard(
        self, shard_id: str, reason: str = "late_roller_retraction", expected_generation: int | None = None
    ) -> dict[str, object]:
        """Revoke a previously accepted shard and subtract its exact contribution."""
        with self._lock:
            changed = self._db.revoke_shard(shard_id, reason=reason, expected_generation=expected_generation)
            roll_receipts: list[dict[str, object]] = []
            if changed:
                self._reducer.revoke_shard(shard_id)
                old_slices = self._shard_slices.pop(shard_id, None)
                if old_slices:
                    self._norm.retract_slices(old_slices)
                affected = self._rolls.retract_submission_shard(shard_id)
                roll_receipts = [receipt.to_dict() for receipt in affected]
            verdict = self._drift.evaluate_digest(self._reducer.active_digest)
            summary = self._reducer.summarize_digest(self._reducer.active_digest)
            return {
                "shard_id": shard_id, "revoked": changed, "remaining_count": summary.active_count,
                "digest_hash": summary.content_hash, "drift_score": verdict.drift_score,
                "roll_receipts": roll_receipts,
                "rolls": roll_receipts,
            }

    def rollback_version(
        self, target_version_id: int, expected_generation: int | None = None
    ) -> dict[str, object]:
        """Atomically roll back ledger version and restore all downstream stateful modules."""
        with self._lock:
            receipt = self._db.rollback_to_version(target_version_id, expected_generation=expected_generation)
            # Restores norm/reducer/optimizer/drift plus roll assembly and the
            # persisted per-shard slices used by exact norm retraction.
            self._restore_from_state_json(receipt.snapshot.state_json)
            opt = self._grad.export_snapshot()
            summary = self._reducer.summarize_digest(self._reducer.active_digest)
            roll_receipts = [item.to_dict() for item in self._rolls.all_receipts()]
            return {
                "previous_version_id": receipt.previous_version_id,
                "active_version_id": receipt.active_version_id,
                "new_generation": receipt.new_generation,
                "state_digest": receipt.snapshot.state_digest,
                "restored_weights": list(opt.weights),
                "restored_bias": opt.bias,
                "pending_samples": self._grad.pending_samples,
                "active_count": summary.active_count,
                "quarantined_rollers": list(self._drift.quarantined_rollers),
                "roll_receipts": roll_receipts,
                "rolls": roll_receipts,
            }

    def get_ledger_state(self) -> dict[str, object]:
        """Return synchronized ledger metadata and live module telemetry."""
        with self._lock:
            overview = self._db.get_overview()
            opt = self._grad.export_snapshot()
            summary = self._reducer.summarize_digest(self._reducer.active_digest)
            roll_receipts = [item.to_dict() for item in self._rolls.all_receipts()]
            return {
                "active_version_id": overview.active_version_id,
                "active_generation": overview.active_generation,
                "recipe_tag": overview.recipe_tag,
                "version_count": overview.version_count,
                "audit_count": overview.audit_count,
                "revoked_shards": list(overview.revoked_shards),
                "recent_submissions": list(overview.recent_submissions),
                "active_sample_count": summary.active_count,
                "weighted_mean_peel": summary.weighted_mean_peel,
                "digest_hash": summary.content_hash,
                "weights": list(opt.weights),
                "bias": opt.bias,
                "step_count": opt.step_count,
                "pending_samples": self._grad.pending_samples,
                "quarantined_rollers": list(self._drift.quarantined_rollers),
                "roll_receipts": roll_receipts,
                "rolls": roll_receipts,
                "roll_strengths": {item.roll_key: item.strength_n_mm for item in self._rolls.all_receipts()},
                "roll_peel_strengths": {item.roll_key: item.strength_n_mm for item in self._rolls.all_receipts()},
            }

    def close(self) -> None:
        self._db.close()
