# Engineering Specification (`neoprene_belt_reduce`)

## 1. Runtime and Packaging Constraints

- **Runtime**: Python 3.11+ standard library only (`dependencies = []` in `pyproject.toml`).
- **Persistence**: Embedded SQLite 3 in WAL journal mode (`calender_versions`, `roll_audit_log`, `revoked_shards`).
- **Concurrency**: Process-local `RLock` synchronization combined with SQLite `BEGIN IMMEDIATE` and monotonic optimistic `generation` tokens.
- **Deterministic Numerics**: `10^12` fixed-point scaled integers for reduction and anchor-shifted channel moments; `Decimal` 50-digit arithmetic with `ROUND_HALF_EVEN` quantization for final outputs.

## 2. Data Contracts

### 2.1 Sensor Channels
Each `CalenderReading` carries four feature channels and one peel target:
- `cord_tension_n` (N)
- `compound_mooney` (ML 1+4 @ 100 C)
- `nip_gap_mm` (mm)
- `roll_temp_c` (C)
- `peel_force_n_mm` (N/mm)

Auxiliary metadata fields:
- Canonical identity: `(roller_line, belt_lot, gauge_seq)`
- Station & time: `roller_id`, `sample_ts_ms`
- Masking & weights: `roller_weight`, `is_splice`, `is_padding`, `recipe_version`
- Slot/expiry gating: `is_empty_slot` (explicit empty-slot marker), `expires_at_ms` (optional validity deadline)

A dictionary row without any of the five measurement keys (or with all five set to `null`) is parsed as an empty-slot marker. `SliceFilterPolicy` additionally accepts `now_ms` (deterministic evaluation clock) and `max_reading_age_ms` (age window; boundary is inclusive). Rejection reasons are a stable vocabulary: `padding_masked`, `splice_masked`, `empty_slot`, `missing_identifier`, `invalid_sequence_or_ts`, `recipe_version_mismatch`, `future_timestamp_cutoff`, `expired_reading`, `non_finite_*`, `non_positive_weight`, `duplicate_canonical_key`. Every rejected record is counted in `SliceBatchResult.mask_counts` / `RejectionEntry` lists and never contributes to roll strength, digest counts, gradient state, drift scores, or the audit `sample_count`.

### 2.2 Snapshot Ledger Schema
- `calender_versions(version_id, parent_version, generation, recipe_tag, state_json, state_digest, is_active, created_at_ms)`
- `roll_audit_log(submission_key, version_id, payload_digest, shard_id, sample_count, status, created_at_ms)`
- `revoked_shards(shard_id, version_id, reason, revoked_at_ms)`

The version `state_json` additionally carries the `rolls` roll-assembly state
(`RollAssemblyService.export_state()`) and the persisted `shard_slices` needed
for exact norm retraction after restart. Restoring the active snapshot on
pipeline construction therefore recovers every roll receipt and contribution
without replaying the audit log.

### 2.3 Roll Strength Receipt Contract
A roll is keyed by `RollKey(roller_line, belt_lot)`. Each submission contributes
one exact fixed-point strength digest per touched roll under the upsert key
`"{resolved_shard_id}::{roller_line}|{belt_lot}"`. `RollStrengthReceipt.to_dict()`
contains:
- `strength_n_mm` (aliases `peel_strength_n_mm`, `weighted_mean_peel`):
  `ROUND_HALF_EVEN` 1e-6 quantized roller-weighted mean peel;
- `weight_sum_fp`, `peel_weighted_fp`, `sample_count`, `total_weight`,
  `digest_hash` (SHA-256 over the exact strength/roller statistics);
- `shard_count`, `shard_ids`, `contribution_keys`, `complete`,
  `expected_shard_count`;
- `rejected_count`, `rejection_counts`;
- `evidence[]`: per-shard `contribution_key`, `shard_id`, `submission_key`,
  `payload_digest`, counts, `rejection_counts`, `digest_hash`, gauge range,
  `received_at_ms`;
- `basis`: the exact formula and integer terms used for the strength.

Invariant: for the same accepted reading set (after identical gating), the
assembled roll receipt is identical in `strength_n_mm` and `digest_hash` across
whole submission, arbitrary shard splits, shuffled arrival, duplicate replay,
and process restart. Rolls are independent: a mixed-line batch merges only
contributions with the same `(roller_line, belt_lot)` key.

## 3. HTTP API Contract

| Method | Path | Success | Error Mapping |
| --- | --- | --- | --- |
| `GET` | `/healthz` | `200 OK` | - |
| `GET` | `/routes` | `200 OK` | - |
| `POST` | `/api/v1/calender/submit` | `200 OK` (`committed` / `duplicate_noop`, always with `roll_receipts` strength+basis) | `400` invalid payload, `409` idempotency or generation conflict |
| `GET` | `/api/v1/calender/ledger` | `200 OK` (includes `roll_receipts`) | - |
| `GET` | `/api/v1/calender/rolls` | `200 OK` (`{rolls, roll_count}`, optional `roller_line`/`belt_lot` query) | - |
| `POST` | `/api/v1/calender/rollback` | `200 OK` | `400` missing target, `404` unknown version, `409` stale generation |
| `POST` | `/api/v1/calender/replay` | `200 OK` (`parity` / `fault` / `roll`) | `400` unsupported replay mode |

## 4. CLI Contract

- `python3 -m neoprene_belt_reduce demo [--items N] [--seed S] [--db PATH]`
- `python3 -m neoprene_belt_reduce bench [--items N] [--batches B] [--seed S]`
- `python3 -m neoprene_belt_reduce fault-replay [--seed S]`
- `python3 -m neoprene_belt_reduce roll-replay [--seed S]` (aliases `shard-replay`, `roll-demo`)
- `python3 -m neoprene_belt_reduce serve [--host H] [--port P] [--db PATH]`

All non-serving subcommands emit deterministic JSON to `stdout` and return exit code `0` on pass (`1` if `fault-replay` or `roll-replay` detects any invariant failure).

## 5. Verification Criteria

1. Six-mode parity (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`) yields identical `digest_hash`, regression `(weights, bias)`, `drift_score`, and channel moments.
2. Rolling back to a prior version restores normalizer moments, shard reducer digests, optimizer weights, and drift quarantine sets atomically while setting `pending_samples = 0` and advancing `generation`.
3. Streaming micro-batch benchmark reports positive throughput (`items_per_sec`), finite `p95_latency_ms`, and bounded `peak_memory_kib` under `tracemalloc`.
4. Phase-2 enhancements (multi-recipe partitioning, pluggable drift scoring, snapshot archival) remain cleanly decoupled behind existing snapshot JSON contracts.
5. Roll shard recovery (`roll-replay` / replay mode `roll`) proves: shuffled and restarted shard assembly reproduces the whole-roll `strength_n_mm` and `digest_hash`; duplicate replay after restart is `duplicate_noop` and still returns the strength receipt; `empty_slot` and `expired_reading` rows are rejected and excluded from strength and audit counts; a high-Mooney mixed batch leaves the neighboring line's receipt identical to its isolated run; and the `independent`/`barrier`/`bounded` coalescing timelines satisfy the configured `max_wait_ms` and 64,000 KiB peak-memory budget.
