# Architecture and Design (`neoprene_belt_reduce`)

## 1. Problem Context

Chloroprene synchronous timing belt production applies elastomer skim coats across multi-roller calender stacks (`CAL-LINE-01` .. `CAL-LINE-03`). Inline gauges measure fiberglass cord tension, compound Mooney viscosity, nip gap, roll temperature, and ply peel force along each belt lot. Because telemetry arrives as asynchronous micro-batches from independent roller controllers, naive floating-point aggregation suffers from batch-order drift, catastrophic cancellation on offset baselines, gradient leakage across rollbacks, and unguarded outlier rollers.

## 2. Acyclic Module Dependency Graph

Every domain capability is isolated in its own subpackage exposing `contracts.py` and `service.py`:

```text
calender_roll_slice
   ├──> peel_force_norm
   │       └──> tooth_shard_reduce
   │               ├──> elastomer_grad_step
   │               └──> delam_drift_fence
   └────────────────────────────────────────┐
                                            ▼
belt_snapshot_db ─────────────────> pipeline.py & calender_replay_kit
                                            │
                                            ├──> roll_assembly (roll-scoped exact receipts + coalescing gate)
                                            ▼
                                   http_api.py / cli.py
```

Cross-subpackage imports occur strictly along this DAG through public package exports, `contracts.py`, or `service.py`. `roll_assembly` sits at the orchestration layer: it imports only `calender_roll_slice.contracts` and `tooth_shard_reduce`/`peel_force_norm` contracts, and `pipeline.py` owns its lifecycle and snapshot persistence.

## 3. Core Numerical and State Invariants

### 3.1 Causal Gating and Mask Isolation
`calender_roll_slice` evaluates each raw sensor reading before any numerical reduction:
- Readings with `is_padding=True` or `is_splice=True` are isolated into audit rejection counters and contribute zero weight to moments, digests, gradients, or drift scores.
- Any reading with `sample_ts_ms > cutoff_ts_ms` is rejected to prevent future-window leakage into causal shift features.
- Non-finite sensor values or non-positive roller weights are rejected prior to scaling.
- Accepted records are deduplicated on canonical key `(roller_line, belt_lot, gauge_seq)` and sorted deterministically.

### 3.2 Anchor-Subtracted Exact Channel Scaling
`peel_force_norm` represents channel readings as exact `10^12`-scaled Python integers and subtracts the canonical minimum anchor before accumulating first and second integer moments. Re-anchoring during shard merge or retraction uses exact integer shift algebra:
- Merging moments from arbitrary micro-batch splits or shard orderings yields identical mean and standard deviation values.
- Large constant channel offsets (such as `+1e9`) do not suffer loss of variance precision.
- Empty channels and zero-variance channels safely map normalized outputs to `0.0`.

### 3.3 Fixed-Point Exact Shard Reduction and Retraction
`tooth_shard_reduce` quantizes per-sample sufficient statistics (total weight, weighted features, weighted peel target, feature-target cross terms, and weighted Gram entries) to exact `10^12` integer micro-units. Because Python arbitrary-precision integer addition is strictly commutative and associative, single-item, micro-batch, full-batch, shuffled, sharded, and padded modes produce identical `ToothShardDigest` states and SHA-256 content fingerprints. Late roller retractions subtract exact integer deltas without residual drift.

### 3.4 Epoch-Fenced Clamped Gradient Accumulation
`elastomer_grad_step` accumulates exact integer digest terms into pending micro-batch buffers before applying one high-precision regression step in `commit_step()`. Each gradient component is clamped symmetrically to `[-grad_clip_abs, +grad_clip_abs]` before updating the diagonal second-moment preconditioner. Restoring a committed `OptimizerSnapshot` unconditionally clears all uncommitted pending buffers so pre-rollback micro-batches cannot leak into subsequent epochs.

### 3.5 Overflow-Safe Reliability Weighting and Quarantine
`delam_drift_fence` normalizes per-roller reliability scores by subtracting the maximum scaled score prior to exponentiation, preventing overflow on large positive scores and zero-division on large negative scores. Robust cohort deviation relative to the roller median isolates outlier rollers into the quarantine set before computing weighted cohort peel drift.

### 3.6 SQLite WAL Optimistic Concurrency and Rollback
`belt_snapshot_db` persists `calender_versions`, `roll_audit_log`, and `revoked_shards` in WAL mode (`PRAGMA journal_mode=WAL`) using `BEGIN IMMEDIATE` transactions. Every commit and rollback monotonically advances `generation`, fencing stale concurrent writers with `ConcurrencyConflictError`. Reusing a `submission_key` with an identical payload digest returns `duplicate_noop`; reusing it with a modified payload raises `IdempotencyConflictError`.

### 3.7 Roll-Scoped Assembly, Recovery, and Bounded Coalescing
The global ledger digest drives online regression and drift, but lab acceptance is per physical roll `(roller_line, belt_lot)`. `roll_assembly.RollAssemblyService` reduces each accepted roll group into a strength-only exact `10^12` integer digest (raw `roller_weight` and `peel_force_n_mm` only, so online feature normalization history cannot move the answer) and upserts contributions by `"{shard_id}::{roll_key}"`. Because the merged statistics are plain integer sums, whole-roll, split-shard, shuffled, and restart-replayed executions produce byte-identical roll `digest_hash` and quantized `strength_n_mm`; replaying a committed shard after a crash replaces its contribution instead of double-counting. Roll state and the per-submission canonical slices live inside the version `state_json`, so a new process on the same file ledger restores every receipt (verified by the `roll-replay` scenario, which performs real SIGTERM restart through the HTTP server).

Intake rejects empty slots (`empty_slot`, including marker-only dictionary rows and top-level `empty_slots`) and expired readings (`expired_reading` via `now_ms`/`max_reading_age_ms` or `expires_at_ms`) before any reduction; they appear only in rejection evidence, never in strength or audit sample counts. Mixed compound batches are isolated by the roll key: a high-Mooney line's contributions never merge into a neighbor line's receipt.

`CoalescingGate` implements the multi-line time/memory trade-off as a deterministic state machine over arrival events: `independent` releases each line immediately (fast lines are never blocked), `barrier` holds all lines until the expected cohort arrives (best combined timing, worst fast-line latency), and `bounded` releases complete/ready lines immediately but otherwise waits at most `CoalesceBudget.max_wait_ms` and flushes at the deadline; buffered-item pressure (`max_buffered_items`) forces an early flush. `simulate_coalescing_strategies` replays one virtual-clock stream through all three policies without sleeping, reporting release timelines and wait evidence; the replay runner additionally measures real `elapsed_ms` and `tracemalloc` peak against the existing 64,000 KiB budget.

## 4. Phase-2 Extension Hooks

1. **Multi-Recipe Ledger Partitioning**: Extend `calender_versions` indexing with a `compound_family` partition key to manage concurrent recipe lines in one SQLite file.
2. **Pluggable Outlier Detectors**: Inject alternative robust deviation estimators into `DelamDriftFenceService` via a protocol hook without altering `DriftGateDecision`.
3. **Snapshot Retention Pruning**: Add an offline compaction command that archives historical `state_json` rows while keeping genesis and active lineage intact.
