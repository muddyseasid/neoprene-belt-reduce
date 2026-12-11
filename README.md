> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Neoprene Belt Reduce (`neoprene_belt_reduce`)

A pure Python 3.11 standard-library engine for chloroprene (CR) timing belt calendering rubber-coating peel-strength feature reduction, micro-batch gradient updates, delamination drift gating, and SQLite WAL versioned rollback.

## Local Verification and CLI Quick Start

Run the full unit test suite directly with Python 3.11 (zero third-party dependencies):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is installed locally, the same suite runs via `pyproject.toml`:

```bash
pytest -q
```

Run the built-in CLI workflows:

```bash
# End-to-end calendering batch submission, idempotent replay, and atomic rollback
PYTHONPATH=src python3 -m neoprene_belt_reduce demo --items 24 --seed 42

# Streaming micro-batch throughput, P95 latency, and tracemalloc peak memory check
PYTHONPATH=src python3 -m neoprene_belt_reduce bench --items 400 --batches 20 --seed 42

# Six-mode parity audit, late shard retraction, rollback pending purge, and roller quarantine
PYTHONPATH=src python3 -m neoprene_belt_reduce fault-replay --seed 42

# Roll shard interruption/restart parity, out-of-order assembly, line isolation,
# empty-slot/expired rejection, and bounded multi-line coalescing budget audit
PYTHONPATH=src python3 -m neoprene_belt_reduce roll-replay --seed 42
# (aliases: shard-replay, roll-demo)

# Launch local HTTP API server
PYTHONPATH=src python3 -m neoprene_belt_reduce serve --host 127.0.0.1 --port 8000
```

## Domain Architecture and Module Boundaries

During multi-roller calendering of chloroprene synchronous timing belts, ply peel strength (`peel_force_n_mm`) depends on fiberglass cord tension (`cord_tension_n`), compound Mooney viscosity (`compound_mooney`), calender nip gap (`nip_gap_mm`), and roll surface temperature (`roll_temp_c`). Distributed line controllers emit micro-batches of varying sizes and arrival orders, alongside splice transitions, padded buffer slots, and late lab retractions.

The codebase is partitioned into isolated subpackages wired in an acyclic dependency graph:

| Subpackage | Responsibility |
| --- | --- |
| `calender_roll_slice` | Multi-roller sensor intake, causal timestamp cutoff, splice/padding mask isolation, finite value validation, and deterministic `(roller_line, belt_lot, gauge_seq)` shard bucketing. |
| `peel_force_norm` | Two-pass anchor-subtracted integer moment scaling across channels with zero-variance and empty-channel protection, associative parallel merge, and exact slice retraction. |
| `tooth_shard_reduce` | Fixed-point `10^12` scaled-integer shard summation guaranteeing commutative and associative equivalence across single, micro-batch, full-batch, shuffled, sharded, and padded execution, plus exact late-roller retraction deltas. |
| `elastomer_grad_step` | Per-feature clamped diagonal-preconditioned micro-batch gradient accumulator for peel-strength regression weights with epoch fencing and full pending-buffer purge upon snapshot restore. |
| `delam_drift_fence` | Cross-batch delamination drift tracker, max-shifted overflow/underflow-safe roller reliability weighting, robust outlier-roller quarantine, and recipe-version fencing. |
| `belt_snapshot_db` | SQLite WAL snapshot database (`calender_versions`, `roll_audit_log`, `revoked_shards`) using `BEGIN IMMEDIATE` optimistic generation fencing, idempotent submission replay, late revocation, and atomic version rollback. |
| `roll_assembly` | Roll-scoped `(roller_line, belt_lot)` exact strength assembly with idempotent shard upsert, restart-safe JSON state, evidence-bearing `RollStrengthReceipt`, exact contribution retraction, and the budget-aware `independent`/`barrier`/`bounded` multi-line coalescing gate. |
| `calender_replay_kit` | Six-mode parity audit engine, fault-injection replay suite (including roll shard recovery and line isolation), and `tracemalloc` bounded-memory streaming benchmark runner. |

Top-level orchestration lives in `pipeline.py`, `http_api.py`, and `cli.py`. See [docs/DESIGN.md](docs/DESIGN.md) and [docs/SPEC.md](docs/SPEC.md) for detailed state contracts and operational invariants.

## Roll Shard Recovery and Line Isolation

The same `/api/v1/calender/submit` entry serves whole-roll tests and interrupted shard submissions. Every accepted reading is attributed to its roll identity `(roller_line, belt_lot)`; each submission contributes an exact `10^12` fixed-point strength digest upserted under a stable `shard_id × roll_key` key. Integer addition is commutative/associative, so shard splitting, arbitrary arrival order, duplicate replay after a process restart (file-backed SQLite ledger), and mixed-line batches all yield the same roll `strength_n_mm` and `digest_hash` as a single whole-roll submission. High-Mooney compound on one line can never move another line's roll receipt.

Empty slots (`is_empty_slot=true`, marker rows without measurements, or top-level `empty_slots`) and expired readings (`max_reading_age_ms` with `now_ts_ms`, or per-reading `expires_at_ms`) are rejected with `empty_slot` / `expired_reading` reasons, excluded from roll sample counts, strength sums, and audit `sample_count`, and listed in the receipt's `rejected_entries` / `mask_counts` and per-roll `rejection_counts`.

Each submit receipt carries `roll_receipts` (also exposed as `rolls` and `roll_strengths`); every `RollStrengthReceipt` reports `strength_n_mm` (with `peel_strength_n_mm` / `weighted_mean_peel` aliases), the exact `weight_sum_fp` / `peel_weighted_fp` derivation (`basis`), and per-shard `evidence` (submission key, shard id, payload digest, counts, gauge range, hash). `GET /api/v1/calender/rolls?roller_line=&belt_lot=` lists all durable roll receipts. The `roll-replay` CLI / `POST /api/v1/calender/replay {"mode":"roll"}` audits the full scenario and reports coalescing wait timelines plus `elapsed_ms` and `peak_memory_kib` against the 64 MiB / time budgets.

## HTTP API Endpoints

The standard-library `ThreadingHTTPServer` exposes a handler-registry JSON API:

- `GET /healthz`: Liveness probe reporting active `version_id` and `generation`.
- `GET /routes`: Declarative route listing with HTTP method, path, and description.
- `POST /api/v1/calender/submit`: Validate, normalize, reduce, update weights, evaluate drift, and persist an atomic version snapshot. Supports `submission_key`, `readings`, `cutoff_ts_ms`, `shard_id`, `expected_generation`, `commit_optimizer`, plus roll-recovery gating `now_ts_ms` (alias `now_ms`), `max_reading_age_ms` (aliases `reading_ttl_ms`/`ttl_ms`), `empty_slots` (alias `slots`), and `roll_expected_shards`. Response includes per-roll `roll_receipts` with strength and evidence.
- `GET /api/v1/calender/ledger`: Inspect active ledger version, monotonic generation, revoked shards, recent submissions, weights, quarantined rollers, and all `roll_receipts`.
- `GET /api/v1/calender/rolls`: List roll strength receipts with optional `roller_line` / `belt_lot` query filters.
- `POST /api/v1/calender/rollback`: Atomically restore a target `target_version_id` across the WAL ledger and all stateful downstream modules while purging uncommitted pending gradients.
- `POST /api/v1/calender/replay`: Run on-demand `parity` (six-mode equivalence), `fault` (idempotency, retraction, rollback, quarantine, roll recovery/isolation), or `roll` (dedicated roll shard recovery + coalescing budget) verification suites.

## Configuration and Phase-2 Roadmap

Runtime defaults are loaded from `config/defaults.json` (`fixed_point_scale`, channel thresholds, gradient clipping limits, drift quarantine bounds, and HTTP bind defaults).

Planned Phase-2 extensions (intentionally scoped out of the initial pure-stdlib release):

1. **Multi-Compound Recipe Branching**: Parallel version trees for simultaneous CR and HNBR belt lines sharing one ledger database.
2. **Async Roller Telemetry Transport**: Streaming binary frame ingestion over persistent TCP channels with backpressure watermarks.
3. **Cold Snapshot Compaction**: Periodic archival of superseded `calender_versions` payloads beyond a configurable retention window.

## Optional Container Deployment

To build and launch the HTTP API service in an isolated Python 3.11 container mapped to host port `18572`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18572/healthz
docker compose down
```
