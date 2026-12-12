# Technical Specification — Hairspring Poise Rank

## 1. Data Contracts

### 1.1 Candidate Telemetry (`BalanceCandidate`)
- `caliber_ref: str` — Watch movement caliber identifier (e.g., `CAL-3235`).
- `poise_sku: str` — Poise-screw and hairspring pairing identifier (e.g., `PS-AU-04`).
- `bench_seq: int` — Monotonic bench sequence number within the caliber.
- `bench_ts: float` — Bench measurement timestamp in seconds.
- `inertia_mg_mm2: float` — Balance wheel moment of inertia (mg*mm^2).
- `amplitude_deg: float` — Oscillation amplitude in degrees.
- `rate_delta_s_day: float` — Positional rate deviation (seconds/day).
- `vertical_delta_s_day: float` — Crown-down minus dial-up vertical rate spread (seconds/day).
- `lift_angle_deg: float` — Escapement lift angle in degrees.
- `beat_freq_vph: float` — Nominal beat frequency in vibrations per hour.
- `beat_error_ms: float` — Escapement beat error in milliseconds.
- `target_quality: float` — Supervised bench regulation score for ranking gradient updates.
- `is_padding: bool` — Marks synthetic fixed-width batch padding slots.
- `rejected: bool` — Marks bench-rejected or manually voided readings.
- `mask: int` — Binary validity mask (`1` valid, `0` masked).

### 1.2 Determinism & Parity Guarantees
For any fixed candidate collection and `cutoff_ts`, the following six execution strategies MUST yield identical Top-K `poise_sku` rankings, identical 12-decimal quantized scores, identical exact rational digest hashes, and identical post-commit elastic-net ranking weights:
1. `single`: One candidate staged per micro-batch.
2. `micro`: Small fixed micro-batches (size 2-4).
3. `full`: Single full batch.
4. `shuffled`: Deterministically permuted input order.
5. `sharded`: Partitioned across canonical `(caliber_ref, poise_sku, bench_seq)` hash shards and merged.
6. `padded`: Interleaved with padding slots (`is_padding=True`, `mask=0`, `PAD_` SKUs), rejected rows, and non-finite sentinels (`NaN`, `Inf`, `-Inf`).

## 2. Numerical & Operational Guards

- **Causal Cutoff**: Records with `bench_ts > cutoff_ts` are discarded prior to statistics computation and training.
- **Large Offset Stability**: Adding a constant baseline offset (up to `10^9`) to `rate_delta_s_day` or `vertical_delta_s_day` leaves standardized z-scores invariant within `10^-11`.
- **Zero-Variance & Empty Caliber**: Uniform features produce `0.0` standardized scores with `zero_variance=True`; empty filtered sets return empty ranking results without raising exceptions.
- **Exponent Safety**: Caliber weight normalization handles arbitrary positive or negative score magnitudes (e.g., `+/- 1000.0`) without overflow or underflow.
- **Outlier Shard Quarantine**: Shards exceeding `max_beat_error_ms` or deviating beyond `quarantine_sigma` from median shard beat error are quarantined and excluded from active caliber weighting.
- **Bounded Memory**: Processing `N` candidates across streaming batches uses `O(K + C)` persistent state rather than unbounded raw record retention.

## 3. SQLite WAL Persistence & Rollback Contract

Database tables created with `PRAGMA journal_mode=WAL`:
- `caliber_epochs(caliber_ref PRIMARY KEY, current_epoch, policy_epoch, updated_at)`
- `poise_rank_commits(commit_id PRIMARY KEY, caliber_ref, batch_key, epoch, payload_hash, digest, top_k_json, weights_json, status, created_at)`
- `retracted_weights(retraction_id PRIMARY KEY, caliber_ref, batch_key, poise_sku, bench_seq, epoch, reason, created_at)`

Invariants:
- Re-submitting `(caliber_ref, batch_key)` with the same `payload_hash` returns the committed result idempotently.
- Re-submitting `(caliber_ref, batch_key)` with a different `payload_hash` fails with conflict (`409`).
- Submitting with `expected_epoch != current_epoch` fails with epoch conflict (`409`).
- Rolling back to `target_epoch` marks commits with `epoch > target_epoch` as `rolled_back`, updates `current_epoch = target_epoch`, increments `policy_epoch`, and triggers downstream fencing in normalization, score reduction, gradient accumulation, and beat-error gating.

## 4. Phase-2 Interface Reservations

- `config/defaults.json` reserves optional sections for thermal compensation coefficients and pairwise margin thresholds.
- `CaliberWalDbService.export_commit_log()` exposes ordered commit records suitable for future snapshot replication.

## 5. Live-Weight Read-Only Recompute & Assembly Release Fencing

### 5.1 Audit Anchored At In-Use Weights
The six-mode parity audit and the read-only recompute run on throwaway services
whose accumulator is seeded with the caliber's **current in-use weights** (not the
epoch-0 seed) and positioned at the active epoch so bench-step decay matches
production. They never call any mutating ledger or live-service method, so
review/recompute cannot alter the official books: epoch state, live weights, and
the commit set are byte-identical before and after a review.

### 5.2 Batched-vs-Full Recompute Parity
`PoiseParityAuditService.recompute_readonly()` executes two throwaway passes from
the same live-weight baseline and active epoch: one full batch and one streaming
pass split into arbitrary micro-batches. Both preload the same already-committed
persistent history (when requested) so the readout reflects the production
reducer's cross-batch accumulator. The two passes MUST yield identical Top-K
`poise_sku` orderings, identical exact rational digests and score sums for the
submitted candidate set, and identical post-step weights
(`ReadonlyRecomputeReport.batched_matches_full == True`). Peak Python
(`tracemalloc`) memory for a 1000-candidate recompute MUST stay under 8 MiB.

### 5.3 Assembly Release Receipt Ruling
`HairspringPoisePipeline.rule_on_assembly_release(caliber_ref, batch_key)` is a
read-only ledger ruling. A commit receipt may gate assembly release only while it
is simultaneously:
1. present in the ledger with `status == 'committed'` (a `rolled_back` receipt is fenced), and
2. the caliber head: `commit.epoch == current_epoch` (any newer commit fences older receipts), and
3. weight-current: the receipt's stored weights equal the in-use accumulator weights.

A fenced or unknown receipt remains valid for read-only uses — ledger lookup,
parity audit, read-only recompute, and retraction traceability — but never for
assembly release. After a weight update or rollback, the old receipt cannot
release parts until a fresh recompute and commit produce a new head receipt.

### 5.4 Concurrent Write Serialization
`HairspringPoisePipeline` serializes its mutating paths
(`recommend_batch`, `retract_screw`, `rollback_caliber`) behind a process-wide
lock so concurrent tuning requests cannot advance the in-memory normalizer,
reducer, accumulator, and gate out of step with the SQLite WAL ledger, which
already serializes itself via `BEGIN IMMEDIATE`.
