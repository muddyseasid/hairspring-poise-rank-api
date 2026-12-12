# Design Architecture — Hairspring Poise Rank

## 1. Domain Context

In haute horlogerie regulation benches, watchmakers pair a Breguet overcoil hairspring with a balance wheel carrying four to eight peripheral gold or platinum poise screws. Adjusting screw mass distribution shifts balance inertia (mg*mm^2), oscillation amplitude (deg), six-position daily rate delta (s/day), lift angle (deg), beat frequency (vph), and beat error (ms).

Bench timing machines emit candidate measurements in heterogeneous execution layouts: single measurements, small micro-batches, full tray scans, reordered arrival logs, multi-bench shards, and fixed-width padded arrays. The ranking and weight-update pipeline must produce identical poise-screw recommendations and parameter updates regardless of batching or ordering layout.

## 2. Module Dependency Graph

All seven subpackages follow a strict directed acyclic graph with cross-module references limited to public contracts and service interfaces:

```text
balance_cand_slice
   ├──> isochron_norm
   │       ├──> escapement_sum
   │       │       ├──> poise_rank_accum
   │       │       └──> beat_error_gate
   │       └──> poise_rank_accum
   └──> beat_error_gate

caliber_wal_db  (standalone persistence ledger)

poise_parity_audit  ──> all six domain subpackages
pipeline.py         ──> all seven subpackages
http_api.py         ──> pipeline.py
cli.py              ──> pipeline.py, http_api.py, poise_parity_audit
```

## 3. Core Invariance & Persistence Principles

### 3.1 Canonical Ordering & Rational Reduction
Every candidate entering `balance_cand_slice` is validated against a causal timestamp cutoff (`bench_ts <= cutoff_ts`), filtered for padding flags, rejection markers, and non-finite floating-point values, then keyed by `(caliber_ref, poise_sku, bench_seq)`. Downstream score and feature reduction in `escapement_sum` converts finite measurements to exact `fractions.Fraction` values so addition and subtraction are strictly associative and commutative. Readout scores are quantized to 12 decimal places (`10^-12`), with deterministic tie-breaking on `(caliber_ref, poise_sku, bench_seq)`.

### 3.2 Shift-Invariant Normalization
`isochron_norm` anchors positional spread and vertical rate delta around a median-of-three reference value drawn from sorted valid observations before summing shifted deviations in exact rational arithmetic. This prevents catastrophic precision loss when bench telemetry carries large baseline tick offsets, while explicitly handling zero-variance and empty-caliber edge cases.

### 3.3 Micro-Batch Elastic-Net Gradient Equivalence
`poise_rank_accum` accumulates per-feature ranking gradients in exact rational form across staged micro-batches. Elastic-net shrinkage (L1 soft-thresholding plus L2 decay), bench-step decay, and L2 norm clipping execute once at logical batch commit, guaranteeing identical updated weights whether a batch is processed in one shot or split across arbitrary micro-batches.

### 3.4 Beat-Error Drift Gate & Outlier Quarantine
`beat_error_gate` computes normalized caliber weights using max-shifted exponential scaling to eliminate overflow and underflow across extreme score ranges. Shards whose beat error exceeds configured limits or deviates strongly from peer shards are quarantined so magnetized or faulty bench telemetry cannot corrupt active caliber weights.

### 3.5 WAL Ledger, Idempotency & Cross-Module Rollback Fencing
`caliber_wal_db` uses SQLite in WAL mode with `BEGIN IMMEDIATE` transactions across `caliber_epochs`, `poise_rank_commits`, and `retracted_weights`. Optimistic epoch checks and `batch_key` payload hashes guarantee idempotent replay and reject conflicting payloads. Rolling back a caliber to an earlier epoch atomically updates the ledger and fences downstream state in `isochron_norm`, `escapement_sum`, `poise_rank_accum`, and `beat_error_gate` so pre-rollback buffers or caches cannot leak into subsequent commits.

## 4. Phase-2 Extension Hooks

The current implementation intentionally leaves clean extension boundaries for future iterations:
1. **Thermal Isochronism Calibration Hook**: `IsochronNormService` accepts a configuration record where temperature-band offsets (8 C, 23 C, 38 C) can be attached without altering the core standardization contract.
2. **Listwise Pairwise Ranking Objective**: `PoiseRankAccumService` isolates gradient generation from the elastic-net update step so a pairwise margin gradient generator can be registered later.
3. **Replicated Bench Snapshot Sync**: `CaliberWalDbService` encapsulates all SQLite transactions behind explicit commit/retract/rollback records, enabling future WAL log shipping across workshop benches.
