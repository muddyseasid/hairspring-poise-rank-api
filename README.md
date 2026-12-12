> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Hairspring Poise Rank

Pure Python 3.11 micro-batch ranking and poise-weight recommendation engine for mechanical watchmaking balance-wheel and Breguet overcoil hairspring regulation benches.

Given bench telemetry for candidate poise-screw and hairspring pairings (balance inertia, oscillation amplitude, six-position rate delta, lift angle, beat frequency, and beat error), the engine produces deterministic Top-K screw-combination recommendations and updates ranking weights with strict parity across single-item, micro-batch, full-batch, shuffled, multi-shard, and padded executions.

## Local Quickstart (Pure Python 3.11)

No third-party packages or virtual environments are required. Run the test suite and CLI commands directly with Python 3.11:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q
```

Run the interactive workshop demonstration, bounded-memory benchmark, and six-mode parity fault replay:

```bash
PYTHONPATH=src python3 -m hairspring_poise_rank demo
PYTHONPATH=src python3 -m hairspring_poise_rank bench --items 480 --batches 12
PYTHONPATH=src python3 -m hairspring_poise_rank fault-replay
```

Start the local HTTP API server on port 8000:

```bash
PYTHONPATH=src python3 -m hairspring_poise_rank serve --host 127.0.0.1 --port 8000
```

## Architecture & Module Overview

The codebase is organized into seven isolated subpackages under `src/hairspring_poise_rank/` plus top-level orchestration (`pipeline.py`, `http_api.py`, `cli.py`):

- `balance_cand_slice`: Candidate intake, causal bench-log timestamp cutoff, padding/rejected/non-finite isolation, and deterministic canonical sharding by `(caliber_ref, poise_sku, bench_seq)`.
- `isochron_norm`: Offset-invariant feature standardization anchored on median-of-three reference statistics with zero-variance and empty-caliber guards.
- `escapement_sum`: Exact rational (`fractions.Fraction`) score and feature accumulation quantized to 12 decimal places at readout, deterministic Top-K tie-breaking, and late poise-screw retraction.
- `poise_rank_accum`: Elastic-net (L1 + L2) micro-batch ranking-weight gradient accumulator with bench decay, norm clipping, epoch fencing, and atomic staged-buffer wipe on rollback.
- `beat_error_gate`: Cross-batch positional beat-error drift detector, overflow-safe normalized caliber weighting, outlier shard quarantine, and policy epoch fencing.
- `caliber_wal_db`: SQLite WAL ledger (`caliber_epochs`, `poise_rank_commits`, `retracted_weights`) with `BEGIN IMMEDIATE` optimistic epoch locks, idempotent batch replay, conflict detection, late retraction, and version rollback.
- `poise_parity_audit`: Six-mode execution parity verifier (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), rollback/retraction fault-replay runner, and `tracemalloc` bounded-memory benchmarker.

## HTTP API Reference

When running `serve`, the service exposes JSON endpoints via Python's `ThreadingHTTPServer`:

- `GET /healthz`: Liveness status and active SQLite WAL mode check.
- `GET /routes`: Machine-readable list of supported routes and methods.
- `POST /api/v1/poise/recommend`: Submit a poise-screw candidate batch with optional `batch_key`, `expected_epoch`, and `cutoff_ts`; returns deterministic Top-K recommendations, updated weights, drift status, and commit metadata.
- `GET /api/v1/poise/ledger?caliber_ref=CAL-3235`: Inspect active epoch, committed batches, and retracted screw records.
- `POST /api/v1/poise/rollback`: Roll back a caliber to `target_epoch`, atomically fencing normalization, rational accumulators, gradient buffers, and beat-error gate state.
- `POST /api/v1/poise/parity`: Run an on-demand six-mode equivalence audit over a submitted candidate set, anchored at the caliber's current in-use weights on throwaway services (the ledger is never mutated).
- `POST /api/v1/poise/recompute`: Read-only recompute from the in-use weights. Runs a full-batch pass and a streaming micro-batch pass and certifies `batched_matches_full` (identical Top-K, digest, score sum, and updated weights), replaying the committed persistent history by default; reports `tracemalloc` peak memory (a 1000-candidate recompute stays under 8 MiB).
- `POST /api/v1/poise/release-verdict`: Read-only ruling on whether a historical commit `batch_key` receipt may still gate assembly release. It is release-eligible only while it is the committed, non-rolled-back caliber head whose stored weights equal the in-use weights; otherwise it stays valid for read-only traceability (ledger lookup, parity audit, recompute, retraction) but is fenced from release.

## Configuration & Phase-2 Roadmap

Runtime defaults live in `config/defaults.json` and can be overridden via CLI flags (`--config`, `--db`).

Planned Phase-2 extensions documented in `docs/DESIGN.md` and `docs/SPEC.md`:
1. Thermal chamber compensation hooks for 8 C / 23 C / 38 C isochronism curves.
2. Multi-watchmaker bench fleet federation over replicated SQLite snapshots.
3. Pairwise listwise ranking objective plugin slot alongside the current pointwise elastic-net step.

## Container Deployment (Optional)

To run the HTTP service in an isolated Python 3.11 container mapped to host port `18592`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18592/healthz
```
