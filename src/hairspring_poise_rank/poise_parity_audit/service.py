"""Six-mode parity auditor, rollback/retraction fault replay, and benchmarker."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Mapping, Sequence

from hairspring_poise_rank.balance_cand_slice.contracts import BalanceCandidate, SliceConfig
from hairspring_poise_rank.balance_cand_slice.service import BalanceCandSliceService
from hairspring_poise_rank.beat_error_gate.contracts import BeatGateConfig
from hairspring_poise_rank.beat_error_gate.service import BeatErrorGateService
from hairspring_poise_rank.caliber_wal_db.contracts import CommitRequest, EpochConflictError
from hairspring_poise_rank.caliber_wal_db.service import CaliberWalDbService
from hairspring_poise_rank.escapement_sum.contracts import ScoringConfig
from hairspring_poise_rank.escapement_sum.service import EscapementSumService
from hairspring_poise_rank.isochron_norm.contracts import NormConfig, StandardizedCandidate
from hairspring_poise_rank.isochron_norm.service import IsochronNormService
from hairspring_poise_rank.poise_parity_audit.contracts import (
    BenchmarkReport,
    FaultReplayReport,
    ModeExecutionSnapshot,
    ParityAuditReport,
    ReadonlyRecomputeReport,
)
from hairspring_poise_rank.poise_rank_accum.contracts import AccumConfig, StaleEpochError
from hairspring_poise_rank.poise_rank_accum.service import PoiseRankAccumService


def generate_bench_candidates(
    count: int = 16,
    caliber_ref: str = "CAL-3235",
    seed: int = 1523,
    base_ts: float = 1700000000.0,
) -> list[BalanceCandidate]:
    """Generate deterministic horology balance-wheel poise-screw candidates."""
    rng = random.Random(seed)
    alloys = ("AU18", "PT950", "TI5", "GLUC")
    return [
        BalanceCandidate(
            caliber_ref=caliber_ref,
            poise_sku=f"PS-{alloys[idx % 4]}-{idx:03d}",
            bench_seq=idx,
            bench_ts=base_ts + idx * 15.0,
            inertia_mg_mm2=round(11.4 + rng.uniform(-0.85, 0.85), 4),
            amplitude_deg=round(285.0 + rng.uniform(-22.0, 18.0), 3),
            rate_delta_s_day=round(rng.uniform(-2.6, 2.6), 4),
            vertical_delta_s_day=round(rng.uniform(-1.9, 1.9), 4),
            lift_angle_deg=53.0 if idx % 2 == 0 else 52.0,
            beat_freq_vph=28800.0,
            beat_error_ms=round(rng.uniform(0.02, 0.35), 4),
            target_quality=round(rng.uniform(-0.8, 1.4), 4),
            bench_slot=f"B{idx % 4}",
        )
        for idx in range(1, count + 1)
    ]


class PoiseParityAuditService:
    """Verifies six-mode ranking invariance, fault replay, and O(N) memory scaling."""

    def __init__(
        self,
        slice_config: SliceConfig | None = None,
        norm_config: NormConfig | None = None,
        scoring_config: ScoringConfig | None = None,
        accum_config: AccumConfig | None = None,
        gate_config: BeatGateConfig | None = None,
    ) -> None:
        self._slice_cfg = slice_config or SliceConfig()
        self._norm_cfg = norm_config or NormConfig()
        self._score_cfg = scoring_config or ScoringConfig()
        self._accum_cfg = accum_config or AccumConfig()
        self._gate_cfg = gate_config or BeatGateConfig()

    def _inject_padded_noise(
        self, candidates: Sequence[BalanceCandidate], caliber_ref: str, cutoff_ts: float | None
    ) -> list[BalanceCandidate]:
        noise = [
            BalanceCandidate(caliber_ref, "PAD_SLOT_001", 9001, 1700000001.0, 12.0, 290.0, 0.0, 0.0, 52.0, 28800.0, is_padding=True, mask=0),
            BalanceCandidate(caliber_ref, "PS-REJ-902", 9002, 1700000002.0, 12.5, 250.0, 4.2, 3.1, 52.0, 28800.0, rejected=True),
            BalanceCandidate(caliber_ref, "PS-NAN-903", 9003, 1700000003.0, math.nan, 280.0, math.inf, -math.inf, 52.0, 28800.0),
        ]
        if cutoff_ts is not None:
            noise.append(BalanceCandidate(caliber_ref, "PS-FUT-904", 9004, cutoff_ts + 120.0, 11.0, 295.0, 0.1, 0.1, 52.0, 28800.0))
        interleaved: list[BalanceCandidate] = []
        for idx, item in enumerate(candidates):
            interleaved.append(item)
            if idx < len(noise):
                interleaved.append(noise[idx])
        return interleaved + noise[len(candidates) :]

    def _run_mode(
        self, mode: str, raw_candidates: Sequence[BalanceCandidate], caliber_ref: str,
        cutoff_ts: float | None, micro_batch_size: int = 3,
        weight_baseline: Mapping[str, float] | None = None,
    ) -> ModeExecutionSnapshot:
        accum_cfg = self._accum_cfg
        if weight_baseline is not None:
            # Anchor the throwaway accumulator at the in-use production weights so
            # the audit recomputes what the live engine would, not the epoch-0 seed.
            accum_cfg = AccumConfig(
                learning_rate=self._accum_cfg.learning_rate,
                l1_penalty=self._accum_cfg.l1_penalty,
                l2_penalty=self._accum_cfg.l2_penalty,
                bench_decay=self._accum_cfg.bench_decay,
                grad_norm_clip=self._accum_cfg.grad_norm_clip,
                quantize_decimals=self._accum_cfg.quantize_decimals,
                initial_weights=dict(weight_baseline),
            )
        slicer, normalizer = BalanceCandSliceService(self._slice_cfg), IsochronNormService(self._norm_cfg)
        reducer, accum = EscapementSumService(self._score_cfg), PoiseRankAccumService(accum_cfg)

        mode_input = list(raw_candidates)
        if mode == "shuffled":
            random.Random(4207).shuffle(mode_input)
        elif mode == "padded":
            mode_input = self._inject_padded_noise(mode_input, caliber_ref, cutoff_ts)

        outcome = slicer.slice_candidates(mode_input, caliber_ref=caliber_ref, cutoff_ts=cutoff_ts)
        norm_res = normalizer.normalize(outcome.candidates, caliber_ref=caliber_ref, epoch=0)
        weights, records = accum.current_weights(caliber_ref), list(norm_res.records)

        if mode == "single":
            chunks = [[r] for r in records]
        elif mode == "micro":
            chunks = [records[i : i + micro_batch_size] for i in range(0, len(records), micro_batch_size)]
        elif mode == "sharded":
            by_key = {(r.candidate.caliber_ref, r.candidate.poise_sku, r.candidate.bench_seq): r for r in records}
            chunks = [[by_key[(c.caliber_ref, c.poise_sku, c.bench_seq)] for c in b.candidates] for b in outcome.shards]
        else:
            chunks = [records]

        partials = []
        for chunk in chunks:
            partials.append(reducer.build_partial(caliber_ref, chunk, weights=weights, epoch=0))
            accum.stage_micro_batch(caliber_ref, chunk, epoch=0)
        merged = reducer.merge_partials(caliber_ref, partials)
        report = reducer.readout(merged)
        commit_rep = accum.commit_staged(caliber_ref, epoch=0)
        return ModeExecutionSnapshot(
            mode=mode,
            accepted_count=outcome.stats.accepted,
            digest=report.digest,
            score_sum_str=report.score_sum_str,
            top_k_skus=tuple(item.poise_sku for item in report.top_k),
            top_k_scores=tuple(item.score_str for item in report.top_k),
            weights_str=dict(commit_rep.weights_str),
        )

    def audit_six_modes(
        self, candidates: Sequence[BalanceCandidate], caliber_ref: str = "CAL-3235",
        cutoff_ts: float | None = None, micro_batch_size: int = 3,
        weight_baseline: Mapping[str, float] | None = None,
    ) -> ParityAuditReport:
        """Execute all six layouts and verify bit-for-bit ranking & weight parity.

        When ``weight_baseline`` (the production in-use weights) is supplied, every
        mode recomputes from that shared baseline so the audit speaks for the live
        engine instead of the epoch-0 seed weights. All services are throwaway, so
        no production state is touched.
        """
        modes = ("full", "single", "micro", "shuffled", "sharded", "padded")
        snaps = [
            self._run_mode(m, candidates, caliber_ref, cutoff_ts, micro_batch_size, weight_baseline)
            for m in modes
        ]
        base = snaps[0]
        mismatches = [
            s.mode for s in snaps[1:]
            if (s.digest, s.score_sum_str, s.top_k_skus, s.top_k_scores, s.weights_str)
            != (base.digest, base.score_sum_str, base.top_k_skus, base.top_k_scores, base.weights_str)
        ]
        return ParityAuditReport(caliber_ref, not mismatches, base.mode, tuple(mismatches), tuple(snaps))

    def recompute_readonly(
        self,
        candidates: Sequence[BalanceCandidate],
        live_weights: Mapping[str, float],
        caliber_ref: str = "CAL-3235",
        cutoff_ts: float | None = None,
        micro_batch_size: int = 4,
        top_k: int | None = None,
        active_epoch: int = 0,
        prior_records: Sequence[StandardizedCandidate] = (),
    ) -> ReadonlyRecomputeReport:
        """Recompute rankings under in-use weights without mutating any live state.

        Two throwaway runs share the same ``live_weights`` baseline and the
        caliber's ``active_epoch`` (so bench-step decay matches production): a
        single full batch and a streaming pass chunked into micro-batches. When
        ``prior_records`` is supplied, both runs preload the same already-committed
        history first, reproducing the production reducer's persistent accumulator
        semantics; without it, the recompute scores only the submitted candidates.
        The report certifies both runs produce identical Top-K SKUs, exact rational
        digest, and post-step weights, and records the tracemalloc peak so callers
        can enforce the bounded-memory guard. The authoritative ledger is never
        written.
        """
        if active_epoch < 0:
            raise ValueError("active_epoch must be non-negative")
        baseline = dict(live_weights)
        accum_cfg = AccumConfig(
            learning_rate=self._accum_cfg.learning_rate,
            l1_penalty=self._accum_cfg.l1_penalty,
            l2_penalty=self._accum_cfg.l2_penalty,
            bench_decay=self._accum_cfg.bench_decay,
            grad_norm_clip=self._accum_cfg.grad_norm_clip,
            quantize_decimals=self._accum_cfg.quantize_decimals,
            initial_weights=baseline,
        )

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        try:
            slicer = BalanceCandSliceService(self._slice_cfg)
            outcome = slicer.slice_candidates(
                candidates, caliber_ref=caliber_ref, cutoff_ts=cutoff_ts
            )
            normalizer = IsochronNormService(self._norm_cfg)
            norm_res = normalizer.normalize(
                outcome.candidates, caliber_ref=caliber_ref, epoch=active_epoch
            )
            records = list(norm_res.records)

            # Full-batch reference pass.
            full_red = EscapementSumService(self._score_cfg)
            full_acc = self._seed_accum(accum_cfg, caliber_ref, active_epoch)
            base_w = full_acc.current_weights(caliber_ref)
            if prior_records:
                # Replay already-committed history so the readout reflects the same
                # persistent accumulator the production reducer carries forward.
                full_red.absorb_records(caliber_ref, list(prior_records), weights=base_w, epoch=0)
            full_report = full_red.absorb_records(
                caliber_ref, records, weights=base_w, epoch=active_epoch + 1
            )
            full_step = self._commit_full(caliber_ref, full_acc, records, active_epoch)

            # Streaming micro-batch pass from the identical baseline. Both the
            # preloaded history and every chunk are absorbed into the SAME persistent
            # accumulator (mirroring the production reducer), split only at the
            # gradient-staging boundary that defines micro-batches.
            stream_red = EscapementSumService(self._score_cfg)
            stream_acc = self._seed_accum(accum_cfg, caliber_ref, active_epoch)
            stream_w = stream_acc.current_weights(caliber_ref)
            if prior_records:
                stream_red.absorb_records(
                    caliber_ref, list(prior_records), weights=stream_w, epoch=0
                )
            chunk_size = max(1, micro_batch_size)
            for start in range(0, len(records), chunk_size):
                chunk = records[start : start + chunk_size]
                stream_red.absorb_records(
                    caliber_ref, chunk, weights=stream_w, epoch=active_epoch + 1
                )
                stream_acc.stage_micro_batch(caliber_ref, chunk, epoch=active_epoch)
            stream_report = stream_red.current_report(caliber_ref, top_k=top_k)
            stream_step = stream_acc.commit_staged(caliber_ref, epoch=active_epoch)
        finally:
            _, peak_bytes = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()

        full_top = tuple(item.poise_sku for item in full_report.top_k)
        stream_top = tuple(item.poise_sku for item in stream_report.top_k)
        matches = (
            full_top == stream_top
            and full_report.digest == stream_report.digest
            and full_report.score_sum_str == stream_report.score_sum_str
            and full_step.weights_str == stream_step.weights_str
        )
        return ReadonlyRecomputeReport(
            caliber_ref=caliber_ref,
            accepted_count=outcome.stats.accepted,
            read_only=True,
            baseline_weights={k: float(v) for k, v in baseline.items()},
            full_top_k_skus=full_top,
            full_digest=full_report.digest,
            full_score_sum_str=full_report.score_sum_str,
            full_updated_weights=dict(full_step.weights_float),
            batched_top_k_skus=stream_top,
            batched_digest=stream_report.digest,
            batched_updated_weights=dict(stream_step.weights_float),
            batched_matches_full=matches,
            peak_memory_kib=round(peak_bytes / 1024.0, 2),
        )

    def _seed_accum(
        self,
        accum_cfg: AccumConfig,
        caliber_ref: str,
        active_epoch: int,
    ) -> PoiseRankAccumService:
        """Create a throwaway accumulator positioned at the production active epoch."""
        accum = PoiseRankAccumService(accum_cfg)
        if active_epoch > 0:
            accum.rollback_and_wipe(caliber_ref, target_epoch=active_epoch)
        return accum

    def _commit_full(
        self,
        caliber_ref: str,
        accum: PoiseRankAccumService,
        records: Sequence,
        active_epoch: int,
    ):
        """Stage every record as one logical batch and commit once."""
        accum.stage_micro_batch(caliber_ref, records, epoch=active_epoch)
        return accum.commit_staged(caliber_ref, epoch=active_epoch)

    def run_fault_replay(self, caliber_ref: str = "CAL-3235") -> FaultReplayReport:
        """Verify six-mode parity, exact late retraction, rollback fencing, and quarantine."""
        cands = generate_bench_candidates(count=14, caliber_ref=caliber_ref, seed=1523)
        cutoff = cands[-1].bench_ts
        parity = self.audit_six_modes(cands, caliber_ref=caliber_ref, cutoff_ts=cutoff)

        slicer, normalizer = BalanceCandSliceService(self._slice_cfg), IsochronNormService(self._norm_cfg)
        red_a, red_b = EscapementSumService(self._score_cfg), EscapementSumService(self._score_cfg)
        sliced = slicer.slice_candidates(cands, caliber_ref=caliber_ref, cutoff_ts=cutoff)
        norm_all = normalizer.normalize(sliced.candidates, caliber_ref=caliber_ref, epoch=0)
        red_a.absorb_records(caliber_ref, norm_all.records, epoch=0)
        victim = norm_all.records[2]
        v_key = (victim.candidate.caliber_ref, victim.candidate.poise_sku, victim.candidate.bench_seq)
        ret_res = red_a.retract_candidate(caliber_ref, v_key)
        ref_rep = red_b.absorb_records(caliber_ref, [r for r in norm_all.records if r is not victim], epoch=0)
        retraction_match = ret_res.retracted and ret_res.updated_digest == ref_rep.digest

        wal_db = CaliberWalDbService(":memory:")
        accum, gate = PoiseRankAccumService(self._accum_cfg), BeatErrorGateService(self._gate_cfg)
        try:
            accum.stage_micro_batch(caliber_ref, norm_all.records[:6], epoch=0)
            step1 = accum.commit_staged(caliber_ref, epoch=0)
            wal_db.commit_batch(CommitRequest(
                caliber_ref, "replay-b1", 0, sliced.payload_hash, ref_rep.digest,
                [i.to_dict() for i in ref_rep.top_k], step1.weights_float,
            ))
            accum.stage_micro_batch(caliber_ref, norm_all.records[6:10], epoch=1)
            wal_db.rollback_to_epoch(caliber_ref, target_epoch=0)
            wiped = accum.rollback_and_wipe(caliber_ref, target_epoch=0)
            normalizer.fence_epoch(caliber_ref, 0)
            red_a.fence_epoch(caliber_ref, 0)
            gate.fence_policy_epoch(caliber_ref, 0)

            stale_rejected = False
            try:
                accum.stage_micro_batch(caliber_ref, norm_all.records[6:8], epoch=1)
            except StaleEpochError:
                stale_rejected = True

            wal_stale = False
            try:
                wal_db.commit_batch(CommitRequest(caliber_ref, "replay-stale", 1, "dead", "dead", [], {}))
            except EpochConflictError:
                wal_stale = True

            rollback_ok = wiped == 4 and accum.staged_count(caliber_ref) == 0 and gate.policy_epoch(caliber_ref) == 1 and wal_stale
        finally:
            wal_db.close()

        poisoned = list(cands[:12])
        poisoned[0] = BalanceCandidate(caliber_ref, "PS-MAG-001", 777, cutoff - 10.0, 11.5, 280.0, 0.2, 0.1, 52.0, 28800.0, beat_error_ms=3.40)
        gate_rep = gate.evaluate_shards(caliber_ref, slicer.slice_candidates(poisoned, caliber_ref, cutoff).shards, epoch=0)
        quarantine_ok = len(gate_rep.quarantined_shards) >= 1
        passed = parity.all_modes_equal and retraction_match and rollback_ok and stale_rejected and quarantine_ok
        return FaultReplayReport(
            passed, parity.all_modes_equal, retraction_match, rollback_ok, stale_rejected, quarantine_ok,
            {"caliber_ref": caliber_ref, "parity_digest": parity.snapshots[0].digest if parity.snapshots else "", "quarantined_shards": list(gate_rep.quarantined_shards)},
        )

    def run_benchmark(self, items: int = 360, batches: int = 12, caliber_ref: str = "CAL-BENCH") -> BenchmarkReport:
        """Measure streaming throughput, P95 batch latency, and tracemalloc peak KiB."""
        if items < 1 or batches < 1:
            raise ValueError("items and batches must be >= 1")
        per_batch = max(1, items // batches)
        slicer, normalizer = BalanceCandSliceService(self._slice_cfg), IsochronNormService(self._norm_cfg)
        reducer, accum = EscapementSumService(self._score_cfg), PoiseRankAccumService(self._accum_cfg)
        gate = BeatErrorGateService(self._gate_cfg)

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()

        latencies: list[float] = []
        total_processed = 0
        t0 = time.perf_counter()
        for b_idx in range(batches):
            bt0 = time.perf_counter()
            cands = generate_bench_candidates(per_batch, caliber_ref, 2000 + b_idx, 1700000000.0 + b_idx * 5000.0)
            outcome = slicer.slice_candidates(cands, caliber_ref=caliber_ref)
            norm = normalizer.normalize(outcome.candidates, caliber_ref=caliber_ref, epoch=b_idx)
            reducer.readout(reducer.build_partial(caliber_ref, norm.records, accum.current_weights(caliber_ref), b_idx))
            accum.stage_micro_batch(caliber_ref, norm.records, epoch=b_idx)
            accum.commit_staged(caliber_ref, epoch=b_idx)
            gate.evaluate_shards(caliber_ref, outcome.shards, epoch=b_idx)
            total_processed += outcome.stats.accepted
            latencies.append((time.perf_counter() - bt0) * 1000.0)

        elapsed_s = max(time.perf_counter() - t0, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        sorted_lat = sorted(latencies)
        p95_idx = min(len(sorted_lat) - 1, math.ceil(0.95 * len(sorted_lat)) - 1)
        return BenchmarkReport(
            items=total_processed,
            batches=batches,
            elapsed_ms=round(elapsed_s * 1000.0, 3),
            throughput_items_per_sec=round(total_processed / elapsed_s, 2),
            p95_batch_ms=round(sorted_lat[p95_idx], 3),
            peak_memory_kib=round(peak_bytes / 1024.0, 2),
            memory_per_item_bytes=round(peak_bytes / max(total_processed, 1), 2),
        )
