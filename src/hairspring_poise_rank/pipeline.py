"""Top-level orchestration pipeline wiring all seven poise-ranking modules."""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from hairspring_poise_rank.balance_cand_slice.contracts import BalanceCandidate, SliceConfig
from hairspring_poise_rank.balance_cand_slice.service import BalanceCandSliceService
from hairspring_poise_rank.beat_error_gate.contracts import BeatGateConfig
from hairspring_poise_rank.beat_error_gate.service import BeatErrorGateService
from hairspring_poise_rank.caliber_wal_db.contracts import (
    BatchConflictError,
    CommitRequest,
    EpochConflictError,
)
from hairspring_poise_rank.caliber_wal_db.service import CaliberWalDbService
from hairspring_poise_rank.escapement_sum.contracts import ScoringConfig
from hairspring_poise_rank.escapement_sum.service import EscapementSumService
from hairspring_poise_rank.isochron_norm.contracts import NormConfig
from hairspring_poise_rank.isochron_norm.service import IsochronNormService
from hairspring_poise_rank.poise_parity_audit.service import PoiseParityAuditService
from hairspring_poise_rank.poise_parity_audit.contracts import AssemblyReleaseVerdict
from hairspring_poise_rank.poise_rank_accum.contracts import AccumConfig
from hairspring_poise_rank.poise_rank_accum.service import PoiseRankAccumService


@dataclass(frozen=True)
class PipelineConfig:
    """Aggregated configuration for all subpackages and SQLite WAL storage."""

    db_path: str = ":memory:"
    slice_config: SliceConfig = field(default_factory=SliceConfig)
    norm_config: NormConfig = field(default_factory=NormConfig)
    scoring_config: ScoringConfig = field(default_factory=ScoringConfig)
    accum_config: AccumConfig = field(default_factory=AccumConfig)
    gate_config: BeatGateConfig = field(default_factory=BeatGateConfig)


def load_pipeline_config(
    config_path: str | Path | None = None,
    db_path_override: str | None = None,
) -> PipelineConfig:
    """Load pipeline configuration from JSON file with optional DB path override."""
    raw: dict[str, Any] = {}
    if config_path is not None:
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    else:
        default_file = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
        if default_file.exists():
            raw = json.loads(default_file.read_text(encoding="utf-8"))

    svc = raw.get("service", {})
    slc = raw.get("slicing", {})
    nrm = raw.get("normalization", {})
    rnk = raw.get("ranking", {})
    opt = raw.get("optimizer", {})
    gat = raw.get("drift_gate", {})

    db_path = db_path_override or str(svc.get("db_path", ":memory:"))
    weights = rnk.get("feature_weights")
    return PipelineConfig(
        db_path=db_path,
        slice_config=SliceConfig(
            shard_count=int(slc.get("shard_count", 4)),
            min_amplitude_deg=float(slc.get("min_amplitude_deg", 180.0)),
            max_amplitude_deg=float(slc.get("max_amplitude_deg", 330.0)),
            min_beat_freq_vph=float(slc.get("min_beat_freq_vph", 14400.0)),
            max_beat_freq_vph=float(slc.get("max_beat_freq_vph", 72000.0)),
            padding_sku_prefix=str(slc.get("padding_sku_prefix", "PAD_")),
        ),
        norm_config=NormConfig(
            variance_floor=float(nrm.get("variance_floor", 1e-12)),
            quantize_decimals=int(nrm.get("quantize_decimals", 12)),
        ),
        scoring_config=ScoringConfig(
            top_k=int(rnk.get("top_k", 5)),
            quantize_decimals=int(nrm.get("quantize_decimals", 12)),
            feature_weights=dict(weights) if isinstance(weights, dict) else ScoringConfig().feature_weights,
        ),
        accum_config=AccumConfig(
            learning_rate=float(opt.get("learning_rate", 0.05)),
            l1_penalty=float(opt.get("l1_penalty", 0.004)),
            l2_penalty=float(opt.get("l2_penalty", 0.015)),
            bench_decay=float(opt.get("bench_decay", 0.96)),
            grad_norm_clip=float(opt.get("grad_norm_clip", 2.5)),
            quantize_decimals=int(nrm.get("quantize_decimals", 12)),
            initial_weights=dict(weights) if isinstance(weights, dict) else AccumConfig().initial_weights,
        ),
        gate_config=BeatGateConfig(
            max_beat_error_ms=float(gat.get("max_beat_error_ms", 0.85)),
            quarantine_sigma=float(gat.get("quarantine_sigma", 3.0)),
            drift_alert_threshold=float(gat.get("drift_alert_threshold", 0.35)),
            temperature=float(gat.get("temperature", 1.0)),
        ),
    )


class HairspringPoisePipeline:
    """End-to-end poise-screw recommendation, optimization, and WAL ledger facade."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._config = config or PipelineConfig()
        # The in-memory domain services are not independently synchronized; this
        # lock serializes write-path orchestration so concurrent tuning requests
        # cannot advance in-memory weights/epochs out of step with the WAL ledger
        # (which already serializes itself under BEGIN IMMEDIATE).
        self._write_lock = threading.RLock()
        self.slicer = BalanceCandSliceService(self._config.slice_config)
        self.normalizer = IsochronNormService(self._config.norm_config)
        self.reducer = EscapementSumService(self._config.scoring_config)
        self.accumulator = PoiseRankAccumService(self._config.accum_config)
        self.gate = BeatErrorGateService(self._config.gate_config)
        self.ledger = CaliberWalDbService(self._config.db_path)
        self.auditor = PoiseParityAuditService(
            slice_config=self._config.slice_config,
            norm_config=self._config.norm_config,
            scoring_config=self._config.scoring_config,
            accum_config=self._config.accum_config,
            gate_config=self._config.gate_config,
        )

    def close(self) -> None:
        """Close SQLite ledger resources."""
        self.ledger.close()

    def health_status(self) -> dict[str, Any]:
        """Return service liveness and SQLite WAL journal status."""
        return {
            "status": "ok",
            "service": "hairspring_poise_rank",
            "journal_mode": self.ledger.journal_mode,
        }

    def recommend_batch(
        self,
        raw_candidates: Iterable[BalanceCandidate | Mapping[str, Any]],
        caliber_ref: str = "CAL-3235",
        batch_key: str | None = None,
        expected_epoch: int | None = None,
        cutoff_ts: float | None = None,
        micro_batch_size: int = 4,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Slice, normalize, score, gate, accumulate gradients, and commit to WAL."""
        with self._write_lock:
            return self._recommend_batch_locked(
                raw_candidates,
                caliber_ref=caliber_ref,
                batch_key=batch_key,
                expected_epoch=expected_epoch,
                cutoff_ts=cutoff_ts,
                micro_batch_size=micro_batch_size,
                top_k=top_k,
            )

    def _recommend_batch_locked(
        self,
        raw_candidates: Iterable[BalanceCandidate | Mapping[str, Any]],
        caliber_ref: str = "CAL-3235",
        batch_key: str | None = None,
        expected_epoch: int | None = None,
        cutoff_ts: float | None = None,
        micro_batch_size: int = 4,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Write-path implementation; caller must hold ``_write_lock``."""
        b_key = batch_key or f"batch-{uuid.uuid4().hex[:12]}"
        sliced = self.slicer.slice_candidates(
            raw_candidates,
            caliber_ref=caliber_ref,
            cutoff_ts=cutoff_ts,
        )
        existing = self.ledger.lookup_batch(caliber_ref, b_key)
        if existing is not None:
            if existing.payload_hash == sliced.payload_hash:
                return {
                    "caliber_ref": caliber_ref,
                    "batch_key": b_key,
                    "idempotent_replay": True,
                    "epoch": existing.epoch,
                    "digest": existing.digest,
                    "top_k": existing.top_k,
                    "weights": existing.weights,
                    "commit": existing.to_dict(),
                }
            raise BatchConflictError(
                f"Batch key {b_key!r} already committed with different payload"
            )

        epoch_state = self.ledger.get_epoch_state(caliber_ref)
        active_ep = epoch_state.current_epoch
        if expected_epoch is not None and expected_epoch != active_ep:
            raise EpochConflictError(
                f"Expected epoch {expected_epoch} != active {active_ep} for {caliber_ref}"
            )

        norm_res = self.normalizer.normalize(
            sliced.candidates,
            caliber_ref=caliber_ref,
            epoch=active_ep,
        )
        cur_weights = self.accumulator.current_weights(caliber_ref)
        red_report = self.reducer.absorb_records(
            caliber_ref,
            norm_res.records,
            weights=cur_weights,
            epoch=active_ep + 1,
        )
        gate_report = self.gate.evaluate_shards(
            caliber_ref,
            sliced.shards,
            epoch=active_ep + 1,
            policy_epoch=epoch_state.policy_epoch,
        )

        # Stage micro-batches identically to full-batch commit
        chunks = [
            norm_res.records[i : i + max(1, micro_batch_size)]
            for i in range(0, len(norm_res.records), max(1, micro_batch_size))
        ]
        for chunk in chunks:
            self.accumulator.stage_micro_batch(caliber_ref, chunk, epoch=active_ep)
        step_report = self.accumulator.commit_staged(caliber_ref, epoch=active_ep)

        final_top_k = [
            item.to_dict()
            for item in self.reducer.current_report(caliber_ref, top_k=top_k).top_k
        ]
        commit = self.ledger.commit_batch(
            CommitRequest(
                caliber_ref=caliber_ref,
                batch_key=b_key,
                expected_epoch=active_ep,
                payload_hash=sliced.payload_hash,
                digest=red_report.digest,
                top_k=final_top_k,
                weights=step_report.weights_float,
            )
        )
        return {
            "caliber_ref": caliber_ref,
            "batch_key": b_key,
            "idempotent_replay": False,
            "epoch": commit.epoch,
            "policy_epoch": epoch_state.policy_epoch,
            "accepted": sliced.stats.accepted,
            "dropped": {
                "future": sliced.stats.dropped_future,
                "padding": sliced.stats.dropped_padding,
                "rejected": sliced.stats.dropped_rejected,
                "non_finite": sliced.stats.dropped_non_finite,
            },
            "digest": red_report.digest,
            "score_sum_str": red_report.score_sum_str,
            "top_k": final_top_k,
            "weights": step_report.weights_float,
            "drift_gate": gate_report.to_dict(),
            "commit": commit.to_dict(),
        }

    def retract_screw(
        self,
        caliber_ref: str,
        batch_key: str,
        poise_sku: str,
        bench_seq: int,
        reason: str = "late_bench_recalibration",
    ) -> dict[str, Any]:
        """Retract a late poise-screw contribution from reducer and WAL ledger."""
        with self._write_lock:
            return self._retract_screw_locked(
                caliber_ref,
                batch_key,
                poise_sku,
                bench_seq,
                reason=reason,
            )

    def _retract_screw_locked(
        self,
        caliber_ref: str,
        batch_key: str,
        poise_sku: str,
        bench_seq: int,
        reason: str = "late_bench_recalibration",
    ) -> dict[str, Any]:
        """Retraction implementation; caller must hold ``_write_lock``."""
        receipt = self.reducer.retract_candidate(
            caliber_ref,
            (caliber_ref, poise_sku, bench_seq),
        )
        record = self.ledger.record_retraction(
            caliber_ref=caliber_ref,
            batch_key=batch_key,
            poise_sku=poise_sku,
            bench_seq=bench_seq,
            reason=reason,
        )
        return {
            "retracted": receipt.retracted,
            "remaining_count": receipt.remaining_count,
            "updated_digest": receipt.updated_digest,
            "ledger_record": record.to_dict(),
        }

    def rollback_caliber(self, caliber_ref: str, target_epoch: int) -> dict[str, Any]:
        """Roll back WAL ledger and atomically fence all downstream module state."""
        with self._write_lock:
            return self._rollback_caliber_locked(caliber_ref, target_epoch)

    def _rollback_caliber_locked(self, caliber_ref: str, target_epoch: int) -> dict[str, Any]:
        """Rollback implementation; caller must hold ``_write_lock``."""
        receipt = self.ledger.rollback_to_epoch(caliber_ref, target_epoch)
        norm_cleared = self.normalizer.fence_epoch(caliber_ref, target_epoch)
        red_retracted = self.reducer.fence_epoch(caliber_ref, target_epoch)
        wiped_staged = self.accumulator.rollback_and_wipe(caliber_ref, target_epoch)
        gate_cleared = self.gate.fence_policy_epoch(
            caliber_ref,
            target_epoch,
            new_policy_epoch=receipt.new_policy_epoch,
        )
        return {
            "caliber_ref": caliber_ref,
            "previous_epoch": receipt.previous_epoch,
            "target_epoch": receipt.target_epoch,
            "new_policy_epoch": receipt.new_policy_epoch,
            "rolled_back_commits": receipt.rolled_back_commits,
            "fenced": {
                "isochron_norm_epochs_cleared": norm_cleared,
                "escapement_sum_items_retracted": red_retracted,
                "poise_rank_accum_staged_wiped": wiped_staged,
                "beat_error_gate_baselines_cleared": gate_cleared,
            },
            "weights": self.accumulator.current_weights_float(caliber_ref),
        }

    def inspect_ledger(self, caliber_ref: str) -> dict[str, Any]:
        """Return active epoch state, commits, retractions, and live weights."""
        snap = self.ledger.snapshot(caliber_ref)
        return {
            "epoch_state": snap.epoch_state.to_dict(),
            "active_weights": self.accumulator.current_weights_float(caliber_ref),
            "staged_samples": self.accumulator.staged_count(caliber_ref),
            "commits": [c.to_dict() for c in snap.commits],
            "retractions": [r.to_dict() for r in snap.retractions],
        }

    def run_parity_audit(
        self,
        raw_candidates: Iterable[BalanceCandidate | Mapping[str, Any]],
        caliber_ref: str = "CAL-3235",
        cutoff_ts: float | None = None,
    ) -> dict[str, Any]:
        """Run six-mode equivalence audit over provided candidate records.

        The audit is anchored at the in-use production weights so an "all equal"
        verdict actually reflects the live recommendation engine. It executes on
        throwaway services: the ledger, accumulator, reducer, normalizer, and gate
        are neither read-mutated nor advanced, so auditing never changes the books.
        """
        parsed = [self.slicer.parse_candidate(item) for item in raw_candidates]
        live_weights = self.accumulator.current_weights_float(caliber_ref)
        report = self.auditor.audit_six_modes(
            parsed,
            caliber_ref=caliber_ref,
            cutoff_ts=cutoff_ts,
            weight_baseline=live_weights,
        )
        return report.to_dict()

    def recompute_readonly(
        self,
        raw_candidates: Iterable[BalanceCandidate | Mapping[str, Any]],
        caliber_ref: str = "CAL-3235",
        cutoff_ts: float | None = None,
        micro_batch_size: int = 4,
        top_k: int | None = None,
        include_persistent_history: bool = True,
    ) -> dict[str, Any]:
        """Recompute Top-K and weights from in-use weights without touching the ledger.

        Streaming micro-batches and a single full batch must return identical
        rankings, digests, and updated weights; the authoritative ledger and live
        weights are never mutated, so this is safe to run during a live shift.
        With ``include_persistent_history`` the production reducer's already
        committed items are replayed first so the readout matches the persistent
        cross-batch accumulator used by the official recommendation.
        """
        parsed = [self.slicer.parse_candidate(item) for item in raw_candidates]
        live_weights = self.accumulator.current_weights_float(caliber_ref)
        active_epoch = self.accumulator.active_epoch(caliber_ref)
        prior = (
            self.reducer.export_persistent_standardized(caliber_ref)
            if include_persistent_history
            else []
        )
        report = self.auditor.recompute_readonly(
            parsed,
            live_weights=live_weights,
            caliber_ref=caliber_ref,
            cutoff_ts=cutoff_ts,
            micro_batch_size=micro_batch_size,
            top_k=top_k,
            active_epoch=active_epoch,
            prior_records=prior,
        )
        return report.to_dict()

    def rule_on_assembly_release(
        self,
        caliber_ref: str,
        batch_key: str,
    ) -> dict[str, Any]:
        """Rule whether a historical commit receipt may still gate assembly release.

        The ledger is only read, never written. A receipt is release-eligible while
        it is the committed, non-rolled-back head of the caliber and its stored
        weights still equal the in-use weights. After any weight update or rollback
        the receipt stays valid for read-only traceability but is fenced from
        assembly release until a fresh recompute and commit replace it.
        """
        record = self.ledger.lookup_batch(caliber_ref, batch_key)
        epoch_state = self.ledger.get_epoch_state(caliber_ref)
        live_weights = self.accumulator.current_weights_float(caliber_ref)
        traceability_uses = (
            "ledger_lookup",
            "readonly_parity_audit",
            "readonly_recompute",
            "retraction_traceability",
        )

        if record is None:
            verdict = AssemblyReleaseVerdict(
                caliber_ref=caliber_ref,
                batch_key=batch_key,
                commit_found=False,
                commit_status="unknown",
                commit_epoch=None,
                current_epoch=epoch_state.current_epoch,
                policy_epoch=epoch_state.policy_epoch,
                weights_match=False,
                release_allowed=False,
                allowed_uses=traceability_uses,
                denied_reason="receipt_not_found_in_ledger",
            )
            return verdict.to_dict()

        is_head = record.epoch == epoch_state.current_epoch
        is_committed = record.status == "committed"
        weights_match = dict(record.weights) == dict(live_weights)

        if not is_committed:
            denied = f"commit_status_{record.status}"
        elif not is_head:
            denied = (
                f"stale_epoch_receipt_epoch_{record.epoch}_behind_current_"
                f"{epoch_state.current_epoch}"
            )
        elif not weights_match:
            denied = "in_use_weights_advanced_past_receipt"
        else:
            denied = None

        release_allowed = is_committed and is_head and weights_match
        allowed = traceability_uses + (("assembly_release",) if release_allowed else ())
        verdict = AssemblyReleaseVerdict(
            caliber_ref=caliber_ref,
            batch_key=batch_key,
            commit_found=True,
            commit_status=record.status,
            commit_epoch=record.epoch,
            current_epoch=epoch_state.current_epoch,
            policy_epoch=epoch_state.policy_epoch,
            weights_match=weights_match,
            release_allowed=release_allowed,
            allowed_uses=allowed,
            denied_reason=denied,
        )
        return verdict.to_dict()
