"""Elastic-net micro-batch gradient accumulation service with rollback fencing."""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Mapping, Sequence

from hairspring_poise_rank.escapement_sum.service import quantize_fraction
from hairspring_poise_rank.isochron_norm.contracts import (
    FEATURE_NAMES,
    StandardizedCandidate,
)
from hairspring_poise_rank.isochron_norm.service import exact_fraction
from hairspring_poise_rank.poise_rank_accum.contracts import (
    AccumConfig,
    CommitStepReport,
    StagedGradientBuffer,
    StaleEpochError,
)


def soft_threshold(value: Fraction, threshold: Fraction) -> Fraction:
    """Apply proximal L1 soft-thresholding in exact rational arithmetic."""
    if threshold <= 0:
        return value
    if value > threshold:
        return value - threshold
    if value < -threshold:
        return value + threshold
    return Fraction(0, 1)


def _exact_l2_norm(vector: Mapping[str, Fraction], precision: int = 28) -> Fraction:
    """Compute high-precision Euclidean norm of a rational feature gradient vector."""
    sq_sum = sum((v * v for v in vector.values()), Fraction(0, 1))
    if sq_sum <= 0:
        return Fraction(0, 1)
    with localcontext() as ctx:
        ctx.prec = precision
        dec_sq = Decimal(sq_sum.numerator) / Decimal(sq_sum.denominator)
        return Fraction(dec_sq.sqrt())


class PoiseRankAccumService:
    """Accumulates micro-batch gradients identically to full-batch execution."""

    def __init__(self, config: AccumConfig | None = None) -> None:
        self._config = config or AccumConfig()
        self._weights: dict[str, dict[str, Fraction]] = {}
        self._active_epochs: dict[str, int] = {}
        self._staged: dict[str, StagedGradientBuffer] = {}
        self._weight_history: dict[str, dict[int, dict[str, Fraction]]] = {}

    @property
    def config(self) -> AccumConfig:
        """Return active optimizer configuration."""
        return self._config

    def _ensure_caliber(self, caliber_ref: str) -> None:
        if caliber_ref not in self._weights:
            init_w = {
                name: exact_fraction(self._config.initial_weights.get(name, 0.0))
                for name in FEATURE_NAMES
            }
            self._weights[caliber_ref] = dict(init_w)
            self._active_epochs[caliber_ref] = 0
            self._weight_history[caliber_ref] = {0: dict(init_w)}
            self._staged[caliber_ref] = self._new_buffer(caliber_ref, 0)

    def _new_buffer(self, caliber_ref: str, epoch: int) -> StagedGradientBuffer:
        return StagedGradientBuffer(
            caliber_ref=caliber_ref,
            epoch=epoch,
            sample_count=0,
            grad_sums={name: Fraction(0, 1) for name in FEATURE_NAMES},
            micro_batches_staged=0,
        )

    def active_epoch(self, caliber_ref: str) -> int:
        """Return current fenced epoch for the caliber."""
        self._ensure_caliber(caliber_ref)
        return self._active_epochs[caliber_ref]

    def current_weights(self, caliber_ref: str) -> dict[str, Fraction]:
        """Return exact rational ranking weights for the caliber."""
        self._ensure_caliber(caliber_ref)
        return dict(self._weights[caliber_ref])

    def current_weights_float(self, caliber_ref: str) -> dict[str, float]:
        """Return quantized float ranking weights for readout."""
        weights = self.current_weights(caliber_ref)
        dec = self._config.quantize_decimals
        return {name: float(quantize_fraction(val, dec)) for name, val in weights.items()}

    def staged_count(self, caliber_ref: str) -> int:
        """Return number of samples currently staged in micro-batch buffer."""
        self._ensure_caliber(caliber_ref)
        return self._staged[caliber_ref].sample_count

    def stage_micro_batch(
        self,
        caliber_ref: str,
        records: Sequence[StandardizedCandidate],
        epoch: int,
    ) -> int:
        """Stage exact rational pointwise ranking gradients for a micro-batch."""
        self._ensure_caliber(caliber_ref)
        current_ep = self._active_epochs[caliber_ref]
        if epoch != current_ep:
            raise StaleEpochError(
                f"Stale epoch {epoch} for caliber {caliber_ref}; active epoch is {current_ep}"
            )
        buf = self._staged[caliber_ref]
        if buf.epoch != current_ep:
            buf = self._new_buffer(caliber_ref, current_ep)
            self._staged[caliber_ref] = buf

        weights = self._weights[caliber_ref]
        added = 0
        for rec in records:
            pred = Fraction(0, 1)
            for name in FEATURE_NAMES:
                pred += weights[name] * rec.z_features.get(name, Fraction(0, 1))
            beat_penalty = exact_fraction(rec.candidate.beat_error_ms) * Fraction(3, 10)
            residual = (pred - beat_penalty) - exact_fraction(rec.candidate.target_quality)
            for name in FEATURE_NAMES:
                buf.grad_sums[name] += residual * rec.z_features.get(name, Fraction(0, 1))
            added += 1

        buf.sample_count += added
        if added > 0:
            buf.micro_batches_staged += 1
        return buf.sample_count

    def commit_staged(
        self,
        caliber_ref: str,
        epoch: int,
    ) -> CommitStepReport:
        """Apply elastic-net update, bench decay, and norm clipping to staged gradients."""
        self._ensure_caliber(caliber_ref)
        current_ep = self._active_epochs[caliber_ref]
        if epoch != current_ep:
            raise StaleEpochError(
                f"Cannot commit epoch {epoch} for caliber {caliber_ref}; active is {current_ep}"
            )
        buf = self._staged[caliber_ref]
        weights = self._weights[caliber_ref]
        dec = self._config.quantize_decimals
        decay_frac = exact_fraction(self._config.bench_decay) ** current_ep
        eff_lr = exact_fraction(self._config.learning_rate) * decay_frac
        l2_frac = exact_fraction(self._config.l2_penalty)
        l1_thresh = eff_lr * exact_fraction(self._config.l1_penalty)
        clip_limit = exact_fraction(self._config.grad_norm_clip)

        if buf.sample_count == 0:
            next_ep = current_ep + 1
            self._active_epochs[caliber_ref] = next_ep
            self._weight_history[caliber_ref][next_ep] = dict(weights)
            self._staged[caliber_ref] = self._new_buffer(caliber_ref, next_ep)
            w_str = {k: quantize_fraction(v, dec) for k, v in weights.items()}
            return CommitStepReport(
                caliber_ref=caliber_ref,
                epoch=current_ep,
                next_epoch=next_ep,
                samples_consumed=0,
                micro_batches_merged=0,
                effective_lr=float(eff_lr),
                grad_norm_before_clip=0.0,
                clipped=False,
                weights_str=w_str,
                weights_float={k: float(v) for k, v in w_str.items()},
            )

        mean_grads = {
            name: (buf.grad_sums[name] / buf.sample_count) + l2_frac * weights[name]
            for name in FEATURE_NAMES
        }
        grad_norm = _exact_l2_norm(mean_grads)
        clipped = grad_norm > clip_limit
        scale = (clip_limit / grad_norm) if clipped else Fraction(1, 1)

        quant_scale = Fraction(10**dec, 1)
        updated: dict[str, Fraction] = {}
        for name in FEATURE_NAMES:
            step_val = weights[name] - eff_lr * (mean_grads[name] * scale)
            prox_val = soft_threshold(step_val, l1_thresh)
            rounded = round(prox_val * quant_scale)
            updated[name] = Fraction(rounded, quant_scale.numerator)

        next_ep = current_ep + 1
        samples_used = buf.sample_count
        micro_merged = buf.micro_batches_staged
        self._weights[caliber_ref] = updated
        self._active_epochs[caliber_ref] = next_ep
        self._weight_history[caliber_ref][next_ep] = dict(updated)
        self._staged[caliber_ref] = self._new_buffer(caliber_ref, next_ep)

        w_str = {k: quantize_fraction(v, dec) for k, v in updated.items()}
        return CommitStepReport(
            caliber_ref=caliber_ref,
            epoch=current_ep,
            next_epoch=next_ep,
            samples_consumed=samples_used,
            micro_batches_merged=micro_merged,
            effective_lr=float(eff_lr),
            grad_norm_before_clip=float(grad_norm),
            clipped=clipped,
            weights_str=w_str,
            weights_float={k: float(v) for k, v in w_str.items()},
        )

    def rollback_and_wipe(self, caliber_ref: str, target_epoch: int) -> int:
        """Atomically wipe staged buffers, restore weights, and fence epoch."""
        self._ensure_caliber(caliber_ref)
        if target_epoch < 0:
            raise ValueError("target_epoch must be non-negative")
        history = self._weight_history[caliber_ref]
        wiped_samples = self._staged[caliber_ref].sample_count
        for ep in [e for e in history if e > target_epoch]:
            del history[ep]
        if target_epoch in history:
            self._weights[caliber_ref] = dict(history[target_epoch])
        else:
            fallback_ep = max((e for e in history if e <= target_epoch), default=0)
            self._weights[caliber_ref] = dict(history[fallback_ep])
            history[target_epoch] = dict(self._weights[caliber_ref])
        self._active_epochs[caliber_ref] = target_epoch
        self._staged[caliber_ref] = self._new_buffer(caliber_ref, target_epoch)
        return wiped_samples
