"""Exact Fraction score & feature reducer with deterministic Top-K ranking."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from typing import Mapping, Sequence

from hairspring_poise_rank.balance_cand_slice.contracts import (
    BalanceCandidate,
    CandidateKey,
)
from hairspring_poise_rank.balance_cand_slice.service import canonical_key
from hairspring_poise_rank.escapement_sum.contracts import (
    RankedPoiseScrew,
    RationalAccumulator,
    ReductionReport,
    RetractionReceipt,
    ScoringConfig,
)
from hairspring_poise_rank.isochron_norm.contracts import (
    FEATURE_NAMES,
    StandardizedCandidate,
)
from hairspring_poise_rank.isochron_norm.service import exact_fraction


def quantize_fraction(value: Fraction, decimals: int = 12) -> str:
    """Convert an exact Fraction to a fixed-precision decimal string."""
    quant = Decimal(10) ** (-decimals)
    with localcontext() as ctx:
        ctx.prec = max(36, decimals + 20)
        dec_val = Decimal(value.numerator) / Decimal(value.denominator)
        quantized = dec_val.quantize(quant, rounding=ROUND_HALF_EVEN)
    if quantized == 0:
        quantized = Decimal(0).quantize(quant)
    return f"{quantized:f}"


class EscapementSumService:
    """Accumulates exact rational poise scores and ranks Top-K pairings."""

    def __init__(self, config: ScoringConfig | None = None) -> None:
        self._config = config or ScoringConfig()
        self._accumulators: dict[str, RationalAccumulator] = {}
        self._item_features: dict[str, dict[CandidateKey, dict[str, Fraction]]] = {}

    @property
    def config(self) -> ScoringConfig:
        """Return active scoring configuration."""
        return self._config

    def _get_or_create(self, caliber_ref: str) -> RationalAccumulator:
        acc = self._accumulators.get(caliber_ref)
        if acc is None:
            acc = RationalAccumulator(
                caliber_ref=caliber_ref,
                feature_sums={name: Fraction(0, 1) for name in FEATURE_NAMES},
            )
            self._accumulators[caliber_ref] = acc
            self._item_features[caliber_ref] = {}
        return acc

    def score_record(
        self,
        record: StandardizedCandidate,
        weights: Mapping[str, float | Fraction] | None = None,
    ) -> Fraction:
        """Compute exact rational linear ranking score for a standardized record."""
        active_weights = weights if weights is not None else self._config.feature_weights
        total = Fraction(0, 1)
        for name in FEATURE_NAMES:
            w_val = exact_fraction(active_weights.get(name, 0.0))
            total += w_val * record.z_features.get(name, Fraction(0, 1))
        # Penalize beat error strictly in exact rational arithmetic
        beat_penalty = exact_fraction(record.candidate.beat_error_ms) * Fraction(3, 10)
        return total - beat_penalty

    def build_partial(
        self,
        caliber_ref: str,
        records: Sequence[StandardizedCandidate],
        weights: Mapping[str, float | Fraction] | None = None,
        epoch: int = 0,
    ) -> RationalAccumulator:
        """Reduce a slice or shard of standardized records into a partial accumulator."""
        partial = RationalAccumulator(
            caliber_ref=caliber_ref,
            feature_sums={name: Fraction(0, 1) for name in FEATURE_NAMES},
        )
        for rec in sorted(records, key=lambda r: canonical_key(r.candidate)):
            key = canonical_key(rec.candidate)
            if key in partial.item_scores:
                continue
            score = self.score_record(rec, weights=weights)
            partial.count += 1
            partial.score_sum += score
            partial.item_scores[key] = score
            partial.item_beat_errors[key] = rec.candidate.beat_error_ms
            partial.item_epochs[key] = epoch
            for name in FEATURE_NAMES:
                partial.feature_sums[name] += rec.z_features.get(name, Fraction(0, 1))
        return partial

    def merge_partials(
        self,
        caliber_ref: str,
        partials: Sequence[RationalAccumulator],
    ) -> RationalAccumulator:
        """Merge multiple partial accumulators associatively and commutatively."""
        merged = RationalAccumulator(
            caliber_ref=caliber_ref,
            feature_sums={name: Fraction(0, 1) for name in FEATURE_NAMES},
        )
        for part in partials:
            if part.caliber_ref != caliber_ref:
                raise ValueError(
                    f"Cannot merge caliber {part.caliber_ref} into {caliber_ref}"
                )
            for key in sorted(part.item_scores.keys()):
                if key in merged.item_scores:
                    continue
                score = part.item_scores[key]
                merged.count += 1
                merged.score_sum += score
                merged.item_scores[key] = score
                merged.item_beat_errors[key] = part.item_beat_errors[key]
                merged.item_epochs[key] = part.item_epochs[key]
            for name in FEATURE_NAMES:
                merged.feature_sums[name] += part.feature_sums.get(name, Fraction(0, 1))
        return merged

    def absorb_records(
        self,
        caliber_ref: str,
        records: Sequence[StandardizedCandidate],
        weights: Mapping[str, float | Fraction] | None = None,
        epoch: int = 0,
    ) -> ReductionReport:
        """Absorb standardized records into the persistent caliber accumulator."""
        acc = self._get_or_create(caliber_ref)
        feat_store = self._item_features[caliber_ref]
        for rec in sorted(records, key=lambda r: canonical_key(r.candidate)):
            key = canonical_key(rec.candidate)
            if key in acc.item_scores:
                continue
            score = self.score_record(rec, weights=weights)
            acc.count += 1
            acc.score_sum += score
            acc.item_scores[key] = score
            acc.item_beat_errors[key] = rec.candidate.beat_error_ms
            acc.item_epochs[key] = epoch
            feat_copy = {name: rec.z_features.get(name, Fraction(0, 1)) for name in FEATURE_NAMES}
            feat_store[key] = feat_copy
            for name in FEATURE_NAMES:
                acc.feature_sums[name] += feat_copy[name]
        return self.readout(acc)

    def retract_candidate(
        self,
        caliber_ref: str,
        key: CandidateKey,
    ) -> RetractionReceipt:
        """Remove a late-retracted poise screw exactly from rational sums."""
        acc = self._get_or_create(caliber_ref)
        feat_store = self._item_features[caliber_ref]
        if key not in acc.item_scores:
            report = self.readout(acc)
            return RetractionReceipt(
                caliber_ref=caliber_ref,
                key=key,
                retracted=False,
                remaining_count=acc.count,
                updated_digest=report.digest,
            )
        old_score = acc.item_scores.pop(key)
        acc.item_beat_errors.pop(key, None)
        acc.item_epochs.pop(key, None)
        acc.score_sum -= old_score
        acc.count -= 1
        old_feats = feat_store.pop(key, {})
        for name in FEATURE_NAMES:
            acc.feature_sums[name] -= old_feats.get(name, Fraction(0, 1))
        report = self.readout(acc)
        return RetractionReceipt(
            caliber_ref=caliber_ref,
            key=key,
            retracted=True,
            remaining_count=acc.count,
            updated_digest=report.digest,
        )

    def fence_epoch(self, caliber_ref: str, target_epoch: int) -> int:
        """Retract all accumulated items belonging to epochs > target_epoch."""
        acc = self._get_or_create(caliber_ref)
        stale_keys = [
            key for key, ep in list(acc.item_epochs.items()) if ep > target_epoch
        ]
        for key in stale_keys:
            self.retract_candidate(caliber_ref, key)
        return len(stale_keys)

    def readout(
        self,
        acc: RationalAccumulator,
        top_k: int | None = None,
    ) -> ReductionReport:
        """Produce deterministic quantized summary and Top-K ranking."""
        limit = top_k if top_k is not None else self._config.top_k
        decimals = self._config.quantize_decimals
        ranked_keys = sorted(
            acc.item_scores.keys(),
            key=lambda k: (-acc.item_scores[k], k[0], k[1], k[2]),
        )
        top_items: list[RankedPoiseScrew] = []
        for idx, key in enumerate(ranked_keys[:limit], start=1):
            score_str = quantize_fraction(acc.item_scores[key], decimals=decimals)
            top_items.append(
                RankedPoiseScrew(
                    rank=idx,
                    caliber_ref=key[0],
                    poise_sku=key[1],
                    bench_seq=key[2],
                    score_str=score_str,
                    score_float=float(score_str),
                    beat_error_ms=acc.item_beat_errors.get(key, 0.0),
                )
            )
        mean_frac = acc.score_sum / acc.count if acc.count > 0 else Fraction(0, 1)
        score_sum_str = quantize_fraction(acc.score_sum, decimals=decimals)
        mean_score_str = quantize_fraction(mean_frac, decimals=decimals)
        feat_str = {
            name: quantize_fraction(acc.feature_sums.get(name, Fraction(0, 1)), decimals=decimals)
            for name in FEATURE_NAMES
        }
        digest_payload = {
            "caliber_ref": acc.caliber_ref,
            "count": acc.count,
            "score_sum": score_sum_str,
            "features": feat_str,
            "top_k": [item.to_dict() for item in top_items],
        }
        digest = hashlib.sha256(
            json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return ReductionReport(
            caliber_ref=acc.caliber_ref,
            active_count=acc.count,
            score_sum_str=score_sum_str,
            mean_score_str=mean_score_str,
            digest=digest,
            top_k=tuple(top_items),
            feature_sums_str=feat_str,
        )

    def current_report(self, caliber_ref: str, top_k: int | None = None) -> ReductionReport:
        """Read out current persistent accumulator report for a caliber."""
        return self.readout(self._get_or_create(caliber_ref), top_k=top_k)

    def reset_caliber(self, caliber_ref: str) -> None:
        """Clear all accumulated rational state for a caliber."""
        self._accumulators.pop(caliber_ref, None)
        self._item_features.pop(caliber_ref, None)

    def export_persistent_standardized(
        self,
        caliber_ref: str,
    ) -> list[StandardizedCandidate]:
        """Reconstruct read-only standardized records for all persisted items.

        Used by read-only recompute audits to replay the production reducer's
        cross-batch history without reaching into private state from outside the
        module. The returned objects are freshly built; the accumulator itself is
        not mutated.
        """
        if caliber_ref not in self._accumulators:
            return []
        feat_store = self._item_features.get(caliber_ref, {})
        acc = self._accumulators[caliber_ref]
        rebuilt: list[StandardizedCandidate] = []
        for key in sorted(acc.item_scores.keys()):
            (ref_caliber, poise_sku, bench_seq) = key
            features = feat_store.get(key, {})
            # The reducer retains z-features but not the raw candidate; a minimal
            # carrier keeps the canonical key and the stored exact features intact.
            carrier = BalanceCandidate(
                caliber_ref=ref_caliber,
                poise_sku=poise_sku,
                bench_seq=bench_seq,
                bench_ts=0.0,
                inertia_mg_mm2=0.0,
                amplitude_deg=0.0,
                rate_delta_s_day=0.0,
                vertical_delta_s_day=0.0,
                lift_angle_deg=1.0,
                beat_freq_vph=28800.0,
                beat_error_ms=acc.item_beat_errors.get(key, 0.0),
            )
            rebuilt.append(
                StandardizedCandidate(
                    candidate=carrier,
                    z_features=dict(features),
                    epoch=acc.item_epochs.get(key, 0),
                )
            )
        return rebuilt
