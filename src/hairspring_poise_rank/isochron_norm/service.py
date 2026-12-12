"""Median-of-three anchored offset-invariant feature normalization service."""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Sequence

from hairspring_poise_rank.balance_cand_slice.contracts import BalanceCandidate
from hairspring_poise_rank.balance_cand_slice.service import canonical_key
from hairspring_poise_rank.isochron_norm.contracts import (
    FEATURE_NAMES,
    FeatureMoments,
    NormConfig,
    NormalizationResult,
    StandardizedCandidate,
)

_FIELD_ACCESSORS = {
    "inertia_z": lambda c: c.inertia_mg_mm2,
    "amplitude_z": lambda c: c.amplitude_deg,
    "rate_delta_z": lambda c: c.rate_delta_s_day,
    "vertical_delta_z": lambda c: c.vertical_delta_s_day,
    "lift_angle_z": lambda c: c.lift_angle_deg,
}


def exact_fraction(value: float | int | str | Decimal | Fraction) -> Fraction:
    """Convert numeric input to an exact Fraction without binary float artifacts."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, Decimal):
        return Fraction(value)
    if isinstance(value, str):
        return Fraction(Decimal(value))
    # Use decimal representation of IEEE-754 float (repr gives shortest round-trip decimal)
    return Fraction(Decimal(repr(0.0 if value == 0.0 else float(value))))


def median_of_three_anchor(values: Sequence[Fraction]) -> Fraction:
    """Compute a deterministic median-of-three anchor on sorted values."""
    if not values:
        return Fraction(0, 1)
    ordered = sorted(values)
    first = ordered[0]
    mid = ordered[len(ordered) // 2]
    last = ordered[-1]
    triad = sorted((first, mid, last))
    return triad[1]


def _exact_sqrt_fraction(value: Fraction, precision: int = 28) -> Fraction:
    """Compute high-precision square root of a non-negative Fraction as a Fraction."""
    if value <= 0:
        return Fraction(0, 1)
    with localcontext() as ctx:
        ctx.prec = precision
        dec_val = Decimal(value.numerator) / Decimal(value.denominator)
        root = dec_val.sqrt()
        return Fraction(root)


class IsochronNormService:
    """Standardizes positional isochronism features with offset and zero-var guards."""

    def __init__(self, config: NormConfig | None = None) -> None:
        self._config = config or NormConfig()
        self._epoch_cache: dict[str, dict[int, dict[str, FeatureMoments]]] = {}
        self._active_epochs: dict[str, int] = {}

    @property
    def config(self) -> NormConfig:
        """Return active normalization configuration."""
        return self._config

    def _compute_feature_moments(
        self,
        feature_name: str,
        raw_values: Sequence[Fraction],
    ) -> FeatureMoments:
        count = len(raw_values)
        if count == 0:
            return FeatureMoments(
                feature_name=feature_name,
                count=0,
                anchor=Fraction(0, 1),
                mean_shifted=Fraction(0, 1),
                variance=Fraction(0, 1),
                std_dev=Fraction(0, 1),
                zero_variance=True,
            )

        anchor = median_of_three_anchor(raw_values)
        shifted = [val - anchor for val in raw_values]
        sum_shifted = sum(shifted, Fraction(0, 1))
        mean_shifted = sum_shifted / count
        sq_dev_sum = sum(
            (delta - mean_shifted) * (delta - mean_shifted) for delta in shifted
        )
        variance = sq_dev_sum / count
        floor_frac = exact_fraction(self._config.variance_floor)
        if variance <= floor_frac:
            return FeatureMoments(
                feature_name=feature_name,
                count=count,
                anchor=anchor,
                mean_shifted=mean_shifted,
                variance=Fraction(0, 1),
                std_dev=Fraction(0, 1),
                zero_variance=True,
            )
        std_dev = _exact_sqrt_fraction(variance)
        return FeatureMoments(
            feature_name=feature_name,
            count=count,
            anchor=anchor,
            mean_shifted=mean_shifted,
            variance=variance,
            std_dev=std_dev,
            zero_variance=False,
        )

    def normalize(
        self,
        candidates: Sequence[BalanceCandidate],
        caliber_ref: str,
        epoch: int = 0,
        reference_moments: dict[str, FeatureMoments] | None = None,
    ) -> NormalizationResult:
        """Standardize candidates using median-of-three shifted rational moments."""
        ordered = tuple(sorted(candidates, key=canonical_key))
        if not ordered:
            empty_moments = {
                name: self._compute_feature_moments(name, ()) for name in FEATURE_NAMES
            }
            self._record_epoch_moments(caliber_ref, epoch, empty_moments)
            return NormalizationResult(
                caliber_ref=caliber_ref,
                epoch=epoch,
                is_empty=True,
                records=(),
                moments=empty_moments,
            )

        feature_columns: dict[str, list[Fraction]] = {
            name: [exact_fraction(_FIELD_ACCESSORS[name](cand)) for cand in ordered]
            for name in FEATURE_NAMES
        }
        moments: dict[str, FeatureMoments] = {}
        for name in FEATURE_NAMES:
            if reference_moments is not None and name in reference_moments:
                moments[name] = reference_moments[name]
            else:
                moments[name] = self._compute_feature_moments(name, feature_columns[name])

        quant_scale = Fraction(10**self._config.quantize_decimals, 1)
        standardized_rows: list[StandardizedCandidate] = []
        for idx, cand in enumerate(ordered):
            z_map: dict[str, Fraction] = {}
            for name in FEATURE_NAMES:
                mom = moments[name]
                if mom.zero_variance or mom.std_dev == 0:
                    z_map[name] = Fraction(0, 1)
                else:
                    shifted_val = feature_columns[name][idx] - mom.anchor - mom.mean_shifted
                    raw_z = shifted_val / mom.std_dev
                    rounded_num = round(raw_z * quant_scale)
                    z_map[name] = Fraction(rounded_num, quant_scale.numerator)
            standardized_rows.append(
                StandardizedCandidate(candidate=cand, z_features=z_map, epoch=epoch)
            )

        self._record_epoch_moments(caliber_ref, epoch, moments)
        return NormalizationResult(
            caliber_ref=caliber_ref,
            epoch=epoch,
            is_empty=False,
            records=tuple(standardized_rows),
            moments=moments,
        )

    def _record_epoch_moments(
        self,
        caliber_ref: str,
        epoch: int,
        moments: dict[str, FeatureMoments],
    ) -> None:
        caliber_hist = self._epoch_cache.setdefault(caliber_ref, {})
        caliber_hist[epoch] = dict(moments)
        self._active_epochs[caliber_ref] = epoch

    def get_cached_moments(
        self,
        caliber_ref: str,
        epoch: int | None = None,
    ) -> dict[str, FeatureMoments] | None:
        """Retrieve cached moments for a caliber and epoch if available."""
        caliber_hist = self._epoch_cache.get(caliber_ref)
        if not caliber_hist:
            return None
        target = self._active_epochs.get(caliber_ref, 0) if epoch is None else epoch
        found = caliber_hist.get(target)
        return dict(found) if found is not None else None

    def fence_epoch(self, caliber_ref: str, target_epoch: int) -> int:
        """Discard cached normalization states above target_epoch on rollback."""
        caliber_hist = self._epoch_cache.setdefault(caliber_ref, {})
        stale_epochs = [ep for ep in caliber_hist if ep > target_epoch]
        for ep in stale_epochs:
            del caliber_hist[ep]
        self._active_epochs[caliber_ref] = target_epoch
        return len(stale_epochs)
