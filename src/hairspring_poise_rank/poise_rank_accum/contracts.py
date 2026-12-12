"""Contracts for elastic-net micro-batch ranking-weight gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from hairspring_poise_rank.escapement_sum.contracts import DEFAULT_WEIGHTS


class StaleEpochError(RuntimeError):
    """Raised when a staged gradient or commit violates active epoch fencing."""


@dataclass(frozen=True)
class AccumConfig:
    """Elastic-net regularization, bench decay, and gradient clipping config."""

    learning_rate: float = 0.05
    l1_penalty: float = 0.004
    l2_penalty: float = 0.015
    bench_decay: float = 0.96
    grad_norm_clip: float = 2.5
    quantize_decimals: int = 12
    initial_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_WEIGHTS)
    )

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.l1_penalty < 0.0 or self.l2_penalty < 0.0:
            raise ValueError("regularization penalties must be non-negative")
        if not (0.0 < self.bench_decay <= 1.0):
            raise ValueError("bench_decay must be in (0, 1]")
        if self.grad_norm_clip <= 0.0:
            raise ValueError("grad_norm_clip must be positive")


@dataclass
class StagedGradientBuffer:
    """Exact rational gradient staging buffer for micro-batch accumulation."""

    caliber_ref: str
    epoch: int
    sample_count: int = 0
    grad_sums: dict[str, Fraction] = field(default_factory=dict)
    micro_batches_staged: int = 0


@dataclass(frozen=True)
class CommitStepReport:
    """Summary emitted after committing staged gradients to ranking weights."""

    caliber_ref: str
    epoch: int
    next_epoch: int
    samples_consumed: int
    micro_batches_merged: int
    effective_lr: float
    grad_norm_before_clip: float
    clipped: bool
    weights_str: dict[str, str]
    weights_float: dict[str, float]
