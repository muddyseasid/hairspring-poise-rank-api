"""Elastic-net micro-batch gradient accumulator with epoch fencing and atomic wipe."""

from hairspring_poise_rank.poise_rank_accum.contracts import (
    AccumConfig,
    CommitStepReport,
    StagedGradientBuffer,
    StaleEpochError,
)
from hairspring_poise_rank.poise_rank_accum.service import (
    PoiseRankAccumService,
    soft_threshold,
)

__all__ = [
    "AccumConfig",
    "CommitStepReport",
    "PoiseRankAccumService",
    "StagedGradientBuffer",
    "StaleEpochError",
    "soft_threshold",
]
