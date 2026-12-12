"""Beat-error drift detection, overflow-safe weighting, and shard quarantine."""

from hairspring_poise_rank.beat_error_gate.contracts import (
    BeatGateConfig,
    DriftGateReport,
    PolicyEpochError,
    ShardHealth,
)
from hairspring_poise_rank.beat_error_gate.service import (
    BeatErrorGateService,
    safe_normalized_weights,
)

__all__ = [
    "BeatErrorGateService",
    "BeatGateConfig",
    "DriftGateReport",
    "PolicyEpochError",
    "ShardHealth",
    "safe_normalized_weights",
]
