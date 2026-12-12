"""Candidate slicing, causal cutoff, masking, and canonical sharding."""

from hairspring_poise_rank.balance_cand_slice.contracts import (
    BalanceCandidate,
    CandidateKey,
    FilteredStats,
    ShardBucket,
    SliceConfig,
    SliceOutcome,
)
from hairspring_poise_rank.balance_cand_slice.service import (
    BalanceCandSliceService,
    canonical_key,
    compute_payload_hash,
)

__all__ = [
    "BalanceCandidate",
    "BalanceCandSliceService",
    "CandidateKey",
    "FilteredStats",
    "ShardBucket",
    "SliceConfig",
    "SliceOutcome",
    "canonical_key",
    "compute_payload_hash",
]
