"""Contracts for six-mode parity auditing, fault replay, and benchmarking."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

EXECUTION_MODES: tuple[str, ...] = (
    "single",
    "micro",
    "full",
    "shuffled",
    "sharded",
    "padded",
)


@dataclass(frozen=True)
class ModeExecutionSnapshot:
    """Deterministic output fingerprint captured for one execution layout."""

    mode: str
    accepted_count: int
    digest: str
    score_sum_str: str
    top_k_skus: tuple[str, ...]
    top_k_scores: tuple[str, ...]
    weights_str: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["top_k_skus"] = list(self.top_k_skus)
        data["top_k_scores"] = list(self.top_k_scores)
        return data


@dataclass(frozen=True)
class ParityAuditReport:
    """Comparison summary across single, micro, full, shuffled, sharded, and padded."""

    caliber_ref: str
    all_modes_equal: bool
    baseline_mode: str
    mismatches: tuple[str, ...] = field(default_factory=tuple)
    snapshots: tuple[ModeExecutionSnapshot, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "caliber_ref": self.caliber_ref,
            "all_modes_equal": self.all_modes_equal,
            "baseline_mode": self.baseline_mode,
            "mismatches": list(self.mismatches),
            "snapshots": [s.to_dict() for s in self.snapshots],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """End-to-end verification of parity, retraction exactness, and rollback fencing."""

    passed: bool
    six_mode_parity: bool
    retraction_exact_match: bool
    rollback_fencing_verified: bool
    stale_epoch_rejected: bool
    quarantine_verified: bool
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, latency, and tracemalloc peak memory metrics."""

    items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    memory_per_item_bytes: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
