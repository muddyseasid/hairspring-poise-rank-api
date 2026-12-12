"""Six-mode execution parity auditor, fault-replay suite, and O(N) benchmarker."""

from hairspring_poise_rank.poise_parity_audit.contracts import (
    EXECUTION_MODES,
    BenchmarkReport,
    FaultReplayReport,
    ModeExecutionSnapshot,
    ParityAuditReport,
)
from hairspring_poise_rank.poise_parity_audit.service import (
    PoiseParityAuditService,
    generate_bench_candidates,
)

__all__ = [
    "BenchmarkReport",
    "EXECUTION_MODES",
    "FaultReplayReport",
    "ModeExecutionSnapshot",
    "ParityAuditReport",
    "PoiseParityAuditService",
    "generate_bench_candidates",
]
