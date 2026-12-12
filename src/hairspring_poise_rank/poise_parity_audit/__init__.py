"""Six-mode execution parity auditor, fault-replay suite, and O(N) benchmarker."""

from hairspring_poise_rank.poise_parity_audit.contracts import (
    EXECUTION_MODES,
    AssemblyReleaseVerdict,
    BenchmarkReport,
    FaultReplayReport,
    ModeExecutionSnapshot,
    ParityAuditReport,
    ReadonlyRecomputeReport,
)
from hairspring_poise_rank.poise_parity_audit.service import (
    PoiseParityAuditService,
    generate_bench_candidates,
)

__all__ = [
    "AssemblyReleaseVerdict",
    "BenchmarkReport",
    "EXECUTION_MODES",
    "FaultReplayReport",
    "ModeExecutionSnapshot",
    "ParityAuditReport",
    "PoiseParityAuditService",
    "ReadonlyRecomputeReport",
    "generate_bench_candidates",
]
