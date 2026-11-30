"""
benchmarks package - Reproducible GPU Benchmarking, Instrumentation and Telemetry.
"""

from benchmarks.crypto_benchmark import (
    CryptoBenchmarkRecord,
    run_crypto_benchmark,
)
from benchmarks.gpu_monitor import (
    GpuMemorySnapshot,
    GpuMonitor,
    GpuUtilizationSnapshot,
)
from benchmarks.metrics import (
    BENCHMARK_CSV_COLUMNS,
    DATASET_TIERS,
    BenchmarkRecord,
    compute_genotype_bytes,
    compute_observations_per_second,
    compute_repetition_statistics,
    compute_variants_per_second,
    identify_dataset_tier,
    read_benchmark_records,
    write_benchmark_records,
)

__all__ = [
    "DATASET_TIERS",
    "BENCHMARK_CSV_COLUMNS",
    "BenchmarkRecord",
    "CryptoBenchmarkRecord",
    "GpuMemorySnapshot",
    "GpuMonitor",
    "GpuUtilizationSnapshot",
    "compute_genotype_bytes",
    "compute_observations_per_second",
    "compute_repetition_statistics",
    "compute_variants_per_second",
    "identify_dataset_tier",
    "read_benchmark_records",
    "run_crypto_benchmark",
    "write_benchmark_records",
]
