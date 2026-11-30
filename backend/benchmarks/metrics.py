"""
benchmarks/metrics.py - Standard Performance Metrics, Workload Accounting & Result Schemas.

Defines:
  1. Workload sizing & tier identification (10 MB to 1 GB)
  2. Variant and genotype observation throughput calculations (wall-clock vs GPU-kernel)
  3. Repetition statistics aggregation (mean, median, std, min, max, p95)
  4. Standard tabular CSV schema for benchmark runs (results/benchmark_results.csv)
  5. Correctness and gating flags (execution_status, validation_status, benchmark_accepted)
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


# Canonical dataset tier definitions (bytes = M * N * 4 for float32 dosages)
DATASET_TIERS: Dict[str, Dict[str, Any]] = {
    "10mb": {
        "target_bytes": 10_000_000,
        "sample_count": 2048,
        "target_variants": 1221,
        "description": "Tier 1: 10 MB Baseline (~1,221 variants, 2,048 samples)",
    },
    "100mb": {
        "target_bytes": 100_000_000,
        "sample_count": 2048,
        "target_variants": 12207,
        "description": "Tier 2: 100 MB Workload (~12,207 variants, 2,048 samples)",
    },
    "250mb": {
        "target_bytes": 250_000_000,
        "sample_count": 2048,
        "target_variants": 30517,
        "description": "Tier 3: 250 MB Workload (~30,517 variants, 2,048 samples)",
    },
    "1gb": {
        "target_bytes": 1_000_000_000,
        "sample_count": 2048,
        "target_variants": 122070,
        "description": "Tier 4: 1,000 MB (1 GB) Large Workload (~122,070 variants, 2,048 samples)",
    },
}


def identify_dataset_tier(genotype_bytes: int, sample_count: int = 2048) -> str:
    """
    Identifies the approved benchmark workload tier matching raw genotype bytes within 5% tolerance.

    Args:
        genotype_bytes: Total uncompressed float32 genotype size (M * N * 4).
        sample_count: Sample dimension N.

    Returns:
        Tier identifier ("10mb", "100mb", "250mb", "1gb", or "custom").
    """
    if genotype_bytes <= 0:
        return "custom"

    for tier_name, tier_info in DATASET_TIERS.items():
        target = tier_info["target_bytes"]
        # Allow +/- 5% tolerance
        if abs(genotype_bytes - target) / target <= 0.05:
            return tier_name

    return "custom"


def compute_genotype_bytes(num_variants: int, num_samples: int) -> int:
    """Calculates exact uncompressed float32 dosage bytes: M * N * 4."""
    if num_variants < 0 or num_samples < 0:
        raise ValueError(f"Invalid dimensions: variants={num_variants}, samples={num_samples}")
    return num_variants * num_samples * 4


def compute_variants_per_second(analyzed_variants: int, elapsed_seconds: float) -> float:
    """
    Calculates variant processing rate: analyzed_variants / elapsed_seconds.

    Returns 0.0 if elapsed_seconds <= 0 or non-finite.
    """
    if elapsed_seconds <= 0.0 or not math.isfinite(elapsed_seconds) or analyzed_variants <= 0:
        return 0.0
    return float(analyzed_variants) / elapsed_seconds


def compute_observations_per_second(
    analyzed_variants: int,
    sample_count: int,
    elapsed_seconds: float,
) -> float:
    """
    Calculates genotype observation rate: (analyzed_variants * sample_count) / elapsed_seconds.

    Returns 0.0 if elapsed_seconds <= 0 or non-finite.
    """
    if (
        elapsed_seconds <= 0.0
        or not math.isfinite(elapsed_seconds)
        or analyzed_variants <= 0
        or sample_count <= 0
    ):
        return 0.0
    total_observations = float(analyzed_variants) * float(sample_count)
    return total_observations / elapsed_seconds


def compute_repetition_statistics(values: Sequence[float]) -> Dict[str, Optional[float]]:
    """
    Computes summary statistics across measured repetitions (excluding warmups).

    Returns:
        Dictionary with count, mean, median, std, min, max, and p95 (if count >= 5).
    """
    valid = [v for v in values if v is not None and math.isfinite(v)]
    n = len(valid)
    if n == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "p95": None,
        }

    s_sorted = sorted(valid)
    mean_val = sum(valid) / n

    if n % 2 == 1:
        median_val = s_sorted[n // 2]
    else:
        median_val = (s_sorted[n // 2 - 1] + s_sorted[n // 2]) / 2.0

    if n > 1:
        var_val = sum((x - mean_val) ** 2 for x in valid) / (n - 1)
        std_val = math.sqrt(var_val)
    else:
        std_val = 0.0

    min_val = s_sorted[0]
    max_val = s_sorted[-1]

    # p95 requires sufficient sample size (e.g. at least 5 points, preferably >= 20)
    p95_val = None
    if n >= 5:
        # Nearest-rank method for p95
        rank = math.ceil(0.95 * n) - 1
        p95_val = s_sorted[min(rank, n - 1)]

    return {
        "count": n,
        "mean": mean_val,
        "median": median_val,
        "std": std_val,
        "min": min_val,
        "max": max_val,
        "p95": p95_val,
    }


BENCHMARK_CSV_COLUMNS: List[str] = [
    "timestamp_utc",
    "run_id",
    "repetition_index",
    "is_warmup",
    "dataset_tier",
    "dataset_id",
    "model",
    "sample_count",
    "covariate_count",
    "original_variants",
    "analyzed_variants",
    "genotype_bytes",
    "analyzed_genotype_bytes",
    "chunk_size",
    "gpu_name",
    "cuda_runtime_version",
    "total_wall_ms",
    "initialization_wall_ms",
    "gpu_precomputation_ms",
    "gpu_regression_ms",
    "h2d_ms",
    "d2h_ms",
    "observed_peak_vram_bytes",
    "vram_measurement_scope",
    "gpu_utilization_mean_pct",
    "variants_per_sec_wall",
    "variants_per_sec_kernel",
    "observations_per_sec_wall",
    "observations_per_sec_kernel",
    "successful_variants",
    "failed_variants",
    "validation_status",
    "benchmark_status",
    "benchmark_accepted",
    "metrics_file",
    "log_file",
]


@dataclass
class BenchmarkRecord:
    """Individual benchmark repetition record matching results/benchmark_results.csv schema."""

    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    run_id: str = ""
    repetition_index: int = 0
    is_warmup: bool = False
    dataset_tier: str = "custom"
    dataset_id: str = "unknown"
    model: str = "linear"  # "linear" or "logistic"
    sample_count: int = 0
    covariate_count: int = 0
    original_variants: int = 0
    analyzed_variants: int = 0
    genotype_bytes: int = 0
    analyzed_genotype_bytes: int = 0
    chunk_size: int = 0
    gpu_name: str = "Unknown"
    cuda_runtime_version: str = "Unknown"
    total_wall_ms: float = 0.0
    initialization_wall_ms: Optional[float] = None
    gpu_precomputation_ms: Optional[float] = None
    gpu_regression_ms: Optional[float] = None
    h2d_ms: Optional[float] = None
    d2h_ms: Optional[float] = None
    observed_peak_vram_bytes: Optional[int] = None
    vram_measurement_scope: str = "none"  # "process_specific", "device_wide", or "none"
    gpu_utilization_mean_pct: Optional[float] = None
    variants_per_sec_wall: float = 0.0
    variants_per_sec_kernel: Optional[float] = None
    observations_per_sec_wall: float = 0.0
    observations_per_sec_kernel: Optional[float] = None
    successful_variants: int = 0
    failed_variants: int = 0
    validation_status: str = "UNVALIDATED"  # "VALIDATED", "UNVALIDATED", "FAILED"
    benchmark_status: str = "COMPLETED"  # "COMPLETED", "FAILED", "WARMUP", "SKIPPED"
    benchmark_accepted: bool = False
    metrics_file: str = ""
    log_file: str = ""

    def to_csv_row(self) -> Dict[str, str]:
        """Formats the record into a string dictionary matching BENCHMARK_CSV_COLUMNS."""
        row: Dict[str, str] = {}
        for col in BENCHMARK_CSV_COLUMNS:
            val = getattr(self, col, None)
            if val is None:
                row[col] = ""
            elif isinstance(val, bool):
                row[col] = "true" if val else "false"
            elif isinstance(val, float):
                row[col] = f"{val:.6f}" if math.isfinite(val) else ""
            else:
                row[col] = str(val)
        return row


def write_benchmark_records(
    records: Sequence[BenchmarkRecord],
    csv_path: Path | str,
    append: bool = True,
) -> None:
    """
    Appends or writes benchmark records to results/benchmark_results.csv.

    Atomically creates parent directories and writes header if file does not exist.
    """
    path = Path(csv_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = path.is_file() and path.stat().st_size > 0
    mode = "a" if (append and file_exists) else "w"

    with open(path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BENCHMARK_CSV_COLUMNS)
        if not file_exists or mode == "w":
            writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_csv_row())


def read_benchmark_records(csv_path: Path | str) -> List[Dict[str, str]]:
    """Reads existing benchmark records from CSV file."""
    path = Path(csv_path).resolve()
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)
