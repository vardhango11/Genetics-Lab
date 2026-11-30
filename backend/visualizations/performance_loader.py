"""
visualizations/performance_loader.py - Benchmark and Performance Telemetry Ingestion & Validation.

Ingests, validates, and partitions:
  1. GPU benchmark records (results/benchmark_results.csv or per-tier CSVs)
  2. Native CUDA metrics JSON (--metrics-json output)
  3. Cryptographic benchmark records (results/encryption_benchmark.csv)
  4. Real GPU monitoring telemetry (VRAM and compute utilization)
  5. Privacy workflow audit records (workflow_audit.json)

Enforces strict verification:
  - Distinguishes validated vs unvalidated GPU benchmark runs
  - Excludes warmup repetitions from measurement aggregates
  - Excludes failed executions and invalid/negative durations
  - Preserves exact source provenance and exclusion reasons
  - Zero tolerance for fabricated data
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from benchmarks.metrics import (
    BENCHMARK_CSV_COLUMNS,
    BenchmarkRecord,
    DATASET_TIERS,
    compute_genotype_bytes,
    identify_dataset_tier,
)
from benchmarks.crypto_benchmark import (
    CRYPTO_BENCHMARK_COLUMNS,
    CryptoBenchmarkRecord,
)


# Column synonym mapping for robust compatibility with legacy or alternate headers
BENCHMARK_COLUMN_SYNONYMS: Dict[str, str] = {
    # Wall duration
    "wall_duration_seconds": "total_wall_ms",  # Requires * 1000 conversion if found
    "wall_time_seconds": "total_wall_ms",
    "total_wall_time_ms": "total_wall_ms",
    "wall_ms": "total_wall_ms",
    # Kernel duration
    "kernel_execution_gpu_ms": "gpu_regression_ms",
    "regression_kernel_gpu_ms": "gpu_regression_ms",
    "kernel_gpu_ms": "gpu_regression_ms",
    "kernel_ms": "gpu_regression_ms",
    # QR Precomputation
    "precomputation_gpu_ms": "gpu_precomputation_ms",
    "qr_precomputation_ms": "gpu_precomputation_ms",
    # Memory copies
    "h2d_copy_gpu_ms": "h2d_ms",
    "h2d_gpu_ms": "h2d_ms",
    "d2h_copy_gpu_ms": "d2h_ms",
    "d2h_gpu_ms": "d2h_ms",
    # VRAM
    "peak_vram_bytes": "observed_peak_vram_bytes",
    "vram_peak_bytes": "observed_peak_vram_bytes",
    "vram_scope": "vram_measurement_scope",
    # Utilization
    "avg_gpu_utilization_pct": "gpu_utilization_mean_pct",
    "mean_gpu_utilization_pct": "gpu_utilization_mean_pct",
    # Throughput
    "wall_variants_per_sec": "variants_per_sec_wall",
    "kernel_variants_per_sec": "variants_per_sec_kernel",
    "wall_observations_per_sec": "observations_per_sec_wall",
    "kernel_observations_per_sec": "observations_per_sec_kernel",
    # Genotype bytes
    "raw_genotype_bytes": "genotype_bytes",
    # Concordance / Validation
    "concordance_passed": "validation_status",
}


def _safe_int(val: Any, default: int = 0) -> int:
    """Safely converts value to int, handling empty strings, None, and floats."""
    if val is None:
        return default
    s = str(val).strip()
    if s == "":
        return default
    try:
        return int(s)
    except ValueError:
        try:
            return int(float(s))
        except (ValueError, TypeError):
            return default


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    """Safely converts value to float, handling empty strings and non-finite values."""
    if val is None:
        return default
    s = str(val).strip()
    if s == "":
        return default
    try:
        f = float(s)
        return f if math.isfinite(f) else default
    except (ValueError, TypeError):
        return default


@dataclass
class PerformanceDataBundle:
    """Comprehensive container for parsed, validated, and partitioned performance data."""

    all_benchmark_records: List[BenchmarkRecord] = field(default_factory=list)
    validated_benchmark_records: List[BenchmarkRecord] = field(default_factory=list)
    unvalidated_benchmark_records: List[BenchmarkRecord] = field(default_factory=list)
    failed_benchmark_records: List[BenchmarkRecord] = field(default_factory=list)
    warmup_benchmark_records: List[BenchmarkRecord] = field(default_factory=list)

    all_crypto_records: List[CryptoBenchmarkRecord] = field(default_factory=list)
    valid_crypto_records: List[CryptoBenchmarkRecord] = field(default_factory=list)
    warmup_crypto_records: List[CryptoBenchmarkRecord] = field(default_factory=list)

    exclusion_counts: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    source_files: List[Path] = field(default_factory=list)

    @property
    def has_gpu_data(self) -> bool:
        """Returns True if at least one validated completed GPU benchmark record exists."""
        return len(self.validated_benchmark_records) > 0

    @property
    def has_crypto_data(self) -> bool:
        """Returns True if at least one valid completed cryptographic benchmark record exists."""
        return len(self.valid_crypto_records) > 0


def normalize_benchmark_row(raw_row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalizes a benchmark CSV row mapping column synonyms and converting types.
    """
    normalized: Dict[str, Any] = {}
    for col, val in raw_row.items():
        canonical = BENCHMARK_COLUMN_SYNONYMS.get(col, col)
        # Handle second-to-millisecond conversion for legacy wall_duration_seconds
        if col in ("wall_duration_seconds", "wall_time_seconds") and canonical == "total_wall_ms":
            try:
                sec_val = float(val) if val is not None and str(val).strip() != "" else 0.0
                normalized["total_wall_ms"] = sec_val * 1000.0
                continue
            except (ValueError, TypeError):
                pass
        normalized[canonical] = val
    return normalized


def parse_benchmark_record_from_dict(row: Dict[str, Any]) -> Tuple[Optional[BenchmarkRecord], Optional[str]]:
    """
    Parses and strictly validates a single BenchmarkRecord from a dictionary.

    Returns:
        (BenchmarkRecord, None) on success, or (None, exclusion_reason) if invalid.
    """
    norm = normalize_benchmark_row(row)

    # 1. Model validation
    model = str(norm.get("model", "")).strip().lower()
    if model not in ("linear", "logistic"):
        return None, f"INVALID_MODEL_{model.upper() if model else 'EMPTY'}"

    # 2. Total wall duration validation
    try:
        wall_ms_raw = norm.get("total_wall_ms")
        if wall_ms_raw is None or str(wall_ms_raw).strip() == "":
            return None, "MISSING_WALL_DURATION"
        total_wall_ms = float(wall_ms_raw)
        if not math.isfinite(total_wall_ms) or total_wall_ms < 0.0:
            return None, "INVALID_NEGATIVE_OR_NONFINITE_WALL_DURATION"
    except (ValueError, TypeError):
        return None, "NON_NUMERIC_WALL_DURATION"

    # 3. Genotype bytes & dimensions
    try:
        genotype_bytes = int(norm.get("genotype_bytes", 0))
        analyzed_variants = int(norm.get("analyzed_variants", 0))
        sample_count = int(norm.get("sample_count", 0))
        if genotype_bytes <= 0:
            # Try to calculate if variants & samples exist
            if analyzed_variants > 0 and sample_count > 0:
                genotype_bytes = compute_genotype_bytes(analyzed_variants, sample_count)
            else:
                return None, "NON_POSITIVE_GENOTYPE_BYTES"
        if analyzed_variants <= 0:
            return None, "NON_POSITIVE_ANALYZED_VARIANTS"
    except (ValueError, TypeError):
        return None, "NON_NUMERIC_DIMENSIONS"

    # 4. Kernel durations validation (if provided, must be non-negative)
    gpu_regression_ms: Optional[float] = None
    raw_reg = norm.get("gpu_regression_ms")
    if raw_reg is not None and str(raw_reg).strip() != "":
        try:
            reg_val = float(raw_reg)
            if not math.isfinite(reg_val) or reg_val < 0.0:
                return None, "INVALID_NEGATIVE_KERNEL_DURATION"
            gpu_regression_ms = reg_val
        except (ValueError, TypeError):
            return None, "NON_NUMERIC_KERNEL_DURATION"

    gpu_precomp_ms: Optional[float] = None
    raw_pre = norm.get("gpu_precomputation_ms")
    if raw_pre is not None and str(raw_pre).strip() != "":
        try:
            pre_val = float(raw_pre)
            if not math.isfinite(pre_val) or pre_val < 0.0:
                return None, "INVALID_NEGATIVE_PRECOMP_DURATION"
            gpu_precomp_ms = pre_val
        except (ValueError, TypeError):
            return None, "NON_NUMERIC_PRECOMP_DURATION"

    h2d_ms: Optional[float] = None
    raw_h2d = norm.get("h2d_ms")
    if raw_h2d is not None and str(raw_h2d).strip() != "":
        try:
            h2d_val = float(raw_h2d)
            if not math.isfinite(h2d_val) or h2d_val < 0.0:
                return None, "INVALID_NEGATIVE_H2D_DURATION"
            h2d_ms = h2d_val
        except (ValueError, TypeError):
            pass

    d2h_ms: Optional[float] = None
    raw_d2h = norm.get("d2h_ms")
    if raw_d2h is not None and str(raw_d2h).strip() != "":
        try:
            d2h_val = float(raw_d2h)
            if not math.isfinite(d2h_val) or d2h_val < 0.0:
                return None, "INVALID_NEGATIVE_D2H_DURATION"
            d2h_ms = d2h_val
        except (ValueError, TypeError):
            pass

    # 5. Peak VRAM & Scope
    peak_vram_bytes: Optional[int] = None
    raw_vram = norm.get("observed_peak_vram_bytes")
    if raw_vram is not None and str(raw_vram).strip() != "":
        try:
            vram_val = int(raw_vram)
            if vram_val >= 0:
                peak_vram_bytes = vram_val
        except (ValueError, TypeError):
            pass

    vram_scope = str(norm.get("vram_measurement_scope", "none")).strip().lower()
    if vram_scope not in ("process_specific", "device_wide", "none"):
        vram_scope = "none"

    # 6. Repetition & Warmup flags
    try:
        rep_idx = int(norm.get("repetition_index", 0))
    except (ValueError, TypeError):
        rep_idx = 0

    is_warmup_raw = norm.get("is_warmup", False)
    if isinstance(is_warmup_raw, str):
        is_warmup = is_warmup_raw.strip().lower() in ("true", "1", "yes")
    else:
        is_warmup = bool(is_warmup_raw)

    # 7. Tier identification
    tier_raw = str(norm.get("dataset_tier", "")).strip().lower()
    if tier_raw not in DATASET_TIERS:
        tier_raw = identify_dataset_tier(genotype_bytes, sample_count=sample_count)

    # 8. Status & Acceptance verification
    bench_status = str(norm.get("benchmark_status", "COMPLETED")).strip().upper()
    val_status = str(norm.get("validation_status", "UNVALIDATED")).strip().upper()

    # Handle concordance_passed synonym if present
    concordance_passed = norm.get("concordance_passed")
    if concordance_passed is not None:
        if str(concordance_passed).strip().lower() in ("true", "1", "yes"):
            val_status = "VALIDATED"
        elif str(concordance_passed).strip().lower() in ("false", "0", "no"):
            val_status = "FAILED"

    # Strict state consistency: if benchmark failed, validation cannot be valid!
    if bench_status == "FAILED":
        val_status = "FAILED"

    bench_accepted_raw = norm.get("benchmark_accepted", False)
    if isinstance(bench_accepted_raw, str):
        bench_accepted = bench_accepted_raw.strip().lower() in ("true", "1", "yes")
    else:
        bench_accepted = bool(bench_accepted_raw)

    # Only accept if execution was completed and not failed
    if bench_status == "FAILED":
        bench_accepted = False

    # 9. Throughputs
    wall_sec = total_wall_ms / 1000.0
    v_wall = analyzed_variants / wall_sec if wall_sec > 0 else 0.0
    obs_wall = (analyzed_variants * sample_count) / wall_sec if wall_sec > 0 else 0.0

    v_kernel = None
    obs_kernel = None
    if gpu_regression_ms is not None and gpu_regression_ms > 0:
        k_sec = gpu_regression_ms / 1000.0
        v_kernel = analyzed_variants / k_sec if k_sec > 0 else 0.0
        obs_kernel = (analyzed_variants * sample_count) / k_sec if k_sec > 0 else 0.0

    record = BenchmarkRecord(
        timestamp_utc=str(norm.get("timestamp_utc", "")),
        run_id=str(norm.get("run_id", "")),
        repetition_index=rep_idx,
        is_warmup=is_warmup,
        dataset_tier=tier_raw,
        dataset_id=str(norm.get("dataset_id", "unknown")),
        model=model,
        sample_count=sample_count,
        covariate_count=_safe_int(norm.get("covariate_count"), 0),
        original_variants=_safe_int(norm.get("original_variants"), analyzed_variants),
        analyzed_variants=analyzed_variants,
        genotype_bytes=genotype_bytes,
        analyzed_genotype_bytes=_safe_int(norm.get("analyzed_genotype_bytes"), genotype_bytes),
        chunk_size=_safe_int(norm.get("chunk_size"), 0),
        gpu_name=str(norm.get("gpu_name", "Unknown GPU")),
        cuda_runtime_version=str(norm.get("cuda_runtime_version", "Unknown")),
        total_wall_ms=total_wall_ms,
        initialization_wall_ms=_safe_float(norm.get("initialization_wall_ms")),
        gpu_precomputation_ms=gpu_precomp_ms,
        gpu_regression_ms=gpu_regression_ms,
        h2d_ms=h2d_ms,
        d2h_ms=d2h_ms,
        observed_peak_vram_bytes=peak_vram_bytes,
        vram_measurement_scope=vram_scope,
        gpu_utilization_mean_pct=_safe_float(norm.get("gpu_utilization_mean_pct")),
        variants_per_sec_wall=v_wall,
        variants_per_sec_kernel=v_kernel,
        observations_per_sec_wall=obs_wall,
        observations_per_sec_kernel=obs_kernel,
        successful_variants=_safe_int(norm.get("successful_variants"), analyzed_variants),
        failed_variants=_safe_int(norm.get("failed_variants"), 0),
        validation_status=val_status,
        benchmark_status=bench_status,
        benchmark_accepted=bench_accepted,
        metrics_file=str(norm.get("metrics_file", "")),
        log_file=str(norm.get("log_file", "")),
    )
    return record, None


def parse_crypto_record_from_dict(row: Dict[str, Any]) -> Tuple[Optional[CryptoBenchmarkRecord], Optional[str]]:
    """
    Parses and validates a single CryptoBenchmarkRecord.
    """
    try:
        p_bytes = int(row.get("plaintext_bytes", 0))
        c_bytes = int(row.get("ciphertext_bytes", 0))
        overhead_bytes = int(row.get("overhead_bytes", c_bytes - p_bytes))
        overhead_pct = float(row.get("overhead_pct", 0.0))
        # Recalculate overhead pct if plaintext > 0 to ensure precision
        if p_bytes > 0:
            overhead_pct = 100.0 * (c_bytes - p_bytes) / float(p_bytes)
        elif p_bytes == 0:
            overhead_pct = 0.0

        enc_ms = float(row.get("encryption_wall_ms", 0.0))
        dec_ms = float(row.get("decryption_wall_ms", 0.0))
        if enc_ms < 0.0 or dec_ms < 0.0:
            return None, "NEGATIVE_CRYPTO_DURATION"

        enc_mb_s = float(row.get("encryption_mb_s", 0.0))
        dec_mb_s = float(row.get("decryption_mb_s", 0.0))

        # Recompute throughput if duration is positive
        if enc_ms > 0 and p_bytes > 0:
            enc_mb_s = (p_bytes / (1024.0 * 1024.0)) / (enc_ms / 1000.0)
        if dec_ms > 0 and p_bytes > 0:
            dec_mb_s = (p_bytes / (1024.0 * 1024.0)) / (dec_ms / 1000.0)

        sha_verified = str(row.get("sha256_verified", "true")).strip().lower() in ("true", "1", "yes")
        status = str(row.get("status", "COMPLETED")).strip().upper()

        is_warmup_raw = row.get("is_warmup", False)
        if isinstance(is_warmup_raw, str):
            is_warmup = is_warmup_raw.strip().lower() in ("true", "1", "yes")
        else:
            is_warmup = bool(is_warmup_raw)

        rec = CryptoBenchmarkRecord(
            timestamp_utc=str(row.get("timestamp_utc", "")),
            run_id=str(row.get("run_id", "")),
            repetition_index=int(row.get("repetition_index", 0)),
            is_warmup=is_warmup,
            source_type=str(row.get("source_type", "file")),
            plaintext_bytes=p_bytes,
            ciphertext_bytes=c_bytes,
            overhead_bytes=overhead_bytes,
            overhead_pct=overhead_pct,
            chunk_size=int(row.get("chunk_size", 4194304)),
            encryption_wall_ms=enc_ms,
            decryption_wall_ms=dec_ms,
            encryption_mb_s=enc_mb_s,
            decryption_mb_s=dec_mb_s,
            sha256_verified=sha_verified,
            status=status,
        )
        return rec, None
    except Exception as e:
        return None, f"CRYPTO_PARSE_ERROR_{e}"


def load_benchmark_csv(csv_path: Path | str) -> Tuple[List[BenchmarkRecord], Dict[str, int]]:
    """
    Loads and parses benchmark records from a single CSV file.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark CSV file not found: {path}")

    records: List[BenchmarkRecord] = []
    exclusion_counts: Dict[str, int] = {}

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return records, {"EMPTY_FILE": 1}

        for row in reader:
            rec, reason = parse_benchmark_record_from_dict(row)
            if rec is not None:
                records.append(rec)
            else:
                reason_str = reason or "UNKNOWN_PARSE_ERROR"
                exclusion_counts[reason_str] = exclusion_counts.get(reason_str, 0) + 1

    return records, exclusion_counts


def load_crypto_csv(csv_path: Path | str) -> Tuple[List[CryptoBenchmarkRecord], Dict[str, int]]:
    """
    Loads and parses cryptographic benchmark records from a single CSV file.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cryptographic benchmark CSV file not found: {path}")

    records: List[CryptoBenchmarkRecord] = []
    exclusion_counts: Dict[str, int] = {}

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return records, {"EMPTY_CRYPTO_FILE": 1}

        for row in reader:
            rec, reason = parse_crypto_record_from_dict(row)
            if rec is not None:
                records.append(rec)
            else:
                reason_str = reason or "UNKNOWN_CRYPTO_PARSE_ERROR"
                exclusion_counts[reason_str] = exclusion_counts.get(reason_str, 0) + 1

    return records, exclusion_counts


def discover_benchmark_files(root_dir: Path | str) -> List[Path]:
    """
    Recursively scans root_dir for benchmark results CSVs.
    Excludes encryption_benchmark.csv and non-CSV files.
    """
    root = Path(root_dir)
    if not root.is_dir():
        return []

    found: List[Path] = []
    for p in root.rglob("*.csv"):
        name_lower = p.name.lower()
        if "encryption_benchmark" in name_lower:
            continue
        if "benchmark" in name_lower or "results" in name_lower:
            # Check if has header matching benchmark columns
            try:
                with open(p, "r", encoding="utf-8") as f:
                    first_line = f.readline().lower()
                    if "total_wall_ms" in first_line or "wall_duration_seconds" in first_line or "dataset_tier" in first_line:
                        found.append(p.resolve())
            except Exception:
                pass
    return sorted(list(set(found)))


def discover_crypto_files(root_dir: Path | str) -> List[Path]:
    """
    Recursively scans root_dir for cryptographic benchmark CSVs.
    """
    root = Path(root_dir)
    if not root.is_dir():
        return []

    found: List[Path] = []
    for p in root.rglob("*.csv"):
        name_lower = p.name.lower()
        if "encryption_benchmark" in name_lower or "crypto_benchmark" in name_lower:
            try:
                with open(p, "r", encoding="utf-8") as f:
                    first_line = f.readline().lower()
                    if "plaintext_bytes" in first_line and "encryption_wall_ms" in first_line:
                        found.append(p.resolve())
            except Exception:
                pass
    return sorted(list(set(found)))


def load_native_metrics(file_path: Path | str) -> Dict[str, Any]:
    """
    Loads and validates a native CUDA metrics JSON file generated by --metrics-json.
    """
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"Native metrics JSON not found: {p}")

    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Basic structural check
    if not isinstance(data, dict):
        raise ValueError(f"Invalid metrics JSON format: root is not an object in {p}")

    return data


def load_performance_data(
    benchmark_path: Optional[Path | str] = None,
    crypto_path: Optional[Path | str] = None,
    experiment_root: Optional[Path | str] = None,
    validated_only: bool = True,
) -> PerformanceDataBundle:
    """
    Master ingestion and validation routine for performance evaluation.

    Args:
        benchmark_path: Optional direct path to a benchmark results CSV or directory.
        crypto_path: Optional direct path to encryption_benchmark.csv.
        experiment_root: Optional root directory to scan for tier benchmark results.
        validated_only: If True, only numerical concordance validated runs appear in validated_benchmark_records.

    Returns:
        PerformanceDataBundle with partitioned records, counts, and source tracking.
    """
    bundle = PerformanceDataBundle()

    # 1. Discover or resolve benchmark files
    bench_files: List[Path] = []
    if benchmark_path:
        bp = Path(benchmark_path)
        if bp.is_file():
            bench_files.append(bp.resolve())
        elif bp.is_dir():
            bench_files.extend(discover_benchmark_files(bp))
        else:
            bundle.warnings.append(f"Benchmark path does not exist: {bp}")

    if experiment_root:
        ep = Path(experiment_root)
        if ep.is_dir():
            for f in discover_benchmark_files(ep):
                if f not in bench_files:
                    bench_files.append(f)
        else:
            bundle.warnings.append(f"Experiment root does not exist: {ep}")

    # Fallback to default results/benchmark_results.csv if nothing specified
    if not bench_files and not benchmark_path and not experiment_root:
        default_bench = Path("results/benchmark_results.csv")
        if default_bench.is_file():
            bench_files.append(default_bench.resolve())

    bundle.source_files.extend(bench_files)

    # Parse all benchmark records
    seen_benchmark_keys: Set[Tuple[str, str, str, int, bool]] = set()

    for bf in bench_files:
        try:
            records, ex_counts = load_benchmark_csv(bf)
            for k, v in ex_counts.items():
                bundle.exclusion_counts[k] = bundle.exclusion_counts.get(k, 0) + v

            for r in records:
                # Deduplication check: (run_id, model, dataset_tier, repetition_index, is_warmup)
                dedup_key = (r.run_id, r.model, r.dataset_tier, r.repetition_index, r.is_warmup)
                if dedup_key in seen_benchmark_keys:
                    bundle.exclusion_counts["DUPLICATE_REPETITION"] = (
                        bundle.exclusion_counts.get("DUPLICATE_REPETITION", 0) + 1
                    )
                    continue
                seen_benchmark_keys.add(dedup_key)

                bundle.all_benchmark_records.append(r)

                # Partitioning
                if r.is_warmup:
                    bundle.warmup_benchmark_records.append(r)
                    bundle.exclusion_counts["WARMUP_ROW"] = (
                        bundle.exclusion_counts.get("WARMUP_ROW", 0) + 1
                    )
                elif r.benchmark_status == "FAILED" or r.validation_status == "FAILED":
                    bundle.failed_benchmark_records.append(r)
                    bundle.exclusion_counts["FAILED_EXECUTION_OR_CONCORDANCE"] = (
                        bundle.exclusion_counts.get("FAILED_EXECUTION_OR_CONCORDANCE", 0) + 1
                    )
                elif r.validation_status == "VALIDATED":
                    bundle.validated_benchmark_records.append(r)
                else:  # UNVALIDATED
                    bundle.unvalidated_benchmark_records.append(r)
                    if validated_only:
                        bundle.exclusion_counts["UNVALIDATED_CONCORDANCE_EXCLUDED"] = (
                            bundle.exclusion_counts.get("UNVALIDATED_CONCORDANCE_EXCLUDED", 0) + 1
                        )
                    else:
                        bundle.validated_benchmark_records.append(r)
        except Exception as e:
            bundle.warnings.append(f"Error loading benchmark file {bf}: {e}")

    # 2. Discover or resolve crypto files
    crypto_files: List[Path] = []
    if crypto_path:
        cp = Path(crypto_path)
        if cp.is_file():
            crypto_files.append(cp.resolve())
        elif cp.is_dir():
            crypto_files.extend(discover_crypto_files(cp))
        else:
            bundle.warnings.append(f"Crypto benchmark path does not exist: {cp}")

    if experiment_root:
        ep = Path(experiment_root)
        if ep.is_dir():
            for f in discover_crypto_files(ep):
                if f not in crypto_files:
                    crypto_files.append(f)

    # Fallback to default results/encryption_benchmark.csv if not specified
    if not crypto_files and not crypto_path:
        default_crypto = Path("results/encryption_benchmark.csv")
        if default_crypto.is_file():
            crypto_files.append(default_crypto.resolve())

    for cf in crypto_files:
        if cf not in bundle.source_files:
            bundle.source_files.append(cf)
        try:
            c_records, c_ex = load_crypto_csv(cf)
            for k, v in c_ex.items():
                bundle.exclusion_counts[k] = bundle.exclusion_counts.get(k, 0) + v

            for cr in c_records:
                bundle.all_crypto_records.append(cr)
                if cr.is_warmup:
                    bundle.warmup_crypto_records.append(cr)
                    bundle.exclusion_counts["CRYPTO_WARMUP_ROW"] = (
                        bundle.exclusion_counts.get("CRYPTO_WARMUP_ROW", 0) + 1
                    )
                elif cr.status == "COMPLETED" and cr.sha256_verified:
                    bundle.valid_crypto_records.append(cr)
                else:
                    bundle.exclusion_counts["CRYPTO_FAILED_OR_UNVERIFIED"] = (
                        bundle.exclusion_counts.get("CRYPTO_FAILED_OR_UNVERIFIED", 0) + 1
                    )
        except Exception as e:
            bundle.warnings.append(f"Error loading crypto file {cf}: {e}")

    return bundle
