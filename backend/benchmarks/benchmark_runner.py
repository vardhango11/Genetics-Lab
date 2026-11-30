"""
benchmarks/benchmark_runner.py - Reproducible GPU Benchmarking Orchestrator & CLI.

Orchestrates:
  1. Dataset manifest & dimensions validation
  2. Hardware gating & executable verification (no silent CPU fallback)
  3. Warmup runs and measured repetitions management
  4. Native CUDA execution with --metrics-json instrumentation
  5. Concurrent VRAM and utilization telemetry sampling via GpuMonitor
  6. Subprocess exit code, output row count, and numerical correctness gating
  7. Dual-denominator throughput calculations (wall-clock vs GPU-kernel)
  8. Append-safe tabular serialization (results/benchmark_results.csv)
  9. Future opt-in 60-minute genuine GPU compute scheduler
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from benchmarks.gpu_monitor import GpuMonitor
from benchmarks.metrics import (
    BenchmarkRecord,
    compute_genotype_bytes,
    compute_observations_per_second,
    compute_repetition_statistics,
    compute_variants_per_second,
    identify_dataset_tier,
    write_benchmark_records,
)
from privacy.workflow import has_cuda_gpu


# Default binary search paths
CANDIDATE_BINARY_PATHS: Dict[str, List[Path]] = {
    "linear": [
        Path("cuda/build_lab/bin/linear_gwas"),
        Path("cuda/build/bin/linear_gwas"),
        Path("cuda/bin/linear_gwas"),
        Path("cuda/build/linear_gwas"),
    ],
    "logistic": [
        Path("cuda/build_lab/bin/logistic_gwas"),
        Path("cuda/build/bin/logistic_gwas"),
        Path("cuda/bin/logistic_gwas"),
        Path("cuda/build/logistic_gwas"),
    ],
}


def find_executable(model: str) -> Optional[Path]:
    """Locates the compiled native CUDA binary for the given model."""
    candidates = CANDIDATE_BINARY_PATHS.get(model, [])
    for p in candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()

    # Fallback to system PATH
    bin_name = f"{model}_gwas"
    which_path = shutil.which(bin_name)
    if which_path is not None:
        return Path(which_path).resolve()

    return None


@dataclass
class DatasetMetadata:
    """Parsed dataset and preprocessing configuration."""

    dataset_dir: Path
    preprocessed_dir: Path
    dataset_id: str
    sample_count: int
    original_variants: int
    retained_variants: int
    covariate_count: int
    genotype_bytes: int
    dataset_tier: str


def load_and_validate_dataset_metadata(
    dataset_dir: Path | str,
    preprocessed_dir: Path | str,
) -> DatasetMetadata:
    """
    Validates dataset manifests and extracts dimensions.

    Raises:
        FileNotFoundError or ValueError if manifests are missing or inconsistent.
    """
    ds_path = Path(dataset_dir).resolve()
    pre_path = Path(preprocessed_dir).resolve()

    if not ds_path.is_dir():
        raise FileNotFoundError(f"Raw dataset directory '{ds_path}' does not exist.")
    if not pre_path.is_dir():
        raise FileNotFoundError(f"Preprocessed directory '{pre_path}' does not exist.")

    ds_manifest_path = ds_path / "dataset_manifest.json"
    if not ds_manifest_path.is_file():
        raise FileNotFoundError(f"Missing dataset manifest: {ds_manifest_path}")

    pre_manifest_path = pre_path / "preprocessing_manifest.json"
    if not pre_manifest_path.is_file():
        raise FileNotFoundError(f"Missing preprocessing manifest: {pre_manifest_path}")

    with open(ds_manifest_path, "r", encoding="utf-8") as f:
        ds_meta = json.load(f)
    with open(pre_manifest_path, "r", encoding="utf-8") as f:
        pre_meta = json.load(f)

    dataset_id = ds_meta.get("dataset_identifier") or ds_meta.get("dataset_id", "unknown")
    sample_count = ds_meta.get("sample_count", 0)
    original_variants = ds_meta.get("variant_count", 0)

    # Preprocessing manifest validation
    input_ref = pre_meta.get("input_dataset_reference", {})
    pre_samples = input_ref.get("original_sample_count") or input_ref.get("sample_count", 0)
    if pre_samples != sample_count:
        raise ValueError(f"Sample count mismatch: raw={sample_count}, preprocessed={pre_samples}")

    qc_summary = pre_meta.get("quality_control_summary") or pre_meta.get("qc_filtering_summary", {})
    retained_variants = qc_summary.get("retained_variant_count", 0)
    cov_shape = pre_meta.get("staged_analysis_buffers", {}).get("covariates_shape", [0, 0])
    covariate_count = cov_shape[1] if len(cov_shape) == 2 else 0

    genotype_bytes = compute_genotype_bytes(original_variants, sample_count)
    dataset_tier = identify_dataset_tier(genotype_bytes, sample_count)

    # Validate essential staged files
    required_staged = [
        "analysis_covariates.bin",
        "selected_variant_indices.npy",
    ]
    for req in required_staged:
        req_file = pre_path / req
        if not req_file.is_file():
            raise FileNotFoundError(f"Required staged file missing: {req_file}")

    return DatasetMetadata(
        dataset_dir=ds_path,
        preprocessed_dir=pre_path,
        dataset_id=dataset_id,
        sample_count=sample_count,
        original_variants=original_variants,
        retained_variants=retained_variants,
        covariate_count=covariate_count,
        genotype_bytes=genotype_bytes,
        dataset_tier=dataset_tier,
    )


def verify_result_file(result_path: Path, expected_rows: int) -> bool:
    """
    Verifies that the result CSV exists, is non-empty, and has exactly expected_rows + 1 header.
    """
    if not result_path.is_file():
        return False
    try:
        with open(result_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                return False
            row_count = sum(1 for _ in reader)
        return row_count == expected_rows
    except Exception:
        return False


def run_numerical_validation(
    model: str,
    preprocessed_dir: Path,
    result_csv_path: Path,
    sample_count: int,
    covariate_count: int,
    tolerance: float = 1e-4,
) -> Tuple[bool, str]:
    """
    Validates GPU regression results against CPU reference models for selected SNPs.

    Returns:
        (is_valid, message)
    """
    try:
        from validation.gpu_concordance import run_concordance_validation
        p_prep = Path(preprocessed_dir)
        p_res = Path(result_csv_path)
        ds_name = p_prep.name.replace("_preprocessed", "")
        dataset_dir = p_prep.parent / ds_name
        tmp_val = p_res.parent / f"val_{p_res.stem}.csv"
        lin_path = p_res if model == "linear" else None
        log_path = p_res if model == "logistic" else None
        passed = run_concordance_validation(
            dataset_dir=dataset_dir,
            preprocessed_dir=p_prep,
            linear_results_path=lin_path,
            logistic_results_path=log_path,
            output_csv_path=tmp_val,
            num_noncausal=5,
            seed=42,
        )
        if tmp_val.exists():
            tmp_val.unlink()
        return passed, "Concordance check passed" if passed else "Concordance check failed"
    except Exception as e:
        return False, f"Numerical validation exception: {e}"


def run_single_repetition(
    model: str,
    executable_path: Path,
    metadata: DatasetMetadata,
    repetition_index: int,
    is_warmup: bool,
    run_id: str,
    device_id: int = 0,
    chunk_size: int = 512,
    max_variants: int = 0,
    metrics_dir: Optional[Path] = None,
    results_dir: Optional[Path] = None,
    validate_numerical: bool = False,
) -> BenchmarkRecord:
    """
    Executes a single benchmark repetition via subprocess.run (never shell=True).

    Captures:
      - Wall-clock time via time.perf_counter()
      - VRAM and utilization samples via GpuMonitor
      - Native metrics JSON via --metrics-json
    """
    effective_variants = metadata.retained_variants
    if max_variants > 0 and max_variants < effective_variants:
        effective_variants = max_variants

    analyzed_genotype_bytes = compute_genotype_bytes(effective_variants, metadata.sample_count)

    prefix = f"{model}_rep{repetition_index}" if not is_warmup else f"{model}_warmup{repetition_index}"
    rep_uuid = f"{run_id}_{prefix}_{uuid.uuid4().hex[:6]}"

    if results_dir is None:
        results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    out_csv = results_dir / f"{rep_uuid}_results.csv"

    if metrics_dir is None:
        metrics_dir = results_dir / "benchmark_metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_json_path = metrics_dir / f"{rep_uuid}_metrics.json"
    log_path = metrics_dir / f"{rep_uuid}.log"

    cmd = [
        str(executable_path),
        "--dataset",
        str(metadata.dataset_dir),
        "--preprocessed",
        str(metadata.preprocessed_dir),
        "--output",
        str(out_csv),
        "--device",
        str(device_id),
        "--chunk-size",
        str(chunk_size),
        "--metrics-json",
        str(metrics_json_path),
    ]
    if max_variants > 0:
        cmd.extend(["--max-variants", str(max_variants)])

    # Initialize GPU monitor
    gpu_monitor = GpuMonitor(device_id=device_id, sampling_interval_s=0.05)

    # Execute with precise wall-clock timing and concurrent GPU telemetry
    t0_wall = time.perf_counter()
    with gpu_monitor:
        try:
            sub = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=1800,  # 30 minute timeout per repetition
            )
            returncode = sub.returncode
            stdout_text = sub.stdout
            stderr_text = sub.stderr
        except Exception as e:
            returncode = -1
            stdout_text = ""
            stderr_text = f"Subprocess launch exception: {e}"

    t1_wall = time.perf_counter()
    total_wall_ms = max(0.001, (t1_wall - t0_wall) * 1000.0)

    # Write log file
    with open(log_path, "w", encoding="utf-8") as f_log:
        f_log.write(f"=== Benchmark Command ===\n{' '.join(cmd)}\n\n")
        f_log.write(f"=== Returncode: {returncode} ===\n\n")
        f_log.write(f"=== STDOUT ===\n{stdout_text}\n\n")
        f_log.write(f"=== STDERR ===\n{stderr_text}\n")

    mem_snapshot = gpu_monitor.get_memory_snapshot()
    util_snapshot = gpu_monitor.get_utilization_snapshot()

    # Parse native metrics JSON if generated
    native_metrics: Dict[str, Any] = {}
    if metrics_json_path.is_file():
        try:
            with open(metrics_json_path, "r", encoding="utf-8") as f_m:
                native_metrics = json.load(f_m)
        except Exception as e:
            native_metrics = {"error": f"JSON parse error: {e}"}

    # Extract timings from native metrics
    initialization_wall_ms = native_metrics.get("initialization_wall_ms")
    gpu_precomputation_ms = native_metrics.get("precomputation_gpu_ms")
    gpu_regression_ms = native_metrics.get("regression_kernel_gpu_ms")
    h2d_ms = native_metrics.get("h2d_gpu_ms")
    d2h_ms = native_metrics.get("d2h_gpu_ms")
    successful_variants = native_metrics.get("successful_variants", 0)
    failed_variants = native_metrics.get("failed_variants", 0)
    gpu_name = native_metrics.get("gpu_name", "Unknown GPU")
    compute_cap = native_metrics.get("compute_capability", "Unknown")

    # Correctness verification
    execution_ok = (returncode == 0)
    file_ok = verify_result_file(out_csv, effective_variants)

    validation_status = "VALIDATED" if (execution_ok and file_ok) else "FAILED"
    if execution_ok and file_ok and validate_numerical:
        val_ok, val_msg = run_numerical_validation(
            model=model,
            preprocessed_dir=metadata.preprocessed_dir,
            result_csv_path=out_csv,
            sample_count=metadata.sample_count,
            covariate_count=metadata.covariate_count,
        )
        validation_status = "VALIDATED" if val_ok else "FAILED"

    # Status classification
    if not execution_ok:
        benchmark_status = "FAILED"
        benchmark_accepted = False
    elif is_warmup:
        benchmark_status = "WARMUP"
        benchmark_accepted = False
    elif validation_status == "FAILED":
        benchmark_status = "FAILED"
        benchmark_accepted = False
    else:
        benchmark_status = "COMPLETED"
        benchmark_accepted = True

    # Calculate throughputs
    wall_seconds = total_wall_ms / 1000.0
    v_per_sec_wall = compute_variants_per_second(effective_variants, wall_seconds)
    obs_per_sec_wall = compute_observations_per_second(
        effective_variants, metadata.sample_count, wall_seconds
    )

    v_per_sec_kernel: Optional[float] = None
    obs_per_sec_kernel: Optional[float] = None
    if gpu_regression_ms is not None and gpu_regression_ms > 0:
        kernel_seconds = gpu_regression_ms / 1000.0
        v_per_sec_kernel = compute_variants_per_second(effective_variants, kernel_seconds)
        obs_per_sec_kernel = compute_observations_per_second(
            effective_variants, metadata.sample_count, kernel_seconds
        )

    return BenchmarkRecord(
        run_id=run_id,
        repetition_index=repetition_index,
        is_warmup=is_warmup,
        dataset_tier=metadata.dataset_tier,
        dataset_id=metadata.dataset_id,
        model=model,
        sample_count=metadata.sample_count,
        covariate_count=metadata.covariate_count,
        original_variants=metadata.original_variants,
        analyzed_variants=effective_variants,
        genotype_bytes=metadata.genotype_bytes,
        analyzed_genotype_bytes=analyzed_genotype_bytes,
        chunk_size=chunk_size,
        gpu_name=gpu_name,
        cuda_runtime_version=compute_cap,
        total_wall_ms=total_wall_ms,
        initialization_wall_ms=initialization_wall_ms,
        gpu_precomputation_ms=gpu_precomputation_ms,
        gpu_regression_ms=gpu_regression_ms,
        h2d_ms=h2d_ms,
        d2h_ms=d2h_ms,
        observed_peak_vram_bytes=mem_snapshot.observed_peak_bytes,
        vram_measurement_scope=mem_snapshot.vram_measurement_scope,
        gpu_utilization_mean_pct=util_snapshot.mean_gpu_utilization_pct,
        variants_per_sec_wall=v_per_sec_wall,
        variants_per_sec_kernel=v_per_sec_kernel,
        observations_per_sec_wall=obs_per_sec_wall,
        observations_per_sec_kernel=obs_per_sec_kernel,
        successful_variants=successful_variants,
        failed_variants=failed_variants,
        validation_status=validation_status,
        benchmark_status=benchmark_status,
        benchmark_accepted=benchmark_accepted,
        metrics_file=str(metrics_json_path),
        log_file=str(log_path),
    )


def execute_benchmark_suite(
    dataset_dir: Path | str,
    preprocessed_dir: Path | str,
    model: str = "both",
    device_id: int = 0,
    chunk_size: int = 512,
    warmup_runs: int = 1,
    repetitions: int = 3,
    output_path: Path | str = "results/benchmark_results.csv",
    metrics_dir: Path | str = "results/benchmark_metrics",
    max_variants: int = 0,
    run_label: str = "",
    dry_run: bool = False,
    validate_numerical: bool = False,
    target_gpu_minutes: float = 0.0,
    confirm_long_running: bool = False,
) -> List[BenchmarkRecord]:
    """
    Executes the full benchmark workflow across models and repetitions.

    Args:
        dataset_dir: Path to raw dataset directory.
        preprocessed_dir: Path to preprocessed dataset directory.
        model: "linear", "logistic", or "both".
        device_id: CUDA device ID.
        chunk_size: Streaming chunk size.
        warmup_runs: Number of warmups.
        repetitions: Number of measured repetitions.
        output_path: CSV results output path.
        metrics_dir: Directory for native metrics JSON and logs.
        max_variants: Max variants to analyze.
        run_label: Session label.
        dry_run: Validate configuration and exit without running GPU binaries.
        validate_numerical: Run CPU reference concordance validation.
        target_gpu_minutes: Optional long-running GPU compute target in minutes.
        confirm_long_running: Explicit confirmation flag required for long-running mode.

    Returns:
        List of generated BenchmarkRecord objects.
    """
    # 1. Validate dataset manifests
    metadata = load_and_validate_dataset_metadata(dataset_dir, preprocessed_dir)

    models_to_run: List[str] = []
    if model in ("linear", "both"):
        models_to_run.append("linear")
    if model in ("logistic", "both"):
        models_to_run.append("logistic")

    # 2. Long-Running Benchmark Safeguard (Section 18)
    if target_gpu_minutes > 0.0 and not confirm_long_running:
        raise ValueError(
            f"Long-running benchmark requested ({target_gpu_minutes} minutes) without explicit "
            "--confirm-long-running flag. Aborting to safeguard shared workstation resources."
        )

    # 3. Check GPU presence
    has_gpu = has_cuda_gpu()

    if dry_run:
        print("[DRY-RUN] Dataset metadata validated successfully:")
        print(f"  Dataset ID:         {metadata.dataset_id}")
        print(f"  Workload Tier:      {metadata.dataset_tier.upper()}")
        print(f"  Samples (N):        {metadata.sample_count}")
        print(f"  Original Variants:  {metadata.original_variants}")
        print(f"  Retained Variants:  {metadata.retained_variants}")
        print(f"  Genotype Workload:  {metadata.genotype_bytes:,} bytes ({metadata.genotype_bytes / 1e6:.2f} MB)")
        print(f"  Covariates (K):     {metadata.covariate_count}")
        print(f"  Models:             {', '.join(models_to_run)}")
        print(f"  Target Device:      CUDA Device {device_id}")
        print(f"  Warmup Runs:        {warmup_runs}")
        print(f"  Repetitions:        {repetitions}")
        print(f"  CUDA GPU Available: {has_gpu}")
        for m in models_to_run:
            exe = find_executable(m)
            print(f"  Binary ({m}):       {exe or 'NOT FOUND (Pending Workstation Compilation)'}")
        print("[DRY-RUN] Dry run configuration check passed cleanly.")
        return []

    # 4. Strict Hardware and Binary Availability Gating (No Silent CPU Fallback)
    if not has_gpu:
        raise RuntimeError(
            "Benchmark runner requires an active NVIDIA CUDA GPU. "
            "Host identified as development laptop (CPU-only). "
            "GPU benchmark execution must be conducted on the Ubuntu lab workstation."
        )

    run_id = f"gwas_bench_{uuid.uuid4().hex[:8]}" + (f"_{run_label}" if run_label else "")
    all_records: List[BenchmarkRecord] = []

    m_dir = Path(metrics_dir).resolve()
    m_dir.mkdir(parents=True, exist_ok=True)
    out_csv_path = Path(output_path).resolve()

    for m in models_to_run:
        exe = find_executable(m)
        if exe is None:
            raise FileNotFoundError(
                f"Compiled native CUDA executable for '{m}' not found. "
                f"Please compile CUDA binaries on the lab workstation first (e.g. via cmake -B cuda/build -S cuda && cmake --build cuda/build)."
            )

        print(f"\n=========================================================")
        print(f" Executing GWAS Benchmark: Model = {m.upper()}")
        print(f" Executable:  {exe}")
        print(f" Dataset:     {metadata.dataset_dir} (Tier: {metadata.dataset_tier.upper()})")
        print(f" Workload:    {metadata.retained_variants} variants, {metadata.sample_count} samples")
        print(f" Repetitions: {repetitions} measured (+ {warmup_runs} warm-up)")
        print(f"=========================================================")

        model_records: List[BenchmarkRecord] = []

        # Warm-up runs
        for w_idx in range(1, warmup_runs + 1):
            print(f"[{m.upper()}] Executing warm-up run {w_idx}/{warmup_runs}...")
            rec = run_single_repetition(
                model=m,
                executable_path=exe,
                metadata=metadata,
                repetition_index=w_idx,
                is_warmup=True,
                run_id=run_id,
                device_id=device_id,
                chunk_size=chunk_size,
                max_variants=max_variants,
                metrics_dir=m_dir,
                results_dir=out_csv_path.parent,
                validate_numerical=False,
            )
            model_records.append(rec)
            write_benchmark_records([rec], out_csv_path, append=True)

        # Measured repetitions
        cumulative_gpu_ms = 0.0
        target_gpu_ms = target_gpu_minutes * 60.0 * 1000.0

        r_idx = 1
        while True:
            is_done_reps = (target_gpu_minutes <= 0.0 and r_idx > repetitions)
            is_done_time = (target_gpu_minutes > 0.0 and cumulative_gpu_ms >= target_gpu_ms)
            if is_done_reps or is_done_time:
                break

            print(f"[{m.upper()}] Executing measured repetition {r_idx}" + (f"/{repetitions}" if target_gpu_minutes <= 0 else "") + "...")
            rec = run_single_repetition(
                model=m,
                executable_path=exe,
                metadata=metadata,
                repetition_index=r_idx,
                is_warmup=False,
                run_id=run_id,
                device_id=device_id,
                chunk_size=chunk_size,
                max_variants=max_variants,
                metrics_dir=m_dir,
                results_dir=out_csv_path.parent,
                validate_numerical=validate_numerical,
            )
            model_records.append(rec)
            write_benchmark_records([rec], out_csv_path, append=True)

            if rec.gpu_regression_ms is not None:
                cumulative_gpu_ms += rec.gpu_regression_ms

            r_idx += 1

        all_records.extend(model_records)

        # Statistical summary across measured repetitions
        measured = [r for r in model_records if not r.is_warmup and r.benchmark_accepted]
        if measured:
            wall_times = [r.total_wall_ms for r in measured]
            stats_wall = compute_repetition_statistics(wall_times)
            v_wall = [r.variants_per_sec_wall for r in measured]
            stats_v_wall = compute_repetition_statistics(v_wall)

            print(f"\n--- {m.upper()} Benchmark Summary ({len(measured)} measured runs) ---")
            print(f"Total Wall Time (ms): Mean={stats_wall['mean']:.2f}, Median={stats_wall['median']:.2f}, Std={stats_wall['std']:.2f}, Min={stats_wall['min']:.2f}, Max={stats_wall['max']:.2f}")
            print(f"Wall Throughput (v/s): Mean={stats_v_wall['mean']:.1f}, Min={stats_v_wall['min']:.1f}, Max={stats_v_wall['max']:.1f}")

            kernel_times = [r.gpu_regression_ms for r in measured if r.gpu_regression_ms is not None]
            if kernel_times:
                stats_kernel = compute_repetition_statistics(kernel_times)
                v_kernel = [r.variants_per_sec_kernel for r in measured if r.variants_per_sec_kernel is not None]
                stats_v_kernel = compute_repetition_statistics(v_kernel)
                print(f"GPU Kernel Time (ms): Mean={stats_kernel['mean']:.2f}, Median={stats_kernel['median']:.2f}, Min={stats_kernel['min']:.2f}, Max={stats_kernel['max']:.2f}")
                print(f"GPU Kernel Rate (v/s): Mean={stats_v_kernel['mean']:.1f}, Min={stats_v_kernel['min']:.1f}, Max={stats_v_kernel['max']:.1f}")

            print(f"Validation Status:    {measured[-1].validation_status}")
            print(f"Results appended to:  {out_csv_path}")
            print("=========================================================")

    return all_records


def main() -> int:
    """CLI driver for the GWAS benchmark orchestrator."""
    parser = argparse.ArgumentParser(
        description="Reproducible GPU Benchmarking Engine for GWAS Regressions."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="datasets/synthetic_10mb",
        help="Path to raw dataset directory (genotypes.bin, variants.csv).",
    )
    parser.add_argument(
        "--preprocessed",
        type=str,
        default="datasets/synthetic_10mb_preprocessed",
        help="Path to preprocessed dataset directory (covariates, phenotype, indices).",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["linear", "logistic", "both"],
        default="both",
        help="Regression model to benchmark [default: both].",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="Target CUDA device ID [default: 0].",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Variants per streaming chunk (0 for auto-plan) [default: 512].",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=1,
        help="Number of initial unmeasured warm-up runs [default: 1].",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
        help="Number of measured benchmark repetitions [default: 3].",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/benchmark_results.csv",
        help="Path for benchmark results CSV [default: results/benchmark_results.csv].",
    )
    parser.add_argument(
        "--metrics-dir",
        type=str,
        default="results/benchmark_metrics",
        help="Directory for machine-readable JSON metrics and logs.",
    )
    parser.add_argument(
        "--max-variants",
        type=int,
        default=0,
        help="Maximum variants to process (0 for all) [default: 0].",
    )
    parser.add_argument(
        "--run-label",
        type=str,
        default="",
        help="Optional session label.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration, manifests, and binaries without running GPU kernels.",
    )
    parser.add_argument(
        "--validate-numerical",
        action="store_true",
        help="Perform independent CPU concordance check on regression results.",
    )
    parser.add_argument(
        "--target-gpu-minutes",
        type=float,
        default=0.0,
        help="Opt-in long-running GPU compute target in minutes (requires --confirm-long-running).",
    )
    parser.add_argument(
        "--confirm-long-running",
        action="store_true",
        help="Required confirmation flag for long-running GPU compute mode.",
    )

    args = parser.parse_args()

    try:
        execute_benchmark_suite(
            dataset_dir=args.dataset,
            preprocessed_dir=args.preprocessed,
            model=args.model,
            device_id=args.device,
            chunk_size=args.chunk_size,
            warmup_runs=args.warmup_runs,
            repetitions=args.repetitions,
            output_path=args.output,
            metrics_dir=args.metrics_dir,
            max_variants=args.max_variants,
            run_label=args.run_label,
            dry_run=args.dry_run,
            validate_numerical=args.validate_numerical,
            target_gpu_minutes=args.target_gpu_minutes,
            confirm_long_running=args.confirm_long_running,
        )
        return 0
    except Exception as e:
        print(f"[BENCHMARK RUNNER ERROR] {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
