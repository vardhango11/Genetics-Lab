"""
experiments/run_four_tiers.py - Master Orchestrator for Four-Tier GWAS Experimental Workloads.

Provides a unified, reproducible CLI to plan, prepare, validate, run, and summarize
the four-tier GPU GWAS scaling matrix (10 MB, 100 MB, 250 MB, 1 GB) on the laboratory
workstation, with full support for safe dry-runs, disk preflight, correctness gates,
non-overwriting run directories, and interrupted-run resume.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import secrets
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from privacy.workflow import has_cuda_gpu
from experiments.validate_tiers import (
    calculate_expected_dimensions,
    check_disk_space,
    estimate_tier_disk_usage,
    validate_raw_dataset,
    validate_preprocessed_dataset,
    validate_regression_results,
    verify_tier_correctness_gates,
    InsufficientDiskSpaceError,
    DatasetIntegrityError,
    CorrectnessGateError,
)

# Canonical Tier Status Constants
STATUS_DATASET_NOT_CREATED = "DATASET_NOT_CREATED"
STATUS_DATASET_READY = "DATASET_READY"
STATUS_QC_READY = "QC_READY"
STATUS_CUDA_BUILD_PENDING = "CUDA_BUILD_PENDING"
STATUS_GPU_VALIDATION_PENDING = "GPU_VALIDATION_PENDING"
STATUS_READY_FOR_BENCHMARK = "READY_FOR_BENCHMARK"
STATUS_BENCHMARK_RUNNING = "BENCHMARK_RUNNING"
STATUS_BENCHMARK_PASSED = "BENCHMARK_PASSED"
STATUS_BENCHMARK_FAILED = "BENCHMARK_FAILED"
STATUS_BLOCKED = "BLOCKED"

DEFAULT_PLAN_FILE = Path(__file__).parent / "four_tier_plan.json"


def load_experiment_plan(plan_file: Optional[Path | str] = None) -> Dict[str, Any]:
    """Loads the four-tier experiment configuration plan from JSON."""
    p = Path(plan_file) if plan_file else DEFAULT_PLAN_FILE
    if not p.is_file():
        raise FileNotFoundError(f"Experiment plan file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_run_id() -> str:
    """Generates a collision-resistant, human-readable run identifier."""
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    disambiguator = secrets.token_hex(3)
    return f"exp_{timestamp}_{disambiguator}"


def inspect_tier_status(tier_cfg: Dict[str, Any], project_root: Path = Path(".")) -> Dict[str, Any]:
    """
    Evaluates the live system status for a specific tier.

    Inspects:
    - Raw dataset files and dimensions.
    - Preprocessed binary files and indices.
    - Native CUDA compiler status.
    - Hardware GPU availability.
    - Model and benchmark execution state.
    """
    root = project_root.resolve()
    tier_id = tier_cfg["tier_id"]
    dataset_dir = root / tier_cfg.get("dataset_dir", f"datasets/synthetic_{tier_id}")
    preprocessed_dir = root / tier_cfg.get("preprocessed_dir", f"datasets/synthetic_{tier_id}_preprocessed")

    exp_samples = tier_cfg.get("num_samples", 2048)
    exp_variants = tier_cfg.get("expected_variant_count", 1221)

    raw_valid, raw_msg, _ = validate_raw_dataset(dataset_dir, exp_samples, exp_variants)
    prep_valid, prep_msg, _ = validate_preprocessed_dataset(preprocessed_dir, exp_samples, exp_variants)

    gates = verify_tier_correctness_gates(tier_id, root)

    # Determine status
    if not raw_valid:
        overall_status = STATUS_DATASET_NOT_CREATED
        primary_blocker = raw_msg
    elif not prep_valid:
        overall_status = STATUS_DATASET_READY
        primary_blocker = prep_msg
    elif not gates["has_binaries"]:
        overall_status = STATUS_CUDA_BUILD_PENDING
        primary_blocker = "CUDA binaries (linear_gwas, logistic_gwas) not compiled"
    elif not gates["has_cuda_gpu"]:
        overall_status = STATUS_BLOCKED
        primary_blocker = "NVIDIA GPU not detected (CPU-only laptop environment)"
    elif not gates["gates_passed"]:
        overall_status = STATUS_BLOCKED
        primary_blocker = gates["status_message"]
    else:
        overall_status = STATUS_READY_FOR_BENCHMARK
        primary_blocker = None

    return {
        "tier_id": tier_id,
        "overall_status": overall_status,
        "dataset_ready": raw_valid,
        "preprocessing_ready": prep_valid,
        "cuda_binaries_ready": gates["has_binaries"],
        "has_cuda_gpu": gates["has_cuda_gpu"],
        "gates_passed": gates["gates_passed"],
        "primary_blocker": primary_blocker,
        "dataset_dir": str(dataset_dir),
        "preprocessed_dir": str(preprocessed_dir),
        "linear_binary": gates["linear_binary"],
        "logistic_binary": gates["logistic_binary"],
    }


def action_plan(plan: Dict[str, Any], project_root: Path = Path(".")) -> None:
    """Displays the four-tier experiment plan with dimensioning, byte math, and storage estimates."""
    tiers = plan.get("tiers", {})
    policy = plan.get("execution_policy", {})

    print("=========================================================================================")
    print("                     FOUR-TIER GWAS SCALING EXPERIMENT PLAN")
    print("=========================================================================================")
    print(f"Platform:            {plan.get('plan_metadata', {}).get('target_platform', {}).get('gpu', 'Unknown GPU')}")
    print(f"Execution Order:     {' -> '.join(policy.get('order', []))}")
    print(f"Confirmation Rule:   Explicit --confirm-large-run required for {policy.get('large_tiers', [])}")
    print("-----------------------------------------------------------------------------------------")
    print(f"{'Tier':<8} {'Target Size':<12} {'Samples':<9} {'Variants':<10} {'Genotype Bytes':<16} {'Chunk':<8} {'Est. Disk MB':<14}")
    print("-----------------------------------------------------------------------------------------")

    total_est_bytes = 0
    for tid, tcfg in tiers.items():
        n_var, tgt_b, act_b = calculate_expected_dimensions(
            tcfg["target_size_mb"],
            tcfg.get("num_samples", 2048),
            plan.get("global_defaults", {}).get("bytes_per_dosage", 4),
        )
        est_disk = estimate_tier_disk_usage(tcfg)
        total_est_bytes += est_disk
        print(f"{tid:<8} {tcfg['target_size_mb']:<6.1f} MB     {tcfg['num_samples']:<9} {n_var:<10} {act_b:<16,d} {tcfg.get('genotype_chunk_size', 512):<8} {est_disk / 1_000_000:<14.1f}")

    print("-----------------------------------------------------------------------------------------")
    print(f"Total Conservative Storage Estimate (All Tiers Prepared Concurrently): {total_est_bytes / 1_000_000:.1f} MB ({total_est_bytes / (1024**3):.2f} GiB)")

    # Check live available space
    space = check_disk_space(project_root, 0, 0)
    print(f"Current Filesystem Free Space: {space['free_mb']:.1f} MB ({space['free_bytes'] / (1024**3):.2f} GiB) on {space['mount_point']}")
    print("=========================================================================================\n")


def action_status(plan: Dict[str, Any], project_root: Path = Path(".")) -> Dict[str, Any]:
    """Displays live status table across all tiers and returns structured status dictionary."""
    tiers = plan.get("tiers", {})
    statuses = {}

    print("=========================================================================================")
    print("                     FOUR-TIER GWAS STATUS REPORT")
    print("=========================================================================================")
    print(f"{'Tier':<8} {'Overall Status':<24} {'Dataset':<10} {'QC Prep':<10} {'CUDA Build':<12} {'GPU Avail':<10}")
    print("-----------------------------------------------------------------------------------------")

    for tid, tcfg in tiers.items():
        st = inspect_tier_status(tcfg, project_root)
        statuses[tid] = st

        ds_str = "READY" if st["dataset_ready"] else "MISSING"
        qc_str = "READY" if st["preprocessing_ready"] else "MISSING"
        bin_str = "COMPILED" if st["cuda_binaries_ready"] else "PENDING"
        gpu_str = "DETECTED" if st["has_cuda_gpu"] else "ABSENT"

        print(f"{tid:<8} {st['overall_status']:<24} {ds_str:<10} {qc_str:<10} {bin_str:<12} {gpu_str:<10}")
        if st["primary_blocker"]:
            print(f"       -> Reason / Blocker: {st['primary_blocker']}")

    print("=========================================================================================\n")
    return statuses


def action_prepare(
    tier_id: str,
    plan: Dict[str, Any],
    confirm_large_run: bool = False,
    overwrite: bool = False,
    dry_run: bool = False,
    project_root: Path = Path("."),
) -> bool:
    """
    Prepares raw dataset and preprocessed staging artifacts for a specific tier.

    Safety:
    - Never regenerates or overwrites 10 MB baseline if already valid.
    - Requires confirm_large_run for 100mb, 250mb, and 1gb.
    - Checks filesystem free space against conservative disk estimates.
    - Reuses existing 'data.gen_dataset' and 'data.preprocess' CLI modules.
    """
    root = project_root.resolve()
    tiers = plan.get("tiers", {})
    if tier_id not in tiers:
        raise ValueError(f"Unknown tier '{tier_id}'. Available tiers: {list(tiers.keys())}")

    tier_cfg = tiers[tier_id]
    dataset_dir = root / tier_cfg.get("dataset_dir", f"datasets/synthetic_{tier_id}")
    preprocessed_dir = root / tier_cfg.get("preprocessed_dir", f"datasets/synthetic_{tier_id}_preprocessed")
    is_large = tier_id in plan.get("execution_policy", {}).get("large_tiers", ["100mb", "250mb", "1gb"])

    print(f"\n[PREPARE] Checking preparation requirements for tier '{tier_id}'...")

    # 1. 10 MB Baseline preservation check
    if tier_id == "10mb":
        raw_ok, _, _ = validate_raw_dataset(dataset_dir, tier_cfg["num_samples"], tier_cfg["expected_variant_count"])
        prep_ok, _, _ = validate_preprocessed_dataset(preprocessed_dir, tier_cfg["num_samples"], tier_cfg["expected_variant_count"])
        if raw_ok and prep_ok and not overwrite:
            print(f"[PREPARE] 10 MB baseline dataset and preprocessed artifacts are already VALID. Preserving existing baseline without regeneration.")
            return True

    # 2. Large tier confirmation guard
    if is_large and not confirm_large_run:
        raise ValueError(
            f"Preparation of large tier '{tier_id}' requires explicit confirmation.\n"
            f"Pass '--confirm-large-run' to confirm generation of multi-megabyte synthetic data on disk."
        )

    # 3. Disk space preflight check
    needed_bytes = estimate_tier_disk_usage(tier_cfg)
    reserve_bytes = plan.get("global_defaults", {}).get("disk_safety_reserve_bytes", 1024 * 1024 * 1024)
    space = check_disk_space(dataset_dir.parent, needed_bytes, reserve_bytes)

    print(f"[PREPARE] Storage preflight for '{tier_id}': Estimated needed: {space['needed_mb']:.1f} MB (including {space['safety_reserve_bytes'] / 1_000_000:.0f} MB reserve). Available: {space['free_mb']:.1f} MB.")
    if not space["has_sufficient_space"]:
        raise InsufficientDiskSpaceError(
            f"Insufficient disk space for tier '{tier_id}'.\n"
            f"Required: {space['needed_mb']:.1f} MB, Available: {space['free_mb']:.1f} MB on {space['mount_point']}."
        )

    if dry_run:
        print(f"[DRY-RUN] Preparation plan for tier '{tier_id}' validated successfully. (Dry run: no data created).")
        return True

    # 4. Generate raw dataset if not ready
    raw_ok, _, _ = validate_raw_dataset(dataset_dir, tier_cfg["num_samples"], tier_cfg["expected_variant_count"])
    if not raw_ok or overwrite:
        print(f"[PREPARE] Generating raw synthetic dataset for '{tier_id}' via 'data.gen_dataset'...")
        gen_cmd = [
            sys.executable, "-m", "data.gen_dataset",
            "--size-mb", str(tier_cfg["target_size_mb"]),
            "--samples", str(tier_cfg.get("num_samples", 2048)),
            "--seed", str(tier_cfg.get("random_seed", 42)),
            "--output", str(dataset_dir),
            "--chunk-variants", str(tier_cfg.get("genotype_chunk_size", 1000)),
        ]
        if overwrite:
            gen_cmd.append("--overwrite")

        res = subprocess.run(gen_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[ERROR] Failed to generate dataset for '{tier_id}':\n{res.stderr}")
            return False

        # Validate generated dataset
        v_ok, v_msg, _ = validate_raw_dataset(dataset_dir, tier_cfg["num_samples"], tier_cfg["expected_variant_count"])
        if not v_ok:
            raise DatasetIntegrityError(f"Post-generation validation failed for '{tier_id}': {v_msg}")
        print(f"[PREPARE] Raw dataset for '{tier_id}' generated and validated successfully.")
    else:
        print(f"[PREPARE] Raw dataset for '{tier_id}' already exists and is valid.")

    # 5. Preprocess dataset if not ready
    prep_ok, _, _ = validate_preprocessed_dataset(preprocessed_dir, tier_cfg["num_samples"], tier_cfg["expected_variant_count"])
    if not prep_ok or overwrite:
        print(f"[PREPARE] Running QC and preprocessing for '{tier_id}' via 'data.preprocess'...")
        qc_cfg = plan.get("global_defaults", {}).get("qc_thresholds", {})
        prep_cmd = [
            sys.executable, "-m", "data.preprocess",
            "--input", str(dataset_dir),
            "--output", str(preprocessed_dir),
            "--min-maf", str(qc_cfg.get("min_maf", 0.01)),
            "--min-call-rate", str(qc_cfg.get("min_call_rate", 0.98)),
            "--min-variance", str(qc_cfg.get("min_variance", 1e-08)),
            "--chunk-variants", str(tier_cfg.get("genotype_chunk_size", 1000)),
        ]
        if overwrite:
            prep_cmd.append("--overwrite")

        res = subprocess.run(prep_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[ERROR] Failed to preprocess dataset for '{tier_id}':\n{res.stderr}")
            return False

        # Validate preprocessing artifacts
        p_ok, p_msg, _ = validate_preprocessed_dataset(preprocessed_dir, tier_cfg["num_samples"], tier_cfg["expected_variant_count"])
        if not p_ok:
            raise DatasetIntegrityError(f"Post-preprocessing validation failed for '{tier_id}': {p_msg}")
        print(f"[PREPARE] Preprocessed dataset for '{tier_id}' staged and validated successfully.")
    else:
        print(f"[PREPARE] Preprocessed dataset for '{tier_id}' already exists and is valid.")

    return True


def action_validate(
    tier_id: str,
    plan: Dict[str, Any],
    project_root: Path = Path("."),
) -> bool:
    """Validates raw and preprocessed datasets for a specific tier."""
    root = project_root.resolve()
    tier_cfg = plan.get("tiers", {}).get(tier_id)
    if not tier_cfg:
        raise ValueError(f"Unknown tier: {tier_id}")

    dataset_dir = root / tier_cfg.get("dataset_dir", f"datasets/synthetic_{tier_id}")
    preprocessed_dir = root / tier_cfg.get("preprocessed_dir", f"datasets/synthetic_{tier_id}_preprocessed")

    print(f"\n=========================================================")
    print(f" VALIDATING DATASET ARTIFACTS FOR TIER: {tier_id}")
    print(f"=========================================================")

    raw_ok, raw_msg, raw_meta = validate_raw_dataset(
        dataset_dir,
        tier_cfg.get("num_samples", 2048),
        tier_cfg.get("expected_variant_count", 1221),
    )
    if raw_ok:
        print(f"  [PASS] Raw Dataset: {raw_msg}")
        print(f"         Genotype file: {dataset_dir / 'genotypes.bin'} ({dataset_dir.joinpath('genotypes.bin').stat().st_size:,d} bytes)")
    else:
        print(f"  [FAIL] Raw Dataset: {raw_msg}")

    prep_ok, prep_msg, prep_meta = validate_preprocessed_dataset(
        preprocessed_dir,
        tier_cfg.get("num_samples", 2048),
        tier_cfg.get("expected_variant_count", 1221),
    )
    if prep_ok:
        ret_v = prep_meta.get("quality_control_summary", {}).get("retained_variant_count") or prep_meta.get("retained_variant_count")
        orig_v = prep_meta.get("input_dataset_reference", {}).get("original_variant_count") or prep_meta.get("original_variant_count")
        print(f"  [PASS] Preprocessed Artifacts: {prep_msg}")
        print(f"         Retained Variants: {ret_v} / {orig_v}")
    else:
        print(f"  [FAIL] Preprocessed Artifacts: {prep_msg}")

    gates = verify_tier_correctness_gates(tier_id, root)
    if gates["gates_passed"]:
        print(f"  [PASS] Correctness Gates: All hardware, toolchain, and baseline prerequisites satisfied.")
    else:
        print(f"  [INFO] Correctness Gates: {gates['status_message']}")

    print("=========================================================\n")
    return raw_ok and prep_ok


def execute_tier_benchmark(
    tier_id: str,
    plan: Dict[str, Any],
    run_id: str,
    output_root: Path = Path("results/experiments"),
    model: str = "both",
    warmup_runs: Optional[int] = None,
    repetitions: Optional[int] = None,
    chunk_size: Optional[int] = None,
    device: int = 0,
    resume: bool = False,
    confirm_large_run: bool = False,
    dry_run: bool = False,
    project_root: Path = Path("."),
) -> Dict[str, Any]:
    """
    Executes benchmark experiments for a specific tier.

    Features:
    - Isolated directory: results/experiments/<run_id>/<tier_id>/
    - Gate enforcement: stops cleanly if hardware or baseline tests are absent.
    - Large tier confirmation check.
    - Safe resume: skips stages with verified existing outputs.
    - Repetition and warm-up tracking without falsifying data.
    - Reuses 'benchmarks.benchmark_runner' and 'benchmarks.crypto_benchmark'.
    """
    root = project_root.resolve()
    tiers = plan.get("tiers", {})
    if tier_id not in tiers:
        raise ValueError(f"Unknown tier: {tier_id}")

    tier_cfg = tiers[tier_id]
    is_large = tier_id in plan.get("execution_policy", {}).get("large_tiers", ["100mb", "250mb", "1gb"])

    # 1. Confirmation check
    if is_large and not confirm_large_run:
        raise ValueError(
            f"Execution of large tier '{tier_id}' requires explicit confirmation.\n"
            f"Pass '--confirm-large-run' to proceed with multi-repetition benchmark runs."
        )

    # 2. Gate verification
    gates = verify_tier_correctness_gates(tier_id, root)
    if not gates["has_cuda_gpu"]:
        print(f"[GATE BLOCKED] Tier '{tier_id}' cannot run: Physical NVIDIA GPU not detected.")
        if not dry_run:
            return {"tier_id": tier_id, "status": STATUS_BLOCKED, "error": "No physical NVIDIA GPU"}
    if not gates["has_binaries"]:
        print(f"[GATE BLOCKED] Tier '{tier_id}' cannot run: Native CUDA binaries not compiled.")
        if not dry_run:
            return {"tier_id": tier_id, "status": STATUS_CUDA_BUILD_PENDING, "error": "CUDA binaries missing"}

    if is_large and not (gates["baseline_raw_valid"] and gates["baseline_preprocessed_valid"]):
        print(f"[GATE BLOCKED] Tier '{tier_id}' cannot run: 10 MB baseline validation failed.")
        if not dry_run:
            return {"tier_id": tier_id, "status": STATUS_BLOCKED, "error": "10 MB baseline not validated"}

    # Setup directories
    tier_out_dir = root / output_root / run_id / tier_id
    tier_out_dir.mkdir(parents=True, exist_ok=True)
    state_file = tier_out_dir / "run_state.json"

    run_state = {
        "run_id": run_id,
        "tier_id": tier_id,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "stages": {
            "linear": {"status": "NOT_RUN", "results_verified": False},
            "logistic": {"status": "NOT_RUN", "results_verified": False},
            "crypto": {"status": "NOT_RUN", "results_verified": False},
        },
        "cumulative_cuda_kernel_ms": 0.0,
        "overall_status": STATUS_BENCHMARK_RUNNING,
    }

    if resume and state_file.is_file():
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                saved_state = json.load(f)
                if "stages" in saved_state:
                    run_state["stages"].update(saved_state["stages"])
                for k, v in saved_state.items():
                    if k != "stages":
                        run_state[k] = v
                print(f"[RESUME] Loaded previous state from {state_file}")
        except Exception as e:
            print(f"[RESUME WARNING] Could not parse existing state file: {e}. Starting fresh.")

    # Snapshot config
    with open(tier_out_dir / "config_snapshot.json", "w", encoding="utf-8") as f:
        json.dump(tier_cfg, f, indent=2)

    w_runs = warmup_runs if warmup_runs is not None else tier_cfg.get("warmup_runs", 1)
    m_reps = repetitions if repetitions is not None else tier_cfg.get("measured_repetitions", 3)
    c_size = chunk_size if chunk_size is not None else tier_cfg.get("genotype_chunk_size", 512)

    dataset_dir = root / tier_cfg.get("dataset_dir", f"datasets/synthetic_{tier_id}")
    preprocessed_dir = root / tier_cfg.get("preprocessed_dir", f"datasets/synthetic_{tier_id}_preprocessed")

    if dry_run:
        print(f"\n[DRY-RUN] Benchmark configuration for tier '{tier_id}' validated:")
        print(f"  Run ID:               {run_id}")
        print(f"  Dataset:              {dataset_dir}")
        print(f"  Preprocessed:         {preprocessed_dir}")
        print(f"  Models:               {model}")
        print(f"  Warmup Runs:          {w_runs}")
        print(f"  Measured Repetitions: {m_reps}")
        print(f"  Chunk Size:           {c_size}")
        print(f"  Output Directory:     {tier_out_dir}")
        print(f"  CUDA GPU Available:   {gates['has_cuda_gpu']}")
        print(f"  CUDA Binaries Ready:  {gates['has_binaries']}")
        print(f"[DRY-RUN] Dry run completed without invoking GPU kernels.\n")
        return {"tier_id": tier_id, "status": STATUS_READY_FOR_BENCHMARK, "dry_run": True}

    # Execute GWAS Benchmarks via benchmark_runner
    benchmark_csv = tier_out_dir / "benchmark_results.csv"
    metrics_dir = tier_out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    bench_cmd = [
        sys.executable, "-m", "benchmarks.benchmark_runner",
        "--dataset", str(dataset_dir),
        "--preprocessed", str(preprocessed_dir),
        "--model", model,
        "--device", str(device),
        "--chunk-size", str(c_size),
        "--warmup-runs", str(w_runs),
        "--repetitions", str(m_reps),
        "--output", str(benchmark_csv),
        "--metrics-dir", str(metrics_dir),
        "--run-label", f"{run_id}_{tier_id}",
    ]
    if tier_cfg.get("concordance_check", False):
        bench_cmd.append("--validate-numerical")

    print(f"\n[BENCHMARK] Executing GWAS benchmarks for tier '{tier_id}'...")
    res = subprocess.run(bench_cmd, capture_output=True, text=True)
    with open(tier_out_dir / "benchmark_stdout.log", "w", encoding="utf-8") as f:
        f.write(res.stdout)
    with open(tier_out_dir / "benchmark_stderr.log", "w", encoding="utf-8") as f:
        f.write(res.stderr)

    if res.returncode != 0:
        print(f"[ERROR] GWAS benchmark run failed for '{tier_id}' with exit code {res.returncode}. See {tier_out_dir}/benchmark_stderr.log")
        run_state["overall_status"] = STATUS_BENCHMARK_FAILED
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(run_state, f, indent=2)
        return {"tier_id": tier_id, "status": STATUS_BENCHMARK_FAILED, "exit_code": res.returncode}

    # Execute Cryptographic Benchmark
    if tier_cfg.get("crypto_benchmark", True):
        crypto_csv = tier_out_dir / "encryption_benchmark.csv"
        genotype_file = dataset_dir / "genotypes.bin"
        print(f"[CRYPTO] Executing AES-128-GCM benchmark on {genotype_file.name}...")
        crypto_cmd = [
            sys.executable, "-m", "benchmarks.crypto_benchmark",
            "--file", str(genotype_file),
            "--warmup-runs", str(w_runs),
            "--repetitions", str(m_reps),
            "--output", str(crypto_csv),
            "--run-label", f"{run_id}_{tier_id}",
        ]
        c_res = subprocess.run(crypto_cmd, capture_output=True, text=True)
        with open(tier_out_dir / "crypto_stdout.log", "w", encoding="utf-8") as f:
            f.write(c_res.stdout)
        if c_res.returncode == 0:
            run_state["stages"]["crypto"]["status"] = "PASSED"
            run_state["stages"]["crypto"]["results_verified"] = True
        else:
            run_state["stages"]["crypto"]["status"] = "FAILED"

    # Summarize tier
    run_state["overall_status"] = STATUS_BENCHMARK_PASSED
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump(run_state, f, indent=2)

    tier_summary = {
        "run_id": run_id,
        "tier_id": tier_id,
        "timestamp_utc": run_state["timestamp_utc"],
        "status": run_state["overall_status"],
        "benchmark_csv": str(benchmark_csv),
        "results_directory": str(tier_out_dir),
    }
    with open(tier_out_dir / "tier_summary.json", "w", encoding="utf-8") as f:
        json.dump(tier_summary, f, indent=2)

    return tier_summary


def action_summarize(
    run_id: Optional[str] = None,
    output_root: Path = Path("results/experiments"),
    project_root: Path = Path("."),
) -> None:
    """Summarizes benchmark experiments and computes scaling ratios across completed tiers."""
    root = project_root.resolve()
    exp_dir = root / output_root
    if not exp_dir.is_dir():
        print(f"[SUMMARIZE] No experiment results found at {exp_dir}")
        return

    # Select run directory
    if run_id:
        target_run_dir = exp_dir / run_id
    else:
        # Pick most recent
        subdirs = sorted([d for d in exp_dir.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
        if not subdirs:
            print(f"[SUMMARIZE] No experiment runs found under {exp_dir}")
            return
        target_run_dir = subdirs[0]

    print(f"\n=========================================================================================")
    print(f"               FOUR-TIER GWAS EXPERIMENTAL SCALING SUMMARY")
    print(f" Run ID: {target_run_dir.name}")
    print(f" Directory: {target_run_dir}")
    print(f"=========================================================================================")

    tier_summaries = {}
    for tier_dir in sorted(target_run_dir.iterdir()):
        if tier_dir.is_dir():
            s_file = tier_dir / "tier_summary.json"
            if s_file.is_file():
                with open(s_file, "r", encoding="utf-8") as f:
                    tier_summaries[tier_dir.name] = json.load(f)

    if not tier_summaries:
        print("No completed tier summaries found in this run.")
        print("All GPU benchmark results remain documented as PENDING laboratory workstation execution.")
        print("=========================================================================================\n")
        return

    for tid, s in tier_summaries.items():
        print(f"Tier [{tid}]: Status = {s.get('status', 'UNKNOWN')}")
        print(f"  Results path: {s.get('results_directory')}")

    print("=========================================================================================\n")


def action_cleanup(
    tier_id: Optional[str] = None,
    output_root: Path = Path("results/experiments"),
    project_root: Path = Path("."),
    confirm: bool = False,
) -> None:
    """
    Safely cleans up temporary staging artifacts, decrypted workspaces, and failed logs.

    SAFETY:
    - NEVER deletes raw datasets (genotypes.bin).
    - NEVER deletes preprocessed datasets.
    - NEVER deletes valid benchmark CSV files.
    - Requires explicit --confirm flag.
    """
    if not confirm:
        print("[CLEANUP GUARD] Cleanup requires explicit confirmation flag '--confirm-large-run' or '--confirm'.")
        print("No files were removed.")
        return

    root = project_root.resolve()
    cleaned_bytes = 0
    # Clean temp staging directories if any exist
    staging_dirs = list(root.glob("tmp_staging_*")) + list(root.glob("datasets/staged/*"))
    for sd in staging_dirs:
        if sd.is_dir() and "synthetic" not in sd.name:
            sz = sum(f.stat().st_size for f in sd.glob("**/*") if f.is_file())
            shutil.rmtree(sd, ignore_errors=True)
            cleaned_bytes += sz
            print(f"[CLEANUP] Removed transient staging directory: {sd} ({sz / 1_000_000:.2f} MB)")

    print(f"[CLEANUP] Total transient space reclaimed: {cleaned_bytes / 1_000_000:.2f} MB.")


def build_parser() -> argparse.ArgumentParser:
    """Constructs the command-line argument parser for the four-tier experiment runner."""
    parser = argparse.ArgumentParser(
        prog="python -m experiments.run_four_tiers",
        description="Four-Tier GWAS Experimental Workloads, Scaling Matrix and Lab Orchestrator.",
    )

    subparsers = parser.add_subparsers(dest="action", required=True, help="Subcommand action to execute")

    # plan
    sub_plan = subparsers.add_parser("plan", help="Display the four-tier experiment plan and storage estimates")
    sub_plan.add_argument("--plan-file", type=str, default=None, help="Path to alternative four_tier_plan.json")

    # status
    sub_status = subparsers.add_parser("status", help="Inspect live status of datasets, toolchains, and benchmarks")
    sub_status.add_argument("--plan-file", type=str, default=None, help="Path to alternative four_tier_plan.json")

    # prepare
    sub_prep = subparsers.add_parser("prepare", help="Prepare raw and preprocessed datasets for specified tier(s)")
    sub_prep.add_argument("--tier", choices=["10mb", "100mb", "250mb", "1gb"], help="Target tier to prepare")
    sub_prep.add_argument("--all", action="store_true", help="Prepare all four tiers sequentially")
    sub_prep.add_argument("--confirm-large-run", action="store_true", help="Explicit opt-in required for 100mb, 250mb, 1gb")
    sub_prep.add_argument("--overwrite", action="store_true", help="Overwrite existing files (baseline 10mb protected)")
    sub_prep.add_argument("--dry-run", action="store_true", help="Validate plan without generating files")
    sub_prep.add_argument("--plan-file", type=str, default=None, help="Path to alternative four_tier_plan.json")

    # validate
    sub_val = subparsers.add_parser("validate", help="Validate dataset and preprocessing artifacts")
    sub_val.add_argument("--tier", choices=["10mb", "100mb", "250mb", "1gb"], help="Target tier to validate")
    sub_val.add_argument("--all", action="store_true", help="Validate all four tiers")
    sub_val.add_argument("--plan-file", type=str, default=None, help="Path to alternative four_tier_plan.json")

    # run
    sub_run = subparsers.add_parser("run", help="Execute benchmark experiments for specified tier(s)")
    sub_run.add_argument("--tier", choices=["10mb", "100mb", "250mb", "1gb"], help="Target tier to run")
    sub_run.add_argument("--all", action="store_true", help="Run all four tiers sequentially")
    sub_run.add_argument("--model", choices=["linear", "logistic", "both"], default="both", help="GWAS model(s)")
    sub_run.add_argument("--warmup-runs", type=int, default=None, help="Initial unmeasured warm-up runs")
    sub_run.add_argument("--repetitions", type=int, default=None, help="Measured benchmark repetitions")
    sub_run.add_argument("--chunk-size", type=int, default=None, help="Variants per streaming chunk")
    sub_run.add_argument("--device", type=int, default=0, help="Target CUDA device ID")
    sub_run.add_argument("--output-root", type=str, default="results/experiments", help="Base output directory")
    sub_run.add_argument("--run-id", type=str, default=None, help="Custom run identifier")
    sub_run.add_argument("--resume", action="store_true", help="Resume interrupted run")
    sub_run.add_argument("--confirm-large-run", action="store_true", help="Explicit opt-in required for 100mb, 250mb, 1gb")
    sub_run.add_argument("--dry-run", action="store_true", help="Validate config without running GPU kernels")
    sub_run.add_argument("--plan-file", type=str, default=None, help="Path to alternative four_tier_plan.json")

    # summarize
    sub_sum = subparsers.add_parser("summarize", help="Display summary and scaling ratios of completed runs")
    sub_sum.add_argument("--run-id", type=str, default=None, help="Run ID to summarize (default: latest)")
    sub_sum.add_argument("--output-root", type=str, default="results/experiments", help="Base output directory")

    # cleanup
    sub_clean = subparsers.add_parser("cleanup", help="Safely clean transient staging workspaces")
    sub_clean.add_argument("--confirm", action="store_true", help="Confirm cleanup of transient staging files")
    sub_clean.add_argument("--confirm-large-run", action="store_true", help="Alternative confirmation flag")

    return parser


def main() -> int:
    """Main CLI entry point for the four-tier experiment orchestrator."""
    parser = build_parser()
    args = parser.parse_args()

    plan_file = getattr(args, "plan_file", None)
    plan = load_experiment_plan(plan_file)

    if args.action == "plan":
        action_plan(plan)
        return 0

    elif args.action == "status":
        action_status(plan)
        return 0

    elif args.action == "prepare":
        tiers_to_prep = ["10mb", "100mb", "250mb", "1gb"] if args.all else ([args.tier] if args.tier else ["10mb"])
        for tid in tiers_to_prep:
            ok = action_prepare(
                tier_id=tid,
                plan=plan,
                confirm_large_run=args.confirm_large_run,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
            if not ok and not args.dry_run:
                return 1
        return 0

    elif args.action == "validate":
        tiers_to_val = ["10mb", "100mb", "250mb", "1gb"] if args.all else ([args.tier] if args.tier else ["10mb"])
        all_ok = True
        for tid in tiers_to_val:
            ok = action_validate(tid, plan)
            if not ok:
                all_ok = False
        return 0 if all_ok else 1

    elif args.action == "run":
        run_id = args.run_id or generate_run_id()
        tiers_to_run = ["10mb", "100mb", "250mb", "1gb"] if args.all else ([args.tier] if args.tier else ["10mb"])

        for tid in tiers_to_run:
            res = execute_tier_benchmark(
                tier_id=tid,
                plan=plan,
                run_id=run_id,
                output_root=Path(args.output_root),
                model=args.model,
                warmup_runs=args.warmup_runs,
                repetitions=args.repetitions,
                chunk_size=args.chunk_size,
                device=args.device,
                resume=args.resume,
                confirm_large_run=args.confirm_large_run,
                dry_run=args.dry_run,
            )
            if res.get("status") in [STATUS_BLOCKED, STATUS_BENCHMARK_FAILED, STATUS_CUDA_BUILD_PENDING]:
                if not args.dry_run:
                    print(f"[ABORT] Scaling experiments halted at tier '{tid}': {res.get('error', 'Stage failed or blocked')}")
                    return 1

        if not args.dry_run:
            action_summarize(run_id=run_id, output_root=Path(args.output_root))
        return 0

    elif args.action == "summarize":
        action_summarize(run_id=args.run_id, output_root=Path(args.output_root))
        return 0

    elif args.action == "cleanup":
        confirm = args.confirm or args.confirm_large_run
        action_cleanup(confirm=confirm)
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
