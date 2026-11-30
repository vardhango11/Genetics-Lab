"""
experiments/validate_tiers.py - Dataset, Preprocessing, Storage, and Correctness Validators.

Provides independent mathematical and integrity validators for four-tier GWAS
experiments, including decimal byte math, filesystem free-space preflight checks,
dataset and preprocessing manifest validation, and regression result checks.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from privacy.workflow import has_cuda_gpu


class InsufficientDiskSpaceError(RuntimeError):
    """Raised when available filesystem space is insufficient for dataset preparation or execution."""
    pass


class DatasetIntegrityError(ValueError):
    """Raised when a raw or preprocessed genomic dataset fails integrity checks."""
    pass


class CorrectnessGateError(RuntimeError):
    """Raised when scaling is attempted while correctness gates have failed or remain unverified."""
    pass


def calculate_expected_dimensions(
    target_size_mb: float,
    num_samples: int = 2048,
    bytes_per_dosage: int = 4,
) -> Tuple[int, int, int]:
    """
    Computes variant count M from target decimal megabytes and sample count N.

    Args:
        target_size_mb: Target logical genotype size in decimal megabytes (1 MB = 1,000,000 bytes).
        num_samples: Number of biological samples (N).
        bytes_per_dosage: Bytes per float32 dosage (default 4).

    Returns:
        Tuple of (expected_variant_count, target_bytes, actual_genotype_bytes).
    """
    target_bytes = int(target_size_mb * 1_000_000)
    bytes_per_variant = num_samples * bytes_per_dosage
    num_variants = max(1, round(target_bytes / bytes_per_variant))
    actual_genotype_bytes = num_variants * bytes_per_variant
    return num_variants, target_bytes, actual_genotype_bytes


def check_disk_space(
    target_path: Path | str,
    required_bytes: int,
    safety_reserve_bytes: int = 1024 * 1024 * 1024,
) -> Dict[str, Any]:
    """
    Checks if filesystem containing target_path has sufficient free space.

    Args:
        target_path: Path on the target filesystem.
        required_bytes: Estimated required bytes for the operation.
        safety_reserve_bytes: Safety margin in bytes (default 1 GiB).

    Returns:
        Dictionary with space availability details.
    """
    p = Path(target_path).resolve()
    # If path does not exist, check closest existing parent
    while not p.exists() and p != p.parent:
        p = p.parent

    usage = shutil.disk_usage(p)
    free_bytes = usage.free
    total_needed_bytes = required_bytes + safety_reserve_bytes
    has_sufficient_space = free_bytes >= total_needed_bytes

    return {
        "has_sufficient_space": has_sufficient_space,
        "free_bytes": free_bytes,
        "required_bytes": required_bytes,
        "safety_reserve_bytes": safety_reserve_bytes,
        "total_needed_bytes": total_needed_bytes,
        "free_mb": round(free_bytes / 1_000_000, 2),
        "needed_mb": round(total_needed_bytes / 1_000_000, 2),
        "mount_point": str(p),
    }


def estimate_tier_disk_usage(tier_cfg: Dict[str, Any]) -> int:
    """
    Computes a conservative estimate of required disk space in bytes for a tier.

    Includes:
    - Raw genotype matrix and CSV metadata.
    - Preprocessed covariates, phenotypes, indices, and QC tables.
    - Result CSVs and JSON metrics across models and repetitions.
    - Ephemeral staging workspace and cryptographic container overhead.
    """
    num_samples = tier_cfg.get("num_samples", 2048)
    expected_variants = tier_cfg.get("expected_variant_count", 1221)
    actual_genotype_bytes = tier_cfg.get("actual_genotype_bytes", expected_variants * num_samples * 4)
    repetitions = tier_cfg.get("measured_repetitions", 3) + tier_cfg.get("warmup_runs", 1)

    # Raw metadata: variants.csv (~35 bytes/row), samples.csv (~16 bytes/row), covariates (~37 bytes/row)
    raw_metadata_bytes = (expected_variants * 35) + (num_samples * 100) + 20_000

    # Preprocessed: covariates (N*K*4), phenotypes (2*N*4), indices (M*8), QC tables (~125 bytes/row)
    preprocessed_bytes = (num_samples * 3 * 4) + (num_samples * 8) + (expected_variants * 8) + (expected_variants * 85) + 50_000

    # Result CSVs: ~80 bytes per row per model per repetition
    models = tier_cfg.get("enabled_models", ["linear", "logistic"])
    result_bytes = len(models) * repetitions * (expected_variants * 80 + 10_000)

    # Ephemeral / container workspace multiplier (conservative 1.5x of raw genotype)
    workspace_reserve = int(actual_genotype_bytes * 1.5)

    total_estimate = actual_genotype_bytes + raw_metadata_bytes + preprocessed_bytes + result_bytes + workspace_reserve
    return total_estimate


def validate_raw_dataset(
    dataset_dir: Path | str,
    expected_samples: int = 2048,
    expected_variants: Optional[int] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Validates the structural integrity and dimensions of a raw synthetic genomic dataset.

    Returns:
        Tuple of (is_valid, message, manifest_dict).
    """
    dir_path = Path(dataset_dir)
    if not dir_path.is_dir():
        return False, f"Dataset directory not found: {dir_path}", {}

    manifest_path = dir_path / "dataset_manifest.json"
    if not manifest_path.is_file():
        return False, f"Dataset manifest missing: {manifest_path}", {}

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception as e:
        return False, f"Failed to parse manifest JSON: {e}", {}

    dim = manifest.get("dimensions", {})
    manifest_samples = dim.get("sample_count") or manifest.get("sample_count")
    manifest_variants = dim.get("variant_count") or manifest.get("variant_count")

    if manifest_samples != expected_samples:
        return False, f"Sample count mismatch in manifest: expected {expected_samples}, found {manifest_samples}", manifest

    if expected_variants is not None and manifest_variants != expected_variants:
        return False, f"Variant count mismatch in manifest: expected {expected_variants}, found {manifest_variants}", manifest

    # Check genotypes.bin size
    genotypes_path = dir_path / "genotypes.bin"
    if not genotypes_path.is_file():
        return False, f"genotypes.bin missing: {genotypes_path}", manifest

    actual_size = genotypes_path.stat().st_size
    expected_size = manifest_variants * manifest_samples * 4
    if actual_size != expected_size:
        return False, f"genotypes.bin file size mismatch: expected {expected_size} bytes, found {actual_size} bytes", manifest

    # Check required companion CSVs
    required_files = [
        ("samples.csv", manifest_samples + 1),
        ("variants.csv", manifest_variants + 1),
        ("covariates.csv", manifest_samples + 1),
        ("phenotypes.csv", manifest_samples + 1),
        ("causal_variants.csv", None),
    ]

    for filename, expected_lines in required_files:
        fp = dir_path / filename
        if not fp.is_file():
            return False, f"Required file missing: {filename}", manifest
        if expected_lines is not None:
            # Count lines
            with open(fp, "r", encoding="utf-8") as f:
                line_count = sum(1 for _ in f)
            if line_count != expected_lines:
                return False, f"Line count mismatch in {filename}: expected {expected_lines}, found {line_count}", manifest

    return True, "Raw dataset validated successfully", manifest


def validate_preprocessed_dataset(
    preprocessed_dir: Path | str,
    expected_samples: int = 2048,
    expected_original_variants: Optional[int] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Validates preprocessed dataset artifacts and staging binaries.

    Returns:
        Tuple of (is_valid, message, prep_manifest_dict).
    """
    dir_path = Path(preprocessed_dir)
    if not dir_path.is_dir():
        return False, f"Preprocessed directory not found: {dir_path}", {}

    manifest_path = dir_path / "preprocessing_manifest.json"
    if not manifest_path.is_file():
        return False, f"Preprocessing manifest missing: {manifest_path}", {}

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception as e:
        return False, f"Failed to parse preprocessing manifest JSON: {e}", {}

    in_ref = manifest.get("input_dataset_reference", {})
    qc_sum = manifest.get("quality_control_summary", {})
    staged = manifest.get("staged_analysis_buffers", {})

    orig_samples = in_ref.get("original_sample_count") or manifest.get("original_sample_count")
    orig_variants = in_ref.get("original_variant_count") or manifest.get("original_variant_count")
    retained_variants = qc_sum.get("retained_variant_count") or manifest.get("retained_variant_count")

    cov_shape = staged.get("covariates_shape", [orig_samples, 3])
    covariate_count = cov_shape[1] if len(cov_shape) > 1 else manifest.get("covariate_count", 3)

    if orig_samples != expected_samples:
        return False, f"Sample count mismatch in preprocessing manifest: expected {expected_samples}, found {orig_samples}", manifest

    if expected_original_variants is not None and orig_variants != expected_original_variants:
        return False, f"Original variant count mismatch: expected {expected_original_variants}, found {orig_variants}", manifest

    # Check analysis_covariates.bin: raw unstandardized float32 shape (N, K)
    cov_path = dir_path / "analysis_covariates.bin"
    if not cov_path.is_file():
        return False, f"analysis_covariates.bin missing: {cov_path}", manifest
    expected_cov_bytes = expected_samples * covariate_count * 4
    if cov_path.stat().st_size != expected_cov_bytes:
        return False, f"analysis_covariates.bin size mismatch: expected {expected_cov_bytes} bytes, found {cov_path.stat().st_size} bytes", manifest

    # Check continuous phenotype: (N,) float32
    pheno_cont = dir_path / "analysis_phenotype_continuous.bin"
    if not pheno_cont.is_file() or pheno_cont.stat().st_size != expected_samples * 4:
        return False, f"analysis_phenotype_continuous.bin missing or size mismatch", manifest

    # Check binary phenotype: (N,) float32
    pheno_bin = dir_path / "analysis_phenotype_binary.bin"
    if not pheno_bin.is_file() or pheno_bin.stat().st_size != expected_samples * 4:
        return False, f"analysis_phenotype_binary.bin missing or size mismatch", manifest

    # Check selected_variant_indices.npy
    indices_path = dir_path / "selected_variant_indices.npy"
    if not indices_path.is_file():
        return False, f"selected_variant_indices.npy missing: {indices_path}", manifest

    try:
        indices = np.load(indices_path)
        if len(indices) != retained_variants:
            return False, f"selected_variant_indices length ({len(indices)}) does not match retained count ({retained_variants})", manifest
    except Exception as e:
        return False, f"Failed to load selected_variant_indices.npy: {e}", manifest

    return True, "Preprocessed dataset validated successfully", manifest


def validate_regression_results(
    result_csv_path: Path | str,
    expected_retained_variants: int,
    model: str = "linear",
) -> Tuple[bool, str]:
    """
    Validates an output regression CSV file against expected variant counts and schema.
    """
    p = Path(result_csv_path)
    if not p.is_file():
        return False, f"Result CSV missing: {p}"

    if p.stat().st_size == 0:
        return False, f"Result CSV is empty: {p}"

    expected_cols = {
        "linear": ["variant_index", "rsid", "beta", "standard_error", "t_statistic", "p_value", "status"],
        "logistic": ["variant_index", "rsid", "beta", "standard_error", "z_statistic", "p_value", "odds_ratio", "status", "iterations"],
    }

    req_cols = expected_cols.get(model.lower(), expected_cols["linear"])

    try:
        with open(p, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = set(reader.fieldnames or [])

            # Check required concepts with canonical names and supported aliases
            has_id = ("variant_id" in fieldnames) or ("rsid" in fieldnames)
            has_idx = ("variant_index" in fieldnames)
            has_beta = ("effect_beta" in fieldnames) or ("beta" in fieldnames)
            has_se = ("standard_error" in fieldnames) or ("se" in fieldnames)
            has_stat = ("statistic" in fieldnames) or ("t_statistic" in fieldnames) or ("z_statistic" in fieldnames)
            has_pval = ("p_value" in fieldnames) or ("pval" in fieldnames)
            has_status = ("status" in fieldnames)

            if not (has_id and has_idx and has_beta and has_se and has_stat and has_pval and has_status):
                return False, f"Missing required regression columns in {p.name} (fields: {reader.fieldnames})"

            if model.lower() == "logistic":
                if "odds_ratio" not in fieldnames:
                    return False, f"Missing required logistic column 'odds_ratio' in {p.name}"

            row_count = 0
            for row in reader:
                row_count += 1
                status = row.get("status", "")
                if status == "OK":
                    try:
                        beta_val = row.get("effect_beta") or row.get("beta")
                        se_val = row.get("standard_error") or row.get("se")
                        pval_val = row.get("p_value") or row.get("pval")
                        beta = float(beta_val) if beta_val is not None else float("nan")
                        se = float(se_val) if se_val is not None else float("nan")
                        pval = float(pval_val) if pval_val is not None else float("nan")
                        if math.isnan(beta) or math.isnan(se) or math.isnan(pval):
                            return False, f"Row {row_count} has status OK but NaN statistics in {p.name}"
                    except ValueError:
                        return False, f"Row {row_count} has unparseable numeric values in {p.name}"

            if row_count != expected_retained_variants:
                return False, f"Row count mismatch in {p.name}: expected {expected_retained_variants}, found {row_count}"

    except Exception as e:
        return False, f"Failed reading result CSV {p}: {e}"

    return True, f"{model.capitalize()} regression results validated successfully"


def validate_metrics_json(metrics_json_path: Path | str, model: str = "linear") -> Tuple[bool, str]:
    """
    Validates a native CUDA metrics JSON file against Schema 1.0.
    """
    p = Path(metrics_json_path)
    if not p.is_file():
        return False, f"Metrics JSON missing: {p}"

    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        return False, f"Failed to parse metrics JSON: {e}"

    req_keys = [
        "schema_version", "model", "sample_count", "covariate_count",
        "retained_variants", "h2d_copy_gpu_ms", "kernel_execution_gpu_ms",
        "d2h_copy_gpu_ms", "staging_io_wall_ms", "serialization_wall_ms",
        "measurement_method"
    ]

    for k in req_keys:
        if k not in data:
            return False, f"Metrics JSON missing required key '{k}'"

    if data.get("schema_version") != "1.0":
        return False, f"Unexpected schema_version: {data.get('schema_version')}"

    if model.lower() == "logistic":
        if data.get("precomputation_gpu_ms") is not None:
            return False, f"Logistic GWAS precomputation_gpu_ms must be null, found {data.get('precomputation_gpu_ms')}"

    return True, "Metrics JSON validated successfully"


def verify_tier_correctness_gates(
    tier_id: str,
    project_root: Path | str = ".",
    candidate_bin_dirs: Optional[List[Path]] = None,
) -> Dict[str, Any]:
    """
    Verifies that all prerequisite correctness gates have passed before scaling to tier_id.

    Gates for scaling tiers (100mb, 250mb, 1gb):
    1. Physical NVIDIA hardware detected.
    2. Native CUDA binaries compiled and executable.
    3. 10 MB baseline dataset intact and verified.
    4. 10 MB preprocessed dataset intact and verified.
    """
    root = Path(project_root).resolve()
    has_gpu = has_cuda_gpu()

    # Search for binaries
    if candidate_bin_dirs is None:
        candidate_bin_dirs = [
            root / "cuda" / "build" / "bin",
            root / "cuda" / "build",
            root / "bin",
        ]

    linear_bin: Optional[Path] = None
    logistic_bin: Optional[Path] = None

    for d in candidate_bin_dirs:
        l_bin = d / "linear_gwas"
        log_bin = d / "logistic_gwas"
        if l_bin.is_file() and os.access(l_bin, os.X_OK):
            linear_bin = l_bin
        if log_bin.is_file() and os.access(log_bin, os.X_OK):
            logistic_bin = log_bin

    has_binaries = (linear_bin is not None) and (logistic_bin is not None)

    # Validate 10 MB baseline
    baseline_raw_ok, _, _ = validate_raw_dataset(root / "datasets" / "synthetic_10mb", 2048, 1221)
    baseline_prep_ok, _, _ = validate_preprocessed_dataset(root / "datasets" / "synthetic_10mb_preprocessed", 2048, 1221)

    is_scaling_tier = tier_id.lower() in ["100mb", "250mb", "1gb"]

    # All gates must pass for scaling tiers
    gates_passed = has_gpu and has_binaries and baseline_raw_ok and baseline_prep_ok

    status_message = "All correctness gates PASSED" if gates_passed else "Correctness gates FAILED"
    if not has_gpu:
        status_message = "BLOCKED: No physical NVIDIA GPU detected"
    elif not has_binaries:
        status_message = "BLOCKED: Native CUDA binaries not compiled or not executable"
    elif not (baseline_raw_ok and baseline_prep_ok):
        status_message = "BLOCKED: 10 MB baseline dataset or preprocessing invalid"

    return {
        "tier_id": tier_id,
        "is_scaling_tier": is_scaling_tier,
        "gates_passed": gates_passed,
        "has_cuda_gpu": has_gpu,
        "has_binaries": has_binaries,
        "linear_binary": str(linear_bin) if linear_bin else None,
        "logistic_binary": str(logistic_bin) if logistic_bin else None,
        "baseline_raw_valid": baseline_raw_ok,
        "baseline_preprocessed_valid": baseline_prep_ok,
        "status_message": status_message,
    }
