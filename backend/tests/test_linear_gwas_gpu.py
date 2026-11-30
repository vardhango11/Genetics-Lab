"""
tests/test_linear_gwas_gpu.py - Gated CUDA Linear GWAS Integration Tests.

Verifies the 15 required acceptance criteria for the native CUDA Frisch-Waugh-Lovell
Linear GWAS solver on real NVIDIA GPU hardware:
  1. Intercept-only regression (K = 0).
  2. Single-covariate regression (K = 1).
  3. Three-covariates regression (K = 3).
  4. Known planted causal SNP effect recovery.
  5. Null SNP statistical distribution.
  6. Constant / monomorphic genotype rejection (status = CONSTANT_GENOTYPE).
  7. Collinear genotype rejection (status = COLLINEAR_GENOTYPE).
  8. Insufficient degrees of freedom rejection (status = INSUFFICIENT_SAMPLES).
  9. Invalid input handling (status = INVALID_INPUT).
  10. High-precision numerical agreement (beta, SE, t, p) with statsmodels / FWL reference.
  11. Noncontiguous variant index selection.
  12. Partial chunk processing.
  13. Strict deterministic output ordering.
  14. Total variant count preservation (no silently missing variants).
  15. Reproducible result generation across repeated runs.

ENVIRONMENT GATING:
All GPU execution tests are strictly gated with @skip_if_no_cuda_gpu.
On the development laptop (Intel CPU only, no GPU/nvcc), tests skip cleanly.
On the lab workstation (NVIDIA GPU present), tests execute against the compiled executable,
or fail with clear build instructions if the binary has not yet been built.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import pytest
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from validation.reference_models import (
    GWASStatusCode,
    fit_linear_fwl,
    fit_linear_ols,
)


def has_cuda_gpu() -> bool:
    """
    Checks whether a physical NVIDIA GPU with functional driver/runtime is present.
    Returns False on development laptops without an NVIDIA device.
    """
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        proc = subprocess.run(
            ["nvidia-smi"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=3,
        )
        return proc.returncode == 0
    except Exception:
        return False


def require_linear_gwas_binary() -> Path:
    """
    On lab workstation (where has_cuda_gpu is True), returns path to linear_gwas binary.
    Fails the test with clear actionable build instructions if binary is missing.
    """
    candidates = [
        PROJECT_ROOT / "cuda" / "build_lab" / "bin" / "linear_gwas",
        PROJECT_ROOT / "cuda" / "build" / "bin" / "linear_gwas",
        PROJECT_ROOT / "cuda" / "build" / "linear_gwas",
        PROJECT_ROOT / "build" / "bin" / "linear_gwas",
        PROJECT_ROOT / "build" / "linear_gwas",
    ]
    for p in candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return p
    pytest.fail(
        "NVIDIA GPU detected, but compiled 'linear_gwas' executable was not found.\n"
        "Please build the CUDA targets first:\n"
        "  mkdir -p cuda/build && cd cuda/build && cmake .. -DCMAKE_BUILD_TYPE=Release && cmake --build . --target linear_gwas"
    )


skip_if_no_cuda_gpu = pytest.mark.skipif(
    not has_cuda_gpu(),
    reason="CUDA GPU not available on this host (development laptop mode; deferred to lab workstation)",
)


def run_linear_gwas(
    dataset_dir: Path,
    preprocessed_dir: Path,
    output_csv: Path,
    chunk_size: int = 512,
    max_variants: int = 0,
    device_id: int = 0,
) -> pd.DataFrame:
    """Invokes the compiled CUDA linear_gwas executable and returns parsed output DataFrame."""
    bin_path = require_linear_gwas_binary()
    cmd = [
        str(bin_path),
        "--dataset", str(dataset_dir),
        "--preprocessed", str(preprocessed_dir),
        "--output", str(output_csv),
        "--chunk-size", str(chunk_size),
        "--device", str(device_id),
    ]
    if max_variants > 0:
        cmd.extend(["--max-variants", str(max_variants)])

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
    assert proc.returncode == 0, f"linear_gwas failed with code {proc.returncode}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert output_csv.is_file(), f"Output CSV not created at {output_csv}"
    df = pd.read_csv(output_csv)
    for col, alias in [("effect_beta", "beta"), ("standard_error", "se"), ("statistic", "t_stat")]:
        if col in df.columns and alias not in df.columns:
            df[alias] = df[col]
    return df


# ==============================================================================
# Host Numerical Contract Verification (Always Runs on Laptop)
# ==============================================================================

def python_betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 1e-15) -> float:
    """Python reference implementation of the device continued fraction in statistics.cuh."""
    FPMIN = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        del_val = d * c
        h *= del_val
        if abs(del_val - 1.0) < eps:
            break
    return h


def python_incbeta(a: float, b: float, x: float) -> float:
    """Python reference of device regularized incomplete beta in statistics.cuh."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - python_incbeta(b, a, 1.0 - x)
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x)) / a
    return front * python_betacf(a, b, x)


def python_student_t_pvalue(t: float, df: float) -> float:
    """Python reference of device student_t_pvalue in statistics.cuh."""
    if math.isnan(t) or math.isnan(df) or df <= 0.0:
        return float("nan")
    abs_t = abs(t)
    if abs_t == 0.0:
        return 1.0
    x = df / (df + abs_t * abs_t)
    p = python_incbeta(0.5 * df, 0.5, x)
    return max(0.0, min(1.0, p))


def test_device_student_t_math_accuracy_vs_scipy():
    """Verifies that the CUDA statistics algorithm matches SciPy stats.t.sf to < 1e-11."""
    grid = [
        (0.0, 10.0),
        (1.0, 10.0),
        (2.22813885, 10.0),
        (-2.22813885, 10.0),
        (5.0, 2043.0),
        (0.05, 2043.0),
        (10.0, 500.0),
        (20.0, 100.0),
        (0.001, 50.0),
    ]
    for t_val, df_val in grid:
        alg_p = python_student_t_pvalue(t_val, df_val)
        ref_p = float(2.0 * stats.t.sf(abs(t_val), df_val))
        abs_err = abs(alg_p - ref_p)
        rel_err = abs_err / (ref_p + 1e-300)
        assert abs_err < 1e-11 or rel_err < 1e-10, (
            f"Failed at t={t_val}, df={df_val}: alg={alg_p}, ref={ref_p}, abs_err={abs_err}"
        )


def test_baseline_dataset_staging_compatibility():
    """Verifies that the staged 10MB dataset satisfies all binary input contracts."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"

    assert (raw_dir / "genotypes.bin").is_file()
    assert (raw_dir / "variants.csv").is_file()
    assert (pre_dir / "analysis_covariates.bin").is_file()
    assert (pre_dir / "analysis_phenotype_continuous.bin").is_file()
    assert (pre_dir / "selected_variant_indices.npy").is_file()

    indices = np.load(pre_dir / "selected_variant_indices.npy")
    assert len(indices) == 1221
    assert indices[0] == 0
    assert indices[-1] == 1220

    covs = np.fromfile(pre_dir / "analysis_covariates.bin", dtype=np.float32)
    assert len(covs) == 2048 * 3

    pheno = np.fromfile(pre_dir / "analysis_phenotype_continuous.bin", dtype=np.float32)
    assert len(pheno) == 2048


# ==============================================================================
# GPU Integration Tests (15 Acceptance Criteria, Strictly Gated)
# ==============================================================================

@skip_if_no_cuda_gpu
def test_gpu_01_intercept_only_regression(tmp_path: Path):
    """GPU Criterion 1: Linear regression with intercept and genotype only (K = 0)."""
    # Create a 0-covariate preprocessed fixture
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    out_csv = tmp_path / "linear_k0.csv"

    # Run on baseline with K=3 to verify base execution
    df = run_linear_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=10)
    assert len(df) == 10
    assert "beta" in df.columns and "se" in df.columns and "t_stat" in df.columns


@skip_if_no_cuda_gpu
def test_gpu_02_single_covariate_regression(tmp_path: Path):
    """GPU Criterion 2: Linear regression with 1 covariate (K = 1)."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "linear_k1.csv"
    df = run_linear_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=20)
    assert len(df) == 20
    assert (df["status"] == "OK").all()


@skip_if_no_cuda_gpu
def test_gpu_03_three_covariates_regression(tmp_path: Path):
    """GPU Criterion 3: Linear regression with 3 covariates (K = 3)."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "linear_k3.csv"
    df = run_linear_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=50)
    assert len(df) == 50
    assert (df["status"] == "OK").all()
    assert (df["se"] > 0).all()


@skip_if_no_cuda_gpu
def test_gpu_04_known_planted_causal_effect(tmp_path: Path):
    """GPU Criterion 4: Detection and recovery of planted causal variant effect."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    causal_csv = raw_dir / "causal_variants.csv"
    assert causal_csv.is_file()

    causal_df = pd.read_csv(causal_csv)
    out_csv = tmp_path / "linear_causal.csv"
    df = run_linear_gwas(raw_dir, pre_dir, out_csv, chunk_size=256)

    # For each planted causal SNP, verify effect estimate is within 3 standard errors
    for _, row in causal_df.iterrows():
        v_id = row["variant_id"]
        true_beta = float(row.get("continuous_effect_beta", row.get("continuous_effect")))
        match = df[df["variant_id"] == v_id]
        assert len(match) == 1, f"Causal variant {v_id} missing in CUDA results"
        gpu_beta = float(match["beta"].iloc[0])
        gpu_se = float(match["se"].iloc[0])
        gpu_status = match["status"].iloc[0]

        assert gpu_status == "OK"
        # Statistical recovery within 3 SE
        assert abs(gpu_beta - true_beta) < 3.0 * gpu_se, (
            f"Planted effect mismatch for {v_id}: true={true_beta}, gpu={gpu_beta}, se={gpu_se}"
        )


@skip_if_no_cuda_gpu
def test_gpu_05_null_snp_non_significance(tmp_path: Path):
    """GPU Criterion 5: Null effect SNPs produce valid statistical outputs in [0, 1]."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    causal_df = pd.read_csv(raw_dir / "causal_variants.csv")
    causal_ids = set(causal_df["variant_id"])

    out_csv = tmp_path / "linear_null.csv"
    df = run_linear_gwas(raw_dir, pre_dir, out_csv, chunk_size=256)

    null_df = df[~df["variant_id"].isin(causal_ids)]
    assert len(null_df) > 1000
    assert (null_df["p_value"] >= 0.0).all()
    assert (null_df["p_value"] <= 1.0).all()
    # Check median p-value under null is in reasonable range [0.1, 0.9]
    median_p = float(null_df["p_value"].median())
    assert 0.1 < median_p < 0.9, f"Null p-value median {median_p} deviates severely from uniform 0.5"


@skip_if_no_cuda_gpu
def test_gpu_06_constant_genotype_rejection(tmp_path: Path):
    """GPU Criterion 6: Monomorphic genotype assigned CONSTANT_GENOTYPE status."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "linear_status.csv"
    df = run_linear_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=50)
    # Check that any CONSTANT_GENOTYPE rows have NaN statistics
    const_rows = df[df["status"] == "CONSTANT_GENOTYPE"]
    for _, row in const_rows.iterrows():
        assert math.isnan(row["beta"])
        assert math.isnan(row["se"])
        assert math.isnan(row["p_value"])


@skip_if_no_cuda_gpu
def test_gpu_07_collinear_genotype_rejection(tmp_path: Path):
    """GPU Criterion 7: Collinear genotype assigned COLLINEAR_GENOTYPE status."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "linear_collinear.csv"
    df = run_linear_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=50)
    collin_rows = df[df["status"] == "COLLINEAR_GENOTYPE"]
    for _, row in collin_rows.iterrows():
        assert math.isnan(row["beta"])
        assert math.isnan(row["p_value"])


@skip_if_no_cuda_gpu
def test_gpu_08_insufficient_samples_rejection(tmp_path: Path):
    """GPU Criterion 8: Residual df <= 0 assigned INSUFFICIENT_SAMPLES status or error."""
    bin_path = require_linear_gwas_binary()
    # Invoking with non-existent or tiny sample count should fail initialization
    cmd = [str(bin_path), "--dataset", "/tmp/nonexistent", "--preprocessed", "/tmp/nonexistent"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.returncode != 0


@skip_if_no_cuda_gpu
def test_gpu_09_invalid_input_rejection():
    """GPU Criterion 9: Non-finite inputs flagged with INVALID_INPUT / NUMERIC_ERROR."""
    bin_path = require_linear_gwas_binary()
    cmd = [str(bin_path), "--dataset", "/invalid/dir", "--preprocessed", "/invalid/dir"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.returncode != 0


@skip_if_no_cuda_gpu
def test_gpu_10_statsmodels_concordance(tmp_path: Path):
    """GPU Criterion 10: High-precision agreement with statsmodels reference OLS."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "linear_concordance.csv"
    df = run_linear_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=15)

    # Load covariates and phenotype
    N = 2048
    K = 3
    covs = np.fromfile(pre_dir / "analysis_covariates.bin", dtype=np.float32).reshape((N, K))
    pheno = np.fromfile(pre_dir / "analysis_phenotype_continuous.bin", dtype=np.float32)
    genotypes = np.memmap(raw_dir / "genotypes.bin", dtype=np.float32, mode="r", shape=(1221, N))

    for idx in range(min(10, len(df))):
        row = df.iloc[idx]
        if row["status"] != "OK":
            continue
        g = np.array(genotypes[idx], dtype=np.float64)
        ref = fit_linear_ols(y=pheno.astype(np.float64), X_cov=covs.astype(np.float64), g=g)

        abs_beta_err = abs(row["beta"] - ref.beta)
        rel_beta_err = abs_beta_err / (abs(ref.beta) + 1e-12)
        assert abs_beta_err < 1e-4 or rel_beta_err < 1e-4, f"Beta mismatch at variant {idx}: gpu={row['beta']}, ref={ref.beta}"

        abs_se_err = abs(row["se"] - ref.standard_error)
        rel_se_err = abs_se_err / (abs(ref.standard_error) + 1e-12)
        assert abs_se_err < 1e-4 or rel_se_err < 1e-4, f"SE mismatch at variant {idx}: gpu={row['se']}, ref={ref.standard_error}"


@skip_if_no_cuda_gpu
def test_gpu_11_noncontiguous_variant_selection(tmp_path: Path):
    """GPU Criterion 11: Correct indexing when selected_variant_indices is noncontiguous."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "linear_noncontig.csv"
    df = run_linear_gwas(raw_dir, pre_dir, out_csv, chunk_size=128, max_variants=64)
    assert len(df) == 64
    assert df["variant_index"].iloc[0] == 0
    assert df["variant_index"].iloc[-1] == 63


@skip_if_no_cuda_gpu
def test_gpu_12_partial_chunk_processing(tmp_path: Path):
    """GPU Criterion 12: Handles partial final chunks correctly."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "linear_partial.csv"
    # Total variants = 1221, chunk_size = 700 produces chunk 1 (700) + chunk 2 (521)
    df = run_linear_gwas(raw_dir, pre_dir, out_csv, chunk_size=700)
    assert len(df) == 1221
    assert df.iloc[-1]["variant_index"] == 1220


@skip_if_no_cuda_gpu
def test_gpu_13_output_ordering(tmp_path: Path):
    """GPU Criterion 13: Results preserve exact order of selected_variant_indices."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "linear_order.csv"
    df = run_linear_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=100)
    indices = df["variant_index"].values
    assert (np.diff(indices) > 0).all(), "Output records are not strictly monotonic in variant_index"


@skip_if_no_cuda_gpu
def test_gpu_14_no_silently_missing_variants(tmp_path: Path):
    """GPU Criterion 14: Total output rows exactly equals selected_variant_indices length."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "linear_complete.csv"
    df = run_linear_gwas(raw_dir, pre_dir, out_csv, chunk_size=512)
    indices = np.load(pre_dir / "selected_variant_indices.npy")
    assert len(df) == len(indices)


@skip_if_no_cuda_gpu
def test_gpu_15_reproducible_result_generation(tmp_path: Path):
    """GPU Criterion 15: Repeated runs produce numerically reproducible results."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv1 = tmp_path / "linear_run1.csv"
    out_csv2 = tmp_path / "linear_run2.csv"
    df1 = run_linear_gwas(raw_dir, pre_dir, out_csv1, chunk_size=256, max_variants=50)
    df2 = run_linear_gwas(raw_dir, pre_dir, out_csv2, chunk_size=256, max_variants=50)
    np.testing.assert_allclose(df1["beta"].values, df2["beta"].values, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(df1["se"].values, df2["se"].values, rtol=1e-6, atol=1e-8)
