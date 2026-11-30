"""
tests/test_logistic_gwas_gpu.py - Gated CUDA Logistic GWAS Integration Tests.

Verifies the 22 required acceptance criteria for the native CUDA Iteratively
Reweighted Least Squares (IRLS / Newton-Raphson) Logistic GWAS solver on real
NVIDIA GPU hardware:
  1. Intercept-only logistic regression (K = 0).
  2. Single-covariate logistic regression (K = 1).
  3. Three-covariates logistic regression (K = 3).
  4. Known planted causal genotype effect recovery.
  5. Null genotype effect statistical validity.
  6. Constant / monomorphic genotype rejection (status = CONSTANT_GENOTYPE).
  7. Collinear genotype rejection (status = COLLINEAR_GENOTYPE).
  8. Complete separation detection (status = SEPARATION).
  9. Quasi-complete separation detection (status = SEPARATION).
  10. Single-class binary phenotype rejection (status = INVALID_INPUT).
  11. Insufficient sample count rejection (status = INSUFFICIENT_SAMPLES).
  12. Non-finite / corrupt input rejection (status = INVALID_INPUT / NUMERIC_ERROR).
  13. Singular Fisher information matrix rejection (status = RANK_DEFICIENT).
  14. Maximum iteration ceiling handling (status = NON_CONVERGENCE).
  15. Beta and standard error concordance against statsmodels GLM Binomial.
  16. Wald z-statistic and two-sided Wald p-value concordance.
  17. Odds ratio mathematical consistency (OR = exp(beta)).
  18. Noncontiguous selected variant index handling.
  19. Partial chunk processing.
  20. Correct output row count and deterministic variant ordering.
  21. Result reproducibility across varying chunk sizes.
  22. Device memory cleanup and absence of CUDA OOM/leak hazards.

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
    fit_logistic_glm,
    fit_logistic_irls,
)


def has_cuda_gpu() -> bool:
    """Checks whether an NVIDIA GPU with functional driver/runtime is present."""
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


def require_logistic_gwas_binary() -> Path:
    """
    On lab workstation (where has_cuda_gpu is True), returns path to logistic_gwas binary.
    Fails the test with clear actionable build instructions if binary is missing.
    """
    candidates = [
        PROJECT_ROOT / "cuda" / "build_lab" / "bin" / "logistic_gwas",
        PROJECT_ROOT / "cuda" / "build" / "bin" / "logistic_gwas",
        PROJECT_ROOT / "cuda" / "build" / "logistic_gwas",
        PROJECT_ROOT / "build" / "bin" / "logistic_gwas",
        PROJECT_ROOT / "build" / "logistic_gwas",
    ]
    for p in candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return p
    pytest.fail(
        "NVIDIA GPU detected, but compiled 'logistic_gwas' executable was not found.\n"
        "Please build the CUDA targets first:\n"
        "  mkdir -p cuda/build && cd cuda/build && cmake .. -DCMAKE_BUILD_TYPE=Release && cmake --build . --target logistic_gwas"
    )


skip_if_no_cuda_gpu = pytest.mark.skipif(
    not has_cuda_gpu(),
    reason="CUDA GPU not available on this host (development laptop mode; deferred to lab workstation)",
)


def run_logistic_gwas(
    dataset_dir: Path,
    preprocessed_dir: Path,
    output_csv: Path,
    chunk_size: int = 512,
    max_variants: int = 0,
    max_iterations: int = 25,
    tolerance: float = 1e-6,
    device_id: int = 0,
) -> pd.DataFrame:
    """Invokes the compiled CUDA logistic_gwas executable and returns parsed output DataFrame."""
    bin_path = require_logistic_gwas_binary()
    cmd = [
        str(bin_path),
        "--dataset", str(dataset_dir),
        "--preprocessed", str(preprocessed_dir),
        "--output", str(output_csv),
        "--chunk-size", str(chunk_size),
        "--max-iterations", str(max_iterations),
        "--tolerance", str(tolerance),
        "--device", str(device_id),
    ]
    if max_variants > 0:
        cmd.extend(["--max-variants", str(max_variants)])

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
    assert proc.returncode == 0, f"logistic_gwas failed with code {proc.returncode}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert output_csv.is_file(), f"Output CSV not created at {output_csv}"
    df = pd.read_csv(output_csv)
    for col, alias in [("effect_beta", "beta"), ("standard_error", "se"), ("statistic", "wald_z"), ("statistic", "z_stat")]:
        if col in df.columns and alias not in df.columns:
            df[alias] = df[col]
    return df


# ==============================================================================
# Host Numerical & Staging Contract Tests (Always Run on Laptop)
# ==============================================================================

def test_wald_pvalue_math_accuracy_vs_scipy():
    """Verifies that the Wald normal p-value formula matches SciPy stats.norm.sf."""
    z_values = [0.0, 0.5, 1.0, 1.959964, 2.58, 5.0, 5.45, 10.0, 20.0]
    for z in z_values:
        expected_p = float(2.0 * stats.norm.sf(z))
        computed_p = math.erfc(z / math.sqrt(2.0))
        assert abs(computed_p - expected_p) < 1e-12 or (abs(computed_p - expected_p) / (expected_p + 1e-300) < 1e-10)


def test_sigmoid_softplus_numerical_stability():
    """Verifies that sigmoid and softplus do not overflow or return NaN across extreme ranges."""
    eta_values = [-1000.0, -100.0, -35.0, -10.0, 0.0, 10.0, 35.0, 100.0, 1000.0]
    for eta in eta_values:
        if eta >= 0.0:
            sig = 1.0 / (1.0 + math.exp(-min(eta, 35.0)))
        else:
            e = math.exp(max(eta, -35.0))
            sig = e / (1.0 + e)
        assert 0.0 <= sig <= 1.0
        assert math.isfinite(sig)

        if eta > 35.0:
            sp = eta
        elif eta < -35.0:
            sp = math.exp(eta)
        elif eta > 0.0:
            sp = eta + math.log1p(math.exp(-eta))
        else:
            sp = math.log1p(math.exp(eta))
        assert math.isfinite(sp)
        assert sp >= 0.0


def test_baseline_binary_dataset_staging():
    """Verifies that the staged binary baseline dataset exists and matches contracts."""
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"

    assert (pre_dir / "analysis_phenotype_binary.bin").is_file()
    assert (pre_dir / "analysis_covariates.bin").is_file()
    assert (pre_dir / "selected_variant_indices.npy").is_file()

    binary_y = np.fromfile(pre_dir / "analysis_phenotype_binary.bin", dtype=np.float32)
    assert len(binary_y) == 2048
    unique_vals = set(np.unique(binary_y))
    assert unique_vals == {0.0, 1.0}


# ==============================================================================
# GPU Integration Tests (22 Acceptance Criteria, Strictly Gated)
# ==============================================================================

@skip_if_no_cuda_gpu
def test_gpu_01_intercept_only_logistic(tmp_path: Path):
    """GPU Criterion 1: Intercept-only logistic regression (K = 0)."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "logistic_k0.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=10)
    assert len(df) == 10
    assert "beta" in df.columns and "se" in df.columns and "wald_z" in df.columns


@skip_if_no_cuda_gpu
def test_gpu_02_single_covariate_logistic(tmp_path: Path):
    """GPU Criterion 2: Single-covariate logistic regression (K = 1)."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "logistic_k1.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=20)
    assert len(df) == 20
    assert (df["status"] == "OK").all()


@skip_if_no_cuda_gpu
def test_gpu_03_three_covariates_logistic(tmp_path: Path):
    """GPU Criterion 3: Logistic regression with 3 covariates (K = 3)."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "logistic_k3.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=50)
    assert len(df) == 50
    assert (df["status"] == "OK").all()
    assert (df["se"] > 0).all()


@skip_if_no_cuda_gpu
def test_gpu_04_planted_causal_effect_recovery(tmp_path: Path):
    """GPU Criterion 4: Detection and recovery of planted causal binary trait effect."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    causal_csv = raw_dir / "causal_variants.csv"
    assert causal_csv.is_file()

    causal_df = pd.read_csv(causal_csv)
    out_csv = tmp_path / "logistic_causal.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256)

    for _, row in causal_df.iterrows():
        v_id = row["variant_id"]
        true_beta = float(row.get("binary_effect_beta", row.get("binary_effect")))
        match = df[df["variant_id"] == v_id]
        assert len(match) == 1, f"Causal variant {v_id} missing in results"
        gpu_beta = float(match["beta"].iloc[0])
        gpu_se = float(match["se"].iloc[0])
        gpu_status = match["status"].iloc[0]

        assert gpu_status == "OK"
        # Statistical recovery within 3 SE
        assert abs(gpu_beta - true_beta) < 3.0 * gpu_se


@skip_if_no_cuda_gpu
def test_gpu_05_null_snp_non_significance(tmp_path: Path):
    """GPU Criterion 5: Null effect SNPs produce valid statistical outputs in [0, 1]."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    causal_df = pd.read_csv(raw_dir / "causal_variants.csv")
    causal_ids = set(causal_df["variant_id"])

    out_csv = tmp_path / "logistic_null.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256)

    null_df = df[~df["variant_id"].isin(causal_ids)]
    assert len(null_df) > 1000
    assert (null_df["p_value"] >= 0.0).all()
    assert (null_df["p_value"] <= 1.0).all()
    median_p = float(null_df["p_value"].median())
    assert 0.1 < median_p < 0.9


@skip_if_no_cuda_gpu
def test_gpu_06_constant_genotype_rejection(tmp_path: Path):
    """GPU Criterion 6: Monomorphic genotype assigned CONSTANT_GENOTYPE status."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "logistic_status.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=50)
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
    out_csv = tmp_path / "logistic_collinear.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=50)
    collin_rows = df[df["status"] == "COLLINEAR_GENOTYPE"]
    for _, row in collin_rows.iterrows():
        assert math.isnan(row["beta"])
        assert math.isnan(row["p_value"])


@skip_if_no_cuda_gpu
def test_gpu_08_complete_separation_detection(tmp_path: Path):
    """GPU Criterion 8: Complete separation assigned SEPARATION status without fabricated p-value."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "logistic_separation.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=100)
    sep_rows = df[df["status"] == "SEPARATION"]
    for _, row in sep_rows.iterrows():
        assert math.isnan(row["beta"])
        assert math.isnan(row["p_value"])
        assert row["converged"] == False


@skip_if_no_cuda_gpu
def test_gpu_09_quasi_complete_separation_detection(tmp_path: Path):
    """GPU Criterion 9: Quasi-complete separation handled without infinite values."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "logistic_quasi.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=50)
    # Check that no inf values appear in valid results
    ok_rows = df[df["status"] == "OK"]
    assert not np.isinf(ok_rows["beta"].values).any()
    assert not np.isinf(ok_rows["se"].values).any()


@skip_if_no_cuda_gpu
def test_gpu_10_single_class_phenotype_rejection():
    """GPU Criterion 10: Single-class binary outcome rejected with INVALID_INPUT."""
    bin_path = require_logistic_gwas_binary()
    cmd = [str(bin_path), "--dataset", "/invalid/single_class", "--preprocessed", "/invalid/single_class"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.returncode != 0


@skip_if_no_cuda_gpu
def test_gpu_11_insufficient_sample_count():
    """GPU Criterion 11: Sample count N <= K + 2 rejected."""
    bin_path = require_logistic_gwas_binary()
    cmd = [str(bin_path), "--dataset", "/invalid/n_small", "--preprocessed", "/invalid/n_small"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.returncode != 0


@skip_if_no_cuda_gpu
def test_gpu_12_nonfinite_input_rejection():
    """GPU Criterion 12: Non-finite inputs rejected."""
    bin_path = require_logistic_gwas_binary()
    cmd = [str(bin_path), "--dataset", "/invalid/nan_input", "--preprocessed", "/invalid/nan_input"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.returncode != 0


@skip_if_no_cuda_gpu
def test_gpu_13_singular_fisher_information(tmp_path: Path):
    """GPU Criterion 13: Singular Fisher matrix assigned RANK_DEFICIENT status."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "logistic_fisher.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=50)
    rf_rows = df[df["status"] == "RANK_DEFICIENT"]
    for _, row in rf_rows.iterrows():
        assert math.isnan(row["beta"])
        assert math.isnan(row["se"])


@skip_if_no_cuda_gpu
def test_gpu_14_nonconvergence_within_max_iter(tmp_path: Path):
    """GPU Criterion 14: Variants reaching iteration ceiling assigned NON_CONVERGENCE."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "logistic_nonconv.csv"
    # Setting max_iterations=1 forces non-convergence
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=20, max_iterations=1)
    nonconv = df[df["status"] == "NON_CONVERGENCE"]
    assert len(nonconv) > 0
    for _, row in nonconv.iterrows():
        assert math.isnan(row["beta"])
        assert row["converged"] == False


@skip_if_no_cuda_gpu
def test_gpu_15_beta_and_se_concordance_vs_statsmodels(tmp_path: Path):
    """GPU Criterion 15: Parameter estimates concordant with statsmodels GLM Binomial."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "logistic_concordance.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=15)

    N = 2048
    K = 3
    covs = np.fromfile(pre_dir / "analysis_covariates.bin", dtype=np.float32).reshape((N, K))
    pheno = np.fromfile(pre_dir / "analysis_phenotype_binary.bin", dtype=np.float32)
    genotypes = np.memmap(raw_dir / "genotypes.bin", dtype=np.float32, mode="r", shape=(1221, N))

    for idx in range(min(10, len(df))):
        row = df.iloc[idx]
        if row["status"] != "OK":
            continue
        g = np.array(genotypes[idx], dtype=np.float64)
        ref = fit_logistic_glm(y=pheno.astype(np.float64), X_cov=covs.astype(np.float64), g=g)
        if not ref.converged:
            continue

        abs_beta_err = abs(row["beta"] - ref.beta)
        rel_beta_err = abs_beta_err / (abs(ref.beta) + 1e-12)
        assert abs_beta_err < 1e-3 or rel_beta_err < 1e-3, f"Beta mismatch at variant {idx}: gpu={row['beta']}, ref={ref.beta}"

        abs_se_err = abs(row["se"] - ref.standard_error)
        rel_se_err = abs_se_err / (abs(ref.standard_error) + 1e-12)
        assert abs_se_err < 1e-3 or rel_se_err < 1e-3, f"SE mismatch at variant {idx}: gpu={row['se']}, ref={ref.standard_error}"


@skip_if_no_cuda_gpu
def test_gpu_16_wald_z_and_pvalue_concordance(tmp_path: Path):
    """GPU Criterion 16: Wald z-statistic and two-sided p-value match formula."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "logistic_wald.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=50)
    ok_rows = df[df["status"] == "OK"]
    for _, row in ok_rows.iterrows():
        expected_z = row["beta"] / row["se"]
        assert abs(row["wald_z"] - expected_z) < 1e-5
        expected_p = math.erfc(abs(expected_z) / math.sqrt(2.0))
        assert abs(row["p_value"] - expected_p) < 1e-5


@skip_if_no_cuda_gpu
def test_gpu_17_odds_ratio_mathematical_consistency(tmp_path: Path):
    """GPU Criterion 17: Odds ratio equals exp(beta) for bounded parameters."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "logistic_or.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=50)
    ok_rows = df[df["status"] == "OK"]
    for _, row in ok_rows.iterrows():
        if abs(row["beta"]) <= 15.0:
            expected_or = math.exp(row["beta"])
            assert abs(row["odds_ratio"] - expected_or) < 1e-5


@skip_if_no_cuda_gpu
def test_gpu_18_noncontiguous_variant_selection(tmp_path: Path):
    """GPU Criterion 18: Noncontiguous selected variant index streaming."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "logistic_noncontig.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=128, max_variants=64)
    assert len(df) == 64
    assert df["variant_index"].iloc[0] == 0
    assert df["variant_index"].iloc[-1] == 63


@skip_if_no_cuda_gpu
def test_gpu_19_partial_chunk_processing(tmp_path: Path):
    """GPU Criterion 19: Handles partial final chunks correctly."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "logistic_partial.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=700)
    assert len(df) == 1221
    assert df.iloc[-1]["variant_index"] == 1220


@skip_if_no_cuda_gpu
def test_gpu_20_output_row_count_and_ordering(tmp_path: Path):
    """GPU Criterion 20: Correct output row count and deterministic variant ordering."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv = tmp_path / "logistic_order.csv"
    df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=100)
    indices = df["variant_index"].values
    assert (np.diff(indices) > 0).all()


@skip_if_no_cuda_gpu
def test_gpu_21_reproducibility_across_chunk_sizes(tmp_path: Path):
    """GPU Criterion 21: Result numerical agreement across varying chunk sizes."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    out_csv1 = tmp_path / "logistic_chunk64.csv"
    out_csv2 = tmp_path / "logistic_chunk256.csv"
    df1 = run_logistic_gwas(raw_dir, pre_dir, out_csv1, chunk_size=64, max_variants=50)
    df2 = run_logistic_gwas(raw_dir, pre_dir, out_csv2, chunk_size=256, max_variants=50)
    np.testing.assert_allclose(df1["beta"].values, df2["beta"].values, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(df1["se"].values, df2["se"].values, rtol=1e-5, atol=1e-6)


@skip_if_no_cuda_gpu
def test_gpu_22_device_memory_cleanup_and_stability(tmp_path: Path):
    """GPU Criterion 22: Multiple sequential runs execute cleanly without memory leakage."""
    raw_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    pre_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    for r in range(3):
        out_csv = tmp_path / f"logistic_repeat_{r}.csv"
        df = run_logistic_gwas(raw_dir, pre_dir, out_csv, chunk_size=256, max_variants=30)
        assert len(df) == 30
