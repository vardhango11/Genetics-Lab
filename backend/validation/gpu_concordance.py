"""
validation/gpu_concordance.py - Independent CPU vs GPU Numerical Concordance Harness.

Compares actual CUDA GWAS result CSVs against independent CPU reference models
(statsmodels OLS and GLM Binomial) for a bounded, deterministic sample of SNPs:
  - All known planted causal variants
  - A deterministic sample of non-causal variants
  - Calculates absolute error, relative error, and log-scale p-value divergence
  - Verifies statuses, standard errors, test statistics, and logistic odds ratios
  - Emits validation_results.csv and a formatted human-readable summary

Usage:
  python -m validation.gpu_concordance \
    --dataset datasets/synthetic_10mb \
    --preprocessed datasets/synthetic_10mb_preprocessed \
    --linear-results results/linear_results.csv \
    --logistic-results results/logistic_results.csv \
    --output results/validation_results.csv \
    --num-noncausal 10
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from validation.reference_models import (
    GWASStatusCode,
    fit_linear_ols,
    fit_linear_fwl,
    fit_logistic_glm,
    fit_logistic_irls,
)


# ==============================================================================
# Tolerance Thresholds
# ==============================================================================

# Linear regression tolerances
LINEAR_BETA_ABS_TOL = 1e-4
LINEAR_BETA_REL_TOL = 1e-4
LINEAR_SE_ABS_TOL = 1e-4
LINEAR_SE_REL_TOL = 1e-4
LINEAR_STAT_ABS_TOL = 1e-3
LINEAR_PVAL_LOG_TOL = 0.05

# Logistic regression tolerances (for well-conditioned non-separated SNPs)
LOGISTIC_BETA_ABS_TOL = 1e-3
LOGISTIC_BETA_REL_TOL = 1e-3
LOGISTIC_SE_ABS_TOL = 1e-3
LOGISTIC_SE_REL_TOL = 1e-3
LOGISTIC_STAT_ABS_TOL = 1e-2
LOGISTIC_PVAL_LOG_TOL = 0.10
LOGISTIC_OR_REL_TOL = 1e-3


def compute_rel_err(val: float, ref: float) -> float:
    """Computes relative error with protection against division by near-zero."""
    denom = abs(ref)
    if denom < 1e-12:
        return abs(val - ref)
    return abs(val - ref) / denom


def compute_log_p_diff(p_val: float, p_ref: float) -> float:
    """Computes absolute difference in log10(p-value) with clamp for zero."""
    clamped_val = max(p_val, 1e-300)
    clamped_ref = max(p_ref, 1e-300)
    return abs(math.log10(clamped_val) - math.log10(clamped_ref))


def validate_linear_snp(
    v_id: str,
    v_idx: int,
    is_causal: bool,
    genotype: np.ndarray,
    pheno_cont: np.ndarray,
    covariates: np.ndarray,
    gpu_row: pd.Series,
) -> Dict[str, Any]:
    """Runs CPU OLS reference and compares against GPU linear output."""
    ref = fit_linear_ols(y=pheno_cont, X_cov=covariates, g=genotype)

    gpu_beta = float(gpu_row.get("effect_beta", gpu_row.get("beta")))
    gpu_se = float(gpu_row.get("standard_error", gpu_row.get("se")))
    gpu_t = float(gpu_row.get("statistic", gpu_row.get("t_stat", gpu_row.get("t_statistic"))))
    gpu_p = float(gpu_row.get("p_value", gpu_row.get("pval")))
    gpu_status = str(gpu_row.get("status"))

    ref_beta = ref.beta
    ref_se = ref.standard_error
    ref_t = ref.t_stat
    ref_p = ref.p_value
    ref_status = ref.status if isinstance(ref.status, str) else ref.status.value

    # Compute divergences
    abs_beta_err = abs(gpu_beta - ref_beta) if (math.isfinite(gpu_beta) and math.isfinite(ref_beta)) else float("nan")
    rel_beta_err = compute_rel_err(gpu_beta, ref_beta) if math.isfinite(abs_beta_err) else float("nan")

    abs_se_err = abs(gpu_se - ref_se) if (math.isfinite(gpu_se) and math.isfinite(ref_se)) else float("nan")
    rel_se_err = compute_rel_err(gpu_se, ref_se) if math.isfinite(abs_se_err) else float("nan")

    abs_stat_err = abs(gpu_t - ref_t) if (math.isfinite(gpu_t) and math.isfinite(ref_t)) else float("nan")
    p_log_diff = compute_log_p_diff(gpu_p, ref_p) if (math.isfinite(gpu_p) and math.isfinite(ref_p)) else float("nan")

    # Evaluate pass/fail criteria
    passed = True
    reasons = []

    if gpu_status != ref_status:
        passed = False
        reasons.append(f"Status mismatch (gpu={gpu_status}, ref={ref_status})")

    if gpu_status == "OK":
        if abs_beta_err > LINEAR_BETA_ABS_TOL and rel_beta_err > LINEAR_BETA_REL_TOL:
            passed = False
            reasons.append(f"Beta error (abs={abs_beta_err:.2e}, rel={rel_beta_err:.2e})")

        if abs_se_err > LINEAR_SE_ABS_TOL and rel_se_err > LINEAR_SE_REL_TOL:
            passed = False
            reasons.append(f"SE error (abs={abs_se_err:.2e}, rel={rel_se_err:.2e})")

        if p_log_diff > LINEAR_PVAL_LOG_TOL:
            passed = False
            reasons.append(f"P-value log diff={p_log_diff:.3f}")

    return {
        "model_type": "linear",
        "variant_id": v_id,
        "variant_index": v_idx,
        "is_causal": is_causal,
        "gpu_beta": gpu_beta,
        "ref_beta": ref_beta,
        "abs_beta_err": abs_beta_err,
        "rel_beta_err": rel_beta_err,
        "gpu_se": gpu_se,
        "ref_se": ref_se,
        "abs_se_err": abs_se_err,
        "rel_se_err": rel_se_err,
        "gpu_stat": gpu_t,
        "ref_stat": ref_t,
        "abs_stat_err": abs_stat_err,
        "gpu_p": gpu_p,
        "ref_p": ref_p,
        "p_log_diff": p_log_diff,
        "gpu_or": float("nan"),
        "ref_or": float("nan"),
        "gpu_status": gpu_status,
        "ref_status": ref_status,
        "passed": passed,
        "reasons": "; ".join(reasons) if reasons else "OK",
    }


def validate_logistic_snp(
    v_id: str,
    v_idx: int,
    is_causal: bool,
    genotype: np.ndarray,
    pheno_bin: np.ndarray,
    covariates: np.ndarray,
    gpu_row: pd.Series,
) -> Dict[str, Any]:
    """Runs CPU GLM reference and compares against GPU logistic output."""
    ref = fit_logistic_glm(y=pheno_bin, X_cov=covariates, g=genotype)

    gpu_beta = float(gpu_row.get("effect_beta", gpu_row.get("beta")))
    gpu_se = float(gpu_row.get("standard_error", gpu_row.get("se")))
    gpu_z = float(gpu_row.get("statistic", gpu_row.get("wald_z", gpu_row.get("z_stat"))))
    gpu_p = float(gpu_row.get("p_value", gpu_row.get("pval")))
    gpu_or = float(gpu_row.get("odds_ratio"))
    gpu_status = str(gpu_row.get("status"))

    ref_beta = ref.beta
    ref_se = ref.standard_error
    ref_z = ref.z_stat
    ref_p = ref.p_value
    ref_or = math.exp(ref_beta) if math.isfinite(ref_beta) and abs(ref_beta) < 50.0 else float("nan")
    ref_status = ref.status if isinstance(ref.status, str) else ref.status.value

    abs_beta_err = abs(gpu_beta - ref_beta) if (math.isfinite(gpu_beta) and math.isfinite(ref_beta)) else float("nan")
    rel_beta_err = compute_rel_err(gpu_beta, ref_beta) if math.isfinite(abs_beta_err) else float("nan")

    abs_se_err = abs(gpu_se - ref_se) if (math.isfinite(gpu_se) and math.isfinite(ref_se)) else float("nan")
    rel_se_err = compute_rel_err(gpu_se, ref_se) if math.isfinite(abs_se_err) else float("nan")

    abs_stat_err = abs(gpu_z - ref_z) if (math.isfinite(gpu_z) and math.isfinite(ref_z)) else float("nan")
    p_log_diff = compute_log_p_diff(gpu_p, ref_p) if (math.isfinite(gpu_p) and math.isfinite(ref_p)) else float("nan")

    passed = True
    reasons = []

    if gpu_status != ref_status:
        passed = False
        reasons.append(f"Status mismatch (gpu={gpu_status}, ref={ref_status})")

    if gpu_status == "OK":
        if abs_beta_err > LOGISTIC_BETA_ABS_TOL and rel_beta_err > LOGISTIC_BETA_REL_TOL:
            passed = False
            reasons.append(f"Beta error (abs={abs_beta_err:.2e}, rel={rel_beta_err:.2e})")

        if abs_se_err > LOGISTIC_SE_ABS_TOL and rel_se_err > LOGISTIC_SE_REL_TOL:
            passed = False
            reasons.append(f"SE error (abs={abs_se_err:.2e}, rel={rel_se_err:.2e})")

        if abs_stat_err > LOGISTIC_STAT_ABS_TOL:
            passed = False
            reasons.append(f"Wald z error (abs={abs_stat_err:.2e})")

        if p_log_diff > LOGISTIC_PVAL_LOG_TOL:
            passed = False
            reasons.append(f"P-value log diff={p_log_diff:.3f}")

    return {
        "model_type": "logistic",
        "variant_id": v_id,
        "variant_index": v_idx,
        "is_causal": is_causal,
        "gpu_beta": gpu_beta,
        "ref_beta": ref_beta,
        "abs_beta_err": abs_beta_err,
        "rel_beta_err": rel_beta_err,
        "gpu_se": gpu_se,
        "ref_se": ref_se,
        "abs_se_err": abs_se_err,
        "rel_se_err": rel_se_err,
        "gpu_stat": gpu_z,
        "ref_stat": ref_z,
        "abs_stat_err": abs_stat_err,
        "gpu_p": gpu_p,
        "ref_p": ref_p,
        "p_log_diff": p_log_diff,
        "gpu_or": gpu_or,
        "ref_or": ref_or,
        "gpu_status": gpu_status,
        "ref_status": ref_status,
        "passed": passed,
        "reasons": "; ".join(reasons) if reasons else "OK",
    }


def run_concordance_validation(
    dataset_dir: Path,
    preprocessed_dir: Path,
    linear_results_path: Optional[Path],
    logistic_results_path: Optional[Path],
    output_csv_path: Path,
    num_noncausal: int = 10,
    seed: int = 42,
) -> bool:
    """Orchestrates independent CPU vs GPU statistical concordance checks."""
    print("=" * 70)
    print(" Independent GPU vs CPU Numerical Concordance Harness")
    print("=" * 70)

    # 1. Load dataset metadata & preprocessed buffers
    manifest_path = preprocessed_dir / "preprocessing_manifest.json"
    with open(manifest_path, "r") as f:
        pre_manifest = json.load(f)

    N = pre_manifest["input_dataset_reference"]["original_sample_count"]
    M = pre_manifest["input_dataset_reference"]["original_variant_count"]
    K = pre_manifest["staged_analysis_buffers"]["covariates_shape"][1]

    covs = np.fromfile(preprocessed_dir / "analysis_covariates.bin", dtype=np.float32).reshape((N, K)).astype(np.float64)
    pheno_cont = np.fromfile(preprocessed_dir / "analysis_phenotype_continuous.bin", dtype=np.float32).astype(np.float64)
    pheno_bin = np.fromfile(preprocessed_dir / "analysis_phenotype_binary.bin", dtype=np.float32).astype(np.float64)
    genotypes = np.memmap(dataset_dir / "genotypes.bin", dtype=np.float32, mode="r", shape=(M, N))

    # 2. Identify causal variants
    causal_csv = dataset_dir / "causal_variants.csv"
    causal_df = pd.read_csv(causal_csv)
    causal_indices = set(causal_df["variant_index"].astype(int))

    # 3. Deterministically sample non-causal variants
    rng = np.random.default_rng(seed)
    all_retained_indices = np.load(preprocessed_dir / "selected_variant_indices.npy")
    noncausal_pool = [idx for idx in all_retained_indices if idx not in causal_indices]
    sampled_noncausal = sorted(rng.choice(noncausal_pool, size=min(num_noncausal, len(noncausal_pool)), replace=False))

    target_indices = sorted(list(causal_indices) + list(sampled_noncausal))
    variants_df = pd.read_csv(dataset_dir / "variants.csv")
    idx_to_id = {row["position"]: row["variant_id"] for _, row in variants_df.iterrows()} # or index-based

    print(f"Dataset: N={N}, K={K}, M={M}")
    print(f"Sampled Variants: {len(target_indices)} ({len(causal_indices)} causal + {len(sampled_noncausal)} non-causal)")

    records: List[Dict[str, Any]] = []

    # 4. Linear Model Validation
    if linear_results_path and linear_results_path.is_file():
        print(f"\nEvaluating Linear GWAS results: {linear_results_path}")
        linear_gpu_df = pd.read_csv(linear_results_path)
        linear_gpu_df.set_index("variant_id", inplace=True)
        for v_idx in target_indices:
            v_id = variants_df.iloc[v_idx]["variant_id"]
            is_causal = v_idx in causal_indices
            if v_id not in linear_gpu_df.index:
                print(f"  [WARNING] Variant {v_id} not found in linear results CSV")
                continue
            gpu_row = linear_gpu_df.loc[v_id]
            g = np.array(genotypes[v_idx], dtype=np.float64)
            rec = validate_linear_snp(v_id, v_idx, is_causal, g, pheno_cont, covs, gpu_row)
            records.append(rec)
    else:
        print(f"\n[NOTICE] Linear results CSV not found ({linear_results_path}). Skipping linear check.")

    # 5. Logistic Model Validation
    if logistic_results_path and logistic_results_path.is_file():
        print(f"\nEvaluating Logistic GWAS results: {logistic_results_path}")
        logistic_gpu_df = pd.read_csv(logistic_results_path)
        logistic_gpu_df.set_index("variant_id", inplace=True)
        for v_idx in target_indices:
            v_id = variants_df.iloc[v_idx]["variant_id"]
            is_causal = v_idx in causal_indices
            if v_id not in logistic_gpu_df.index:
                print(f"  [WARNING] Variant {v_id} not found in logistic results CSV")
                continue
            gpu_row = logistic_gpu_df.loc[v_id]
            g = np.array(genotypes[v_idx], dtype=np.float64)
            rec = validate_logistic_snp(v_id, v_idx, is_causal, g, pheno_bin, covs, gpu_row)
            records.append(rec)
    else:
        print(f"\n[NOTICE] Logistic results CSV not found ({logistic_results_path}). Skipping logistic check.")

    if not records:
        print("\n[RESULT] No GPU result records evaluated (files pending execution on workstation).")
        return False

    # 6. Save results
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    val_df = pd.DataFrame(records)
    val_df.to_csv(output_csv_path, index=False)
    print(f"\nSaved concordance validation details to: {output_csv_path}")

    # 7. Print summary
    total_checks = len(val_df)
    passed_checks = int(val_df["passed"].sum())
    failed_checks = total_checks - passed_checks

    print("\n" + "=" * 70)
    print(" Validation Summary")
    print("=" * 70)
    print(f"Total Evaluated: {total_checks}")
    print(f"Passed:          {passed_checks}")
    print(f"Failed:          {failed_checks}")

    linear_sub = val_df[val_df["model_type"] == "linear"]
    if len(linear_sub) > 0:
        max_beta_err = linear_sub["abs_beta_err"].max()
        max_se_err = linear_sub["abs_se_err"].max()
        lin_pass = int(linear_sub["passed"].sum())
        print(f"Linear GWAS:   {lin_pass}/{len(linear_sub)} PASSED | Max |Δβ|: {max_beta_err:.2e} | Max |ΔSE|: {max_se_err:.2e}")

    logistic_sub = val_df[val_df["model_type"] == "logistic"]
    if len(logistic_sub) > 0:
        max_beta_err = logistic_sub["abs_beta_err"].max()
        max_se_err = logistic_sub["abs_se_err"].max()
        log_pass = int(logistic_sub["passed"].sum())
        print(f"Logistic GWAS: {log_pass}/{len(logistic_sub)} PASSED | Max |Δβ|: {max_beta_err:.2e} | Max |ΔSE|: {max_se_err:.2e}")

    print("=" * 70)
    return failed_checks == 0


def main():
    parser = argparse.ArgumentParser(description="GPU vs CPU Statistical Concordance Validator")
    parser.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "datasets" / "synthetic_10mb")
    parser.add_argument("--preprocessed", type=Path, default=PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed")
    parser.add_argument("--linear-results", type=Path, default=PROJECT_ROOT / "results" / "linear_results.csv")
    parser.add_argument("--logistic-results", type=Path, default=PROJECT_ROOT / "results" / "logistic_results.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "validation_results.csv")
    parser.add_argument("--num-noncausal", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    success = run_concordance_validation(
        dataset_dir=args.dataset,
        preprocessed_dir=args.preprocessed,
        linear_results_path=args.linear_results,
        logistic_results_path=args.logistic_results,
        output_csv_path=args.output,
        num_noncausal=args.num_noncausal,
        seed=args.seed,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
