"""
tests/test_statistical_reference.py - Statistical test fixtures and reference model validation.

Verifies the mathematical correctness, numerical stability, edge-case rejection,
and cross-method agreement of the independent statistical reference models:
  - Linear OLS vs. Frisch-Waugh-Lovell (FWL)
  - Logistic GLM (IRLS) vs. Pure NumPy Cholesky IRLS

Covers all 18 deterministic scenarios required by Stage 06.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from validation.reference_models import (
    GWASStatusCode,
    fit_linear_fwl,
    fit_linear_ols,
    fit_logistic_glm,
    fit_logistic_irls,
)


# ==============================================================================
# 1. Linear Regression Test Fixtures (Scenarios 1-8)
# ==============================================================================

def test_01_linear_regression_intercept_only():
    """Scenario 1: Linear regression with intercept and genotype only (K=0)."""
    np.random.seed(101)
    N = 100
    g = np.random.binomial(2, 0.3, N).astype(np.float64)
    y = 2.0 + 0.7 * g + np.random.normal(0, 0.1, N)

    res_ols = fit_linear_ols(y=y, X_cov=None, g=g)
    res_fwl = fit_linear_fwl(y=y, X_cov=None, g=g)

    assert res_ols.status == GWASStatusCode.OK.value
    assert res_fwl.status == GWASStatusCode.OK.value
    assert res_ols.df == N - 2
    assert res_fwl.df == N - 2

    # Verify OLS and FWL agreement
    assert np.isclose(res_ols.beta, res_fwl.beta, atol=1e-12)
    assert np.isclose(res_ols.standard_error, res_fwl.standard_error, atol=1e-12)
    assert np.isclose(res_ols.t_stat, res_fwl.t_stat, atol=1e-12)
    assert np.isclose(res_ols.p_value, res_fwl.p_value, atol=1e-12)
    assert np.isclose(res_ols.beta, 0.7, atol=0.05)


def test_02_linear_regression_one_covariate():
    """Scenario 2: Linear regression with intercept, 1 covariate, and genotype (K=1)."""
    np.random.seed(102)
    N = 120
    c1 = np.random.normal(0, 1, N)
    g = np.random.binomial(2, 0.25, N).astype(np.float64)
    y = 1.0 + 0.5 * c1 - 0.4 * g + np.random.normal(0, 0.2, N)

    res_ols = fit_linear_ols(y=y, X_cov=c1, g=g)
    res_fwl = fit_linear_fwl(y=y, X_cov=c1, g=g)

    assert res_ols.status == GWASStatusCode.OK.value
    assert res_fwl.status == GWASStatusCode.OK.value
    assert res_ols.df == N - 1 - 2
    assert np.isclose(res_ols.beta, res_fwl.beta, atol=1e-12)
    assert np.isclose(res_ols.standard_error, res_fwl.standard_error, atol=1e-12)
    assert np.isclose(res_ols.beta, -0.4, atol=0.05)


def test_03_linear_regression_three_covariates():
    """Scenario 3: Linear regression with intercept and 3 covariates (K=3)."""
    np.random.seed(103)
    N = 200
    C = np.random.normal(0, 1, (N, 3))
    g = np.random.binomial(2, 0.4, N).astype(np.float64)
    y = 0.5 + 0.2 * C[:, 0] - 0.3 * C[:, 1] + 0.1 * C[:, 2] + 0.8 * g + np.random.normal(0, 0.15, N)

    res_ols = fit_linear_ols(y=y, X_cov=C, g=g)
    res_fwl = fit_linear_fwl(y=y, X_cov=C, g=g)

    assert res_ols.status == GWASStatusCode.OK.value
    assert res_fwl.status == GWASStatusCode.OK.value
    assert res_ols.df == N - 3 - 2
    assert np.isclose(res_ols.beta, res_fwl.beta, atol=1e-12)
    assert np.isclose(res_ols.standard_error, res_fwl.standard_error, atol=1e-12)
    assert np.isclose(res_ols.t_stat, res_fwl.t_stat, atol=1e-12)
    assert np.isclose(res_ols.p_value, res_fwl.p_value, atol=1e-12)


def test_04_known_planted_linear_snp_effect():
    """Scenario 4: Known planted linear effect size recovery and low p-value."""
    np.random.seed(104)
    N = 500
    C = np.random.normal(0, 1, (N, 2))
    g = np.random.binomial(2, 0.35, N).astype(np.float64)
    true_beta = 1.25
    y = 3.0 + 0.4 * C[:, 0] + true_beta * g + np.random.normal(0, 0.5, N)

    res_fwl = fit_linear_fwl(y=y, X_cov=C, g=g)
    assert res_fwl.status == GWASStatusCode.OK.value
    assert np.isclose(res_fwl.beta, true_beta, atol=0.1)
    assert res_fwl.p_value < 1e-15
    assert res_fwl.t_stat > 10.0


def test_05_null_effect_linear_snp():
    """Scenario 5: Null-effect SNP (true beta = 0) produces non-significant p-value."""
    np.random.seed(200)
    N = 300
    C = np.random.normal(0, 1, (N, 2))
    g = np.random.binomial(2, 0.3, N).astype(np.float64)
    # y generated without g
    y = 1.0 + 0.5 * C[:, 0] - 0.2 * C[:, 1] + np.random.normal(0, 1.0, N)

    res_fwl = fit_linear_fwl(y=y, X_cov=C, g=g)
    assert res_fwl.status == GWASStatusCode.OK.value
    assert abs(res_fwl.beta) < 0.1
    assert res_fwl.p_value > 0.05


def test_06_constant_genotype_rejection():
    """Scenario 6: Constant / monomorphic genotype (var(g) = 0)."""
    N = 50
    g_const = np.zeros(N, dtype=np.float64)
    y = np.random.normal(0, 1, N)
    C = np.random.normal(0, 1, (N, 2))

    res_ols = fit_linear_ols(y=y, X_cov=C, g=g_const)
    res_fwl = fit_linear_fwl(y=y, X_cov=C, g=g_const)

    assert res_ols.status == GWASStatusCode.CONSTANT_GENOTYPE.value
    assert res_fwl.status == GWASStatusCode.CONSTANT_GENOTYPE.value
    assert np.isnan(res_fwl.p_value)
    assert np.isnan(res_fwl.beta)


def test_07_collinear_genotype_and_covariate():
    """Scenario 7: Genotype is perfectly collinear with a covariate."""
    N = 60
    c1 = np.random.normal(0, 1, N)
    c2 = np.random.normal(0, 1, N)
    C = np.column_stack([c1, c2])
    # g is an exact linear combination of c1 and c2
    g_collinear = 2.0 * c1 - 0.5 * c2
    y = np.random.normal(0, 1, N)

    res_ols = fit_linear_ols(y=y, X_cov=C, g=g_collinear)
    res_fwl = fit_linear_fwl(y=y, X_cov=C, g=g_collinear)

    assert res_ols.status == GWASStatusCode.COLLINEAR_GENOTYPE.value
    assert res_fwl.status == GWASStatusCode.COLLINEAR_GENOTYPE.value
    assert np.isnan(res_fwl.p_value)


def test_08_insufficient_residual_degrees_of_freedom():
    """Scenario 8: Sample size too small for model parameters (N <= K + 2)."""
    # N = 4, K = 2 -> K + 2 = 4 -> df = 0
    N = 4
    C = np.random.normal(0, 1, (N, 2))
    g = np.array([0.0, 1.0, 2.0, 1.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])

    res_ols = fit_linear_ols(y=y, X_cov=C, g=g)
    res_fwl = fit_linear_fwl(y=y, X_cov=C, g=g)

    assert res_ols.status == GWASStatusCode.INSUFFICIENT_SAMPLES.value
    assert res_fwl.status == GWASStatusCode.INSUFFICIENT_SAMPLES.value
    assert np.isnan(res_fwl.p_value)


# ==============================================================================
# 2. Logistic Regression Test Fixtures (Scenarios 9-18)
# ==============================================================================

def test_09_logistic_regression_intercept_only():
    """Scenario 9: Logistic regression with intercept and genotype only (K=0)."""
    np.random.seed(109)
    N = 200
    g = np.random.binomial(2, 0.4, N).astype(np.float64)
    eta = -0.5 + 0.8 * g
    p = 1.0 / (1.0 + np.exp(-eta))
    y = np.random.binomial(1, p).astype(np.float64)

    res_glm = fit_logistic_glm(y=y, X_cov=None, g=g)
    res_irls = fit_logistic_irls(y=y, X_cov=None, g=g)

    assert res_glm.status == GWASStatusCode.OK.value
    assert res_irls.status == GWASStatusCode.OK.value
    assert res_glm.converged
    assert res_irls.converged

    # Verify GLM and custom IRLS agreement
    assert np.isclose(res_glm.beta, res_irls.beta, atol=1e-4)
    assert np.isclose(res_glm.standard_error, res_irls.standard_error, atol=1e-4)
    assert np.isclose(res_glm.z_stat, res_irls.z_stat, atol=1e-3)
    assert np.isclose(res_glm.p_value, res_irls.p_value, atol=1e-3)
    assert np.isclose(res_irls.beta, 0.8, atol=0.35)


def test_10_logistic_regression_with_covariates():
    """Scenario 10: Logistic regression with 2 covariates and genotype (K=2)."""
    np.random.seed(110)
    N = 250
    C = np.random.normal(0, 1, (N, 2))
    g = np.random.binomial(2, 0.35, N).astype(np.float64)
    eta = -0.2 + 0.4 * C[:, 0] - 0.3 * C[:, 1] + 0.5 * g
    p = 1.0 / (1.0 + np.exp(-eta))
    y = np.random.binomial(1, p).astype(np.float64)

    res_glm = fit_logistic_glm(y=y, X_cov=C, g=g)
    res_irls = fit_logistic_irls(y=y, X_cov=C, g=g)

    assert res_glm.status == GWASStatusCode.OK.value
    assert res_irls.status == GWASStatusCode.OK.value
    assert np.isclose(res_glm.beta, res_irls.beta, atol=1e-4)
    assert np.isclose(res_glm.standard_error, res_irls.standard_error, atol=1e-4)
    assert np.isclose(res_glm.p_value, res_irls.p_value, atol=1e-3)


def test_11_known_planted_logistic_effect():
    """Scenario 11: Known planted logistic effect recovery and significance."""
    np.random.seed(111)
    N = 600
    C = np.random.normal(0, 1, (N, 2))
    g = np.random.binomial(2, 0.35, N).astype(np.float64)
    true_beta = 1.1
    eta = -1.0 + 0.3 * C[:, 0] + true_beta * g
    p = 1.0 / (1.0 + np.exp(-eta))
    y = np.random.binomial(1, p).astype(np.float64)

    res = fit_logistic_irls(y=y, X_cov=C, g=g)
    assert res.status == GWASStatusCode.OK.value
    assert np.isclose(res.beta, true_beta, atol=0.3)
    assert res.p_value < 1e-4
    assert res.z_stat > 3.5


def test_12_logistic_null_effect_snp():
    """Scenario 12: Null-effect SNP (true beta = 0) in logistic regression."""
    np.random.seed(112)
    N = 300
    C = np.random.normal(0, 1, (N, 2))
    g = np.random.binomial(2, 0.3, N).astype(np.float64)
    # Binary trait independent of g
    eta = -0.5 + 0.6 * C[:, 0] - 0.4 * C[:, 1]
    p = 1.0 / (1.0 + np.exp(-eta))
    y = np.random.binomial(1, p).astype(np.float64)

    res = fit_logistic_irls(y=y, X_cov=C, g=g)
    assert res.status == GWASStatusCode.OK.value
    assert abs(res.beta) < 0.3
    assert res.p_value > 0.05


def test_13_complete_separation_detection():
    """Scenario 13: Complete separation where genotype perfectly classifies outcome."""
    # Complete separation: for g=0, y is always 0; for g>0, y is always 1
    g = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    y = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    C = np.random.normal(0, 0.1, (10, 1))

    res_glm = fit_logistic_glm(y=y, X_cov=C, g=g)
    res_irls = fit_logistic_irls(y=y, X_cov=C, g=g)

    assert res_glm.status == GWASStatusCode.SEPARATION.value
    assert res_irls.status == GWASStatusCode.SEPARATION.value
    # Crucial safeguard: separated models must not report misleading statistical estimates
    assert np.isnan(res_glm.p_value)
    assert np.isnan(res_irls.p_value)


def test_14_single_class_binary_phenotype():
    """Scenario 14: Degenerate binary phenotype with only one class (all 0s or all 1s)."""
    N = 50
    g = np.random.binomial(2, 0.3, N).astype(np.float64)
    y_all_zero = np.zeros(N, dtype=np.float64)
    y_all_one = np.ones(N, dtype=np.float64)

    res_zero = fit_logistic_glm(y=y_all_zero, X_cov=None, g=g)
    res_one = fit_logistic_irls(y=y_all_one, X_cov=None, g=g)

    assert res_zero.status == GWASStatusCode.INVALID_INPUT.value
    assert res_one.status == GWASStatusCode.INVALID_INPUT.value
    assert np.isnan(res_zero.p_value)
    assert np.isnan(res_one.p_value)


def test_15_invalid_nonfinite_data():
    """Scenario 15: Input arrays containing NaN or Inf."""
    N = 40
    g = np.random.binomial(2, 0.3, N).astype(np.float64)
    g_nan = g.copy()
    g_nan[5] = np.nan

    y_cont = np.random.normal(0, 1, N)
    y_inf = y_cont.copy()
    y_inf[10] = np.inf

    res_lin = fit_linear_fwl(y=y_inf, X_cov=None, g=g)
    assert res_lin.status == GWASStatusCode.INVALID_INPUT.value
    assert np.isnan(res_lin.p_value)

    res_log = fit_logistic_irls(y=np.random.binomial(1, 0.5, N).astype(np.float64), X_cov=None, g=g_nan)
    assert res_log.status == GWASStatusCode.INVALID_INPUT.value
    assert np.isnan(res_log.p_value)


def test_16_statistical_p_value_bounds():
    """Scenario 16: Ensure p-values are strictly bounded in [0.0, 1.0]."""
    np.random.seed(116)
    N = 100
    C = np.random.normal(0, 1, (N, 2))
    g = np.random.binomial(2, 0.3, N).astype(np.float64)

    # Super-strong signal (should yield tiny p >= 0.0)
    y_strong = 100.0 * g + np.random.normal(0, 0.01, N)
    res_strong = fit_linear_fwl(y=y_strong, X_cov=C, g=g)
    assert res_strong.status == GWASStatusCode.OK.value
    assert 0.0 <= res_strong.p_value <= 1.0
    assert res_strong.p_value < 1e-30

    # No signal (should yield p <= 1.0)
    y_noise = np.random.normal(0, 1, N)
    res_noise = fit_linear_fwl(y=y_noise, X_cov=C, g=g)
    assert res_noise.status == GWASStatusCode.OK.value
    assert 0.0 <= res_noise.p_value <= 1.0


def test_17_odds_ratio_relation():
    """Scenario 17: Odds ratio mathematically satisfies OR = exp(beta)."""
    np.random.seed(117)
    N = 200
    C = np.random.normal(0, 1, (N, 1))
    g = np.random.binomial(2, 0.4, N).astype(np.float64)
    eta = -0.2 + 0.4 * g + 0.1 * C[:, 0]
    p = 1.0 / (1.0 + np.exp(-eta))
    y = np.random.binomial(1, p).astype(np.float64)

    res = fit_logistic_irls(y=y, X_cov=C, g=g)
    assert res.status == GWASStatusCode.OK.value
    assert np.isclose(res.odds_ratio, np.exp(res.beta), rtol=1e-6)
    assert res.odds_ratio > 0.0


def test_18_stable_handling_of_extreme_logistic_predictors():
    """Scenario 18: Numerical stability under extreme values in covariates or linear predictors."""
    np.random.seed(118)
    N = 150
    # Add large covariate values that might cause naive exp(eta) overflow
    C = np.random.normal(0, 5.0, (N, 1))
    g = np.random.binomial(2, 0.3, N).astype(np.float64)
    eta = 0.5 * C[:, 0] + 0.3 * g
    p = 1.0 / (1.0 + np.exp(-np.clip(eta, -30.0, 30.0)))
    y = np.random.binomial(1, p).astype(np.float64)

    # Ensure both classes exist
    if len(np.unique(y)) < 2:
        y[0] = 1.0
        y[1] = 0.0

    res = fit_logistic_irls(y=y, X_cov=C, g=g)
    # The solver should not crash with floating-point overflow
    assert res.status in (GWASStatusCode.OK.value, GWASStatusCode.SEPARATION.value, GWASStatusCode.NON_CONVERGENCE.value)
    if res.status == GWASStatusCode.OK.value:
        assert np.isfinite(res.beta)
        assert np.isfinite(res.standard_error)
        assert np.isfinite(res.odds_ratio)


def test_19_gpu_concordance_validator_logic():
    """Scenario 19: Verifies that the concordance validator correctly measures agreement."""
    import pandas as pd
    from validation.gpu_concordance import validate_linear_snp, validate_logistic_snp

    N = 100
    K = 1
    np.random.seed(42)
    covs = np.random.normal(0, 1, (N, K))
    g = np.random.binomial(2, 0.3, N).astype(np.float64)
    y_cont = 0.5 + 0.3 * covs[:, 0] + 0.8 * g + np.random.normal(0, 0.1, N)

    ref_lin = fit_linear_ols(y=y_cont, X_cov=covs, g=g)
    mock_linear_row = pd.Series({
        "variant_id": "rs_test_lin",
        "beta": ref_lin.beta,
        "se": ref_lin.standard_error,
        "t_stat": ref_lin.t_stat,
        "p_value": ref_lin.p_value,
        "status": "OK",
    })
    rec_lin = validate_linear_snp("rs_test_lin", 0, True, g, y_cont, covs, mock_linear_row)
    assert rec_lin["passed"] is True
    assert rec_lin["abs_beta_err"] < 1e-12
    assert rec_lin["abs_se_err"] < 1e-12

    # Test logistic validator
    p = 1.0 / (1.0 + np.exp(-(0.2 * covs[:, 0] + 0.5 * g)))
    y_bin = np.random.binomial(1, p).astype(np.float64)
    if len(np.unique(y_bin)) < 2:
        y_bin[0] = 0.0
        y_bin[1] = 1.0
    ref_log = fit_logistic_glm(y=y_bin, X_cov=covs, g=g)
    if ref_log.converged:
        mock_logistic_row = pd.Series({
            "variant_id": "rs_test_log",
            "beta": ref_log.beta,
            "se": ref_log.standard_error,
            "wald_z": ref_log.z_stat,
            "p_value": ref_log.p_value,
            "odds_ratio": np.exp(ref_log.beta),
            "status": "OK",
        })
        rec_log = validate_logistic_snp("rs_test_log", 0, True, g, y_bin, covs, mock_logistic_row)
        assert rec_log["passed"] is True
        assert rec_log["abs_beta_err"] < 1e-12
