"""
validation/reference_models.py - Independent CPU statistical reference models for GWAS.

This module provides independent CPU reference implementations using NumPy, SciPy,
and statsmodels. Its sole purpose is correctness testing and numerical validation
of future GPU/CUDA implementations.

It does NOT serve as a production CPU GWAS engine. It operates on small arrays
and deterministic test fixtures.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import numpy as np
import scipy.special as sp_special
import scipy.stats as sp_stats
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationWarning


class GWASStatusCode(str, Enum):
    """Canonical per-SNP status codes for GWAS association testing."""
    OK = "OK"
    QC_REJECTED = "QC_REJECTED"
    CONSTANT_GENOTYPE = "CONSTANT_GENOTYPE"
    COLLINEAR_GENOTYPE = "COLLINEAR_GENOTYPE"
    RANK_DEFICIENT = "RANK_DEFICIENT"
    INSUFFICIENT_SAMPLES = "INSUFFICIENT_SAMPLES"
    SEPARATION = "SEPARATION"
    NON_CONVERGENCE = "NON_CONVERGENCE"
    NUMERIC_ERROR = "NUMERIC_ERROR"
    INVALID_INPUT = "INVALID_INPUT"


@dataclass
class LinearGWASResult:
    """Statistical association output for a single SNP under linear regression."""
    beta: float = float("nan")
    standard_error: float = float("nan")
    t_stat: float = float("nan")
    p_value: float = float("nan")
    df: int = 0
    status: str = GWASStatusCode.OK.value
    sse: float = float("nan")


@dataclass
class LogisticGWASResult:
    """Statistical association output for a single SNP under logistic regression."""
    beta: float = float("nan")
    standard_error: float = float("nan")
    z_stat: float = float("nan")
    p_value: float = float("nan")
    odds_ratio: float = float("nan")
    converged: bool = False
    iterations: int = 0
    status: str = GWASStatusCode.OK.value


def _prepare_and_validate_inputs(
    y: np.ndarray,
    X_cov: Optional[np.ndarray],
    g: np.ndarray,
    is_binary: bool = False,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
    """
    Validates dimensional conformity, finite values, and variance of inputs.

    Returns:
        Tuple of (y_clean, X_cov_clean, g_clean, failure_status).
        If failure_status is not None, the inputs failed validation.
    """
    # 1. Nonfinite or null checks
    if y is None or g is None:
        return None, None, None, GWASStatusCode.INVALID_INPUT.value

    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    g_arr = np.asarray(g, dtype=np.float64).reshape(-1)
    num_samples = len(y_arr)

    if len(g_arr) != num_samples or num_samples == 0:
        return None, None, None, GWASStatusCode.INVALID_INPUT.value

    if not np.all(np.isfinite(y_arr)) or not np.all(np.isfinite(g_arr)):
        return None, None, None, GWASStatusCode.INVALID_INPUT.value

    # Process covariates
    if X_cov is None or (isinstance(X_cov, np.ndarray) and X_cov.size == 0):
        cov_clean = np.empty((num_samples, 0), dtype=np.float64)
    else:
        cov_clean = np.asarray(X_cov, dtype=np.float64)
        if cov_clean.ndim == 1:
            cov_clean = cov_clean.reshape(-1, 1)
        if cov_clean.shape[0] != num_samples:
            return None, None, None, GWASStatusCode.INVALID_INPUT.value
        if not np.all(np.isfinite(cov_clean)):
            return None, None, None, GWASStatusCode.INVALID_INPUT.value

    num_cov = cov_clean.shape[1]

    # 2. Binary phenotype validation
    if is_binary:
        unique_vals = set(np.unique(y_arr))
        if not unique_vals.issubset({0.0, 1.0}):
            return None, None, None, GWASStatusCode.INVALID_INPUT.value
        if len(unique_vals) < 2:
            return None, None, None, GWASStatusCode.INVALID_INPUT.value

    # 3. Sample size vs degrees of freedom: N - K - 2 > 0
    # For linear: intercept + K covariates + 1 genotype = K + 2 parameters
    if num_samples <= num_cov + 2:
        return None, None, None, GWASStatusCode.INSUFFICIENT_SAMPLES.value

    # 4. Constant genotype check
    g_var = float(np.var(g_arr))
    if g_var < 1e-12 or np.isclose(g_var, 0.0):
        return None, None, None, GWASStatusCode.CONSTANT_GENOTYPE.value

    # 5. Covariate rank check (intercept + covariates)
    Z = np.column_stack([np.ones(num_samples, dtype=np.float64), cov_clean])
    # Check condition number of Z
    s = np.linalg.svd(Z, compute_uv=False)
    if s[-1] < 1e-10 or (s[0] / s[-1]) > 1e12:
        return None, None, None, GWASStatusCode.RANK_DEFICIENT.value

    return y_arr, cov_clean, g_arr, None


def fit_linear_ols(
    y: np.ndarray,
    X_cov: Optional[np.ndarray],
    g: np.ndarray,
) -> LinearGWASResult:
    """
    Fits covariate-adjusted linear regression using statsmodels OLS.

    Model: y = alpha + C gamma + g beta + epsilon
    Reference: statsmodels.api.OLS

    Args:
        y: Continuous phenotype vector (length N).
        X_cov: Optional covariate matrix (shape N x K).
        g: Genotype dosage vector (length N).

    Returns:
        LinearGWASResult containing beta, se, t_stat, p_value, df, and status.
    """
    y_clean, cov_clean, g_clean, fail_status = _prepare_and_validate_inputs(y, X_cov, g, is_binary=False)
    if fail_status is not None:
        return LinearGWASResult(status=fail_status)

    num_samples = len(y_clean)
    num_cov = cov_clean.shape[1]
    df = num_samples - num_cov - 2

    # Construct design matrix X = [1, C, g]
    X = np.column_stack([np.ones(num_samples, dtype=np.float64), cov_clean, g_clean])

    # Check for collinearity between g and [1, C]
    s_full = np.linalg.svd(X, compute_uv=False)
    if s_full[-1] < 1e-9:
        return LinearGWASResult(df=df, status=GWASStatusCode.COLLINEAR_GENOTYPE.value)

    try:
        model = sm.OLS(y_clean, X)
        results = model.fit()

        beta = float(results.params[-1])
        se = float(results.bse[-1])
        t_stat = float(results.tvalues[-1])
        p_val = float(results.pvalues[-1])
        sse = float(results.ssr)

        # Check for nonfinite estimates or zero variance
        if not (np.isfinite(beta) and np.isfinite(se) and np.isfinite(t_stat) and np.isfinite(p_val)):
            return LinearGWASResult(df=df, status=GWASStatusCode.NUMERIC_ERROR.value)

        # Ensure p-value is strictly bounded in [0, 1]
        p_val = max(0.0, min(1.0, p_val))

        return LinearGWASResult(
            beta=beta,
            standard_error=se,
            t_stat=t_stat,
            p_value=p_val,
            df=df,
            status=GWASStatusCode.OK.value,
            sse=sse,
        )
    except Exception:
        return LinearGWASResult(df=df, status=GWASStatusCode.NUMERIC_ERROR.value)


def fit_linear_fwl(
    y: np.ndarray,
    X_cov: Optional[np.ndarray],
    g: np.ndarray,
) -> LinearGWASResult:
    """
    Fits covariate-adjusted linear regression using Frisch-Waugh-Lovell (FWL)
    orthogonal projection via QR decomposition of Z = [1, C].

    Mathematical formulation:
        Z = [1, C] = Q R
        y_r = y - Q (Q^T y)
        g_r = g - Q (Q^T g)
        beta = (g_r^T y_r) / (g_r^T g_r)
        SSE = y_r^T y_r - beta * (g_r^T y_r)
        df = N - K - 2
        sigma2 = SSE / df
        SE(beta) = sqrt(sigma2 / (g_r^T g_r))
        t = beta / SE(beta)
        p = 2 * StudentT_SF(|t|, df)

    Args:
        y: Continuous phenotype vector (length N).
        X_cov: Optional covariate matrix (shape N x K).
        g: Genotype dosage vector (length N).

    Returns:
        LinearGWASResult.
    """
    y_clean, cov_clean, g_clean, fail_status = _prepare_and_validate_inputs(y, X_cov, g, is_binary=False)
    if fail_status is not None:
        return LinearGWASResult(status=fail_status)

    num_samples = len(y_clean)
    num_cov = cov_clean.shape[1]
    df = num_samples - num_cov - 2

    Z = np.column_stack([np.ones(num_samples, dtype=np.float64), cov_clean])

    # QR factorization of Z
    Q, _ = np.linalg.qr(Z, mode="reduced")

    # Project y and g
    y_r = y_clean - Q @ (Q.T @ y_clean)
    g_r = g_clean - Q @ (Q.T @ g_clean)

    s_gg = float(g_r.T @ g_r)
    s_gy = float(g_r.T @ y_r)
    s_yy = float(y_r.T @ y_r)

    # Check for collinearity with covariates: g_r has nearly zero norm
    g_orig_var = float(np.var(g_clean)) * num_samples
    if s_gg < 1e-10 or (s_gg / max(g_orig_var, 1e-12)) < 1e-6:
        return LinearGWASResult(df=df, status=GWASStatusCode.COLLINEAR_GENOTYPE.value)

    beta = s_gy / s_gg

    # Residual sum of squares with float precision guard
    sse = s_yy - beta * s_gy
    if sse < 0.0:
        if sse > -1e-11:
            sse = 0.0
        else:
            return LinearGWASResult(df=df, status=GWASStatusCode.NUMERIC_ERROR.value)

    # Residual variance
    sigma2 = sse / df

    # Standard error and test statistic
    if sigma2 <= 1e-16 or sse == 0.0:
        # Exact fit / zero residual variance
        se = 0.0
        t_stat = float("inf") if beta > 0 else (float("-inf") if beta < 0 else 0.0)
        p_val = 0.0 if beta != 0 else 1.0
    else:
        se = float(np.sqrt(sigma2 / s_gg))
        if se == 0.0:
            return LinearGWASResult(df=df, status=GWASStatusCode.NUMERIC_ERROR.value)
        t_stat = beta / se
        p_val = float(2.0 * sp_stats.t.sf(abs(t_stat), df=df))

    p_val = max(0.0, min(1.0, p_val))

    return LinearGWASResult(
        beta=beta,
        standard_error=se,
        t_stat=t_stat,
        p_value=p_val,
        df=df,
        status=GWASStatusCode.OK.value,
        sse=sse,
    )


def fit_logistic_glm(
    y: np.ndarray,
    X_cov: Optional[np.ndarray],
    g: np.ndarray,
    max_iter: int = 25,
    tol: float = 1e-6,
) -> LogisticGWASResult:
    """
    Fits covariate-adjusted logistic regression using statsmodels GLM with Binomial
    family and Logit link.

    Model: logit(P(y_i=1)) = alpha + C_i gamma + g_im beta_m
    Reference: statsmodels.api.GLM(family=sm.families.Binomial())

    Args:
        y: Binary phenotype vector (length N, values in {0, 1}).
        X_cov: Optional covariate matrix (shape N x K).
        g: Genotype dosage vector (length N).
        max_iter: Maximum IRLS iterations.
        tol: Convergence tolerance.

    Returns:
        LogisticGWASResult.
    """
    y_clean, cov_clean, g_clean, fail_status = _prepare_and_validate_inputs(y, X_cov, g, is_binary=True)
    if fail_status is not None:
        return LogisticGWASResult(status=fail_status)

    num_samples = len(y_clean)
    X = np.column_stack([np.ones(num_samples, dtype=np.float64), cov_clean, g_clean])

    # Check collinearity
    s_full = np.linalg.svd(X, compute_uv=False)
    if s_full[-1] < 1e-9:
        return LogisticGWASResult(status=GWASStatusCode.COLLINEAR_GENOTYPE.value)

    # Detect complete separation before or during fitting
    # Fast check: contingency table of g vs y
    g_rounded = np.round(g_clean)
    if set(np.unique(g_rounded)).issubset({0, 1, 2}):
        for g_val in np.unique(g_rounded):
            mask = (g_rounded == g_val)
            if np.sum(mask) >= 3 and len(np.unique(y_clean[mask])) == 1:
                # If a genotype class is completely monotone and drives all cases/controls
                if len(np.unique(y_clean[~mask])) == 1 and np.unique(y_clean[mask])[0] != np.unique(y_clean[~mask])[0]:
                    return LogisticGWASResult(status=GWASStatusCode.SEPARATION.value)

    with warnings.catch_warnings(record=True) as recorded_warnings:
        warnings.simplefilter("always")
        try:
            model = sm.GLM(
                y_clean,
                X,
                family=sm.families.Binomial(link=sm.families.links.Logit()),
            )
            results = model.fit(maxiter=max_iter, tol=tol)

            # Check for separation or convergence warnings
            has_separation_warning = any(
                issubclass(w.category, (PerfectSeparationWarning, ConvergenceWarning))
                and "separation" in str(w.message).lower()
                for w in recorded_warnings
            )
            has_convergence_warning = any(
                issubclass(w.category, ConvergenceWarning)
                and "convergence" in str(w.message).lower()
                for w in recorded_warnings
            )

            beta = float(results.params[-1])
            se = float(results.bse[-1])
            z_stat = float(results.tvalues[-1])
            p_val = float(results.pvalues[-1])
            converged = bool(results.converged) and not has_convergence_warning
            iterations = int(results.fit_history.get("iteration", 0))

            # Severe parameter explosion or infinite SE indicates separation
            if (
                has_separation_warning
                or abs(beta) > 15.0
                or se > 50.0
                or not np.isfinite(beta)
                or not np.isfinite(se)
            ):
                return LogisticGWASResult(
                    iterations=iterations,
                    status=GWASStatusCode.SEPARATION.value,
                )

            if not converged or iterations >= max_iter:
                return LogisticGWASResult(
                    iterations=iterations,
                    status=GWASStatusCode.NON_CONVERGENCE.value,
                )

            # Safe odds ratio calculation
            odds_ratio = float(np.exp(np.clip(beta, -30.0, 30.0)))
            p_val = max(0.0, min(1.0, p_val))

            return LogisticGWASResult(
                beta=beta,
                standard_error=se,
                z_stat=z_stat,
                p_value=p_val,
                odds_ratio=odds_ratio,
                converged=True,
                iterations=iterations,
                status=GWASStatusCode.OK.value,
            )
        except Exception:
            return LogisticGWASResult(status=GWASStatusCode.NUMERIC_ERROR.value)


def fit_logistic_irls(
    y: np.ndarray,
    X_cov: Optional[np.ndarray],
    g: np.ndarray,
    max_iter: int = 25,
    tol: float = 1e-6,
) -> LogisticGWASResult:
    """
    Fits covariate-adjusted logistic regression using pure NumPy Iteratively
    Reweighted Least Squares (IRLS / Newton-Raphson) with Cholesky factorization.

    Solves:
        I(theta) delta = U(theta)
        where:
            p_i = sigmoid(X_i theta)
            U = X^T (y - p)
            W_i = p_i (1 - p_i)
            I = X^T W X = L L^T
            delta = (L L^T)^{-1} U

    Standard error extraction without matrix inversion:
        Var(beta) = [I^{-1}]_{P-1, P-1}
        Solve L u = e_{P-1}  ==>  Var(beta) = ||u||_2^2

    Args:
        y: Binary phenotype vector (length N, values in {0, 1}).
        X_cov: Optional covariate matrix (shape N x K).
        g: Genotype dosage vector (length N).
        max_iter: Maximum iterations (default: 25).
        tol: Parameter convergence tolerance (default: 1e-6).

    Returns:
        LogisticGWASResult.
    """
    y_clean, cov_clean, g_clean, fail_status = _prepare_and_validate_inputs(y, X_cov, g, is_binary=True)
    if fail_status is not None:
        return LogisticGWASResult(status=fail_status)

    num_samples = len(y_clean)
    X = np.column_stack([np.ones(num_samples, dtype=np.float64), cov_clean, g_clean])
    num_params = X.shape[1]

    # Check collinearity
    s_full = np.linalg.svd(X, compute_uv=False)
    if s_full[-1] < 1e-9:
        return LogisticGWASResult(status=GWASStatusCode.COLLINEAR_GENOTYPE.value)

    # Initialize theta
    theta = np.zeros(num_params, dtype=np.float64)
    # Intercept initialization based on base prevalence
    p_bar = float(np.clip(np.mean(y_clean), 0.01, 0.99))
    theta[0] = np.log(p_bar / (1.0 - p_bar))

    converged = False
    iterations = 0
    L: Optional[np.ndarray] = None

    for it in range(1, max_iter + 1):
        iterations = it

        # 1. Linear predictor with safety clamping
        eta = np.clip(X @ theta, -30.0, 30.0)

        # 2. Numerically stable sigmoid: sigma(eta)
        p = np.where(eta >= 0, 1.0 / (1.0 + np.exp(-eta)), np.exp(eta) / (1.0 + np.exp(eta)))

        # 3. Weights W_i = p_i * (1 - p_i)
        w = p * (1.0 - p)
        w = np.clip(w, 1e-15, None)

        # 4. Score gradient U = X^T (y - p)
        score = X.T @ (y_clean - p)

        # 5. Fisher Information matrix I = X^T W X
        fisher = X.T @ (w[:, None] * X)

        # 6. Cholesky factorization of Fisher: I = L L^T
        try:
            L = np.linalg.cholesky(fisher)
        except np.linalg.LinAlgError:
            # Fisher matrix not positive definite -> rank deficiency or separation
            return LogisticGWASResult(
                iterations=it,
                status=GWASStatusCode.RANK_DEFICIENT.value,
            )

        # 7. Solve L v = score, then L^T delta = v
        v = np.linalg.solve(L, score)
        delta = np.linalg.solve(L.T, v)

        # Step halving / backtracking if step causes extreme divergence
        step_factor = 1.0
        for _ in range(5):
            candidate_theta = theta + step_factor * delta
            candidate_eta = np.clip(X @ candidate_theta, -30.0, 30.0)
            if np.max(np.abs(candidate_eta)) < 35.0:
                break
            step_factor *= 0.5

        theta += step_factor * delta

        # Check for parameter explosion / separation
        if np.any(np.abs(theta) > 15.0):
            return LogisticGWASResult(
                iterations=it,
                status=GWASStatusCode.SEPARATION.value,
            )

        # 8. Check convergence on parameter update
        if np.max(np.abs(step_factor * delta)) < tol:
            converged = True
            break

    if not converged or L is None:
        return LogisticGWASResult(
            iterations=iterations,
            status=GWASStatusCode.NON_CONVERGENCE.value,
        )

    # 9. Extract standard error for genotype beta (last parameter) via Cholesky
    # Solve L u = e_{P-1}
    e_last = np.zeros(num_params, dtype=np.float64)
    e_last[-1] = 1.0
    u = np.linalg.solve(L, e_last)
    var_beta = float(np.sum(u**2))

    if var_beta <= 0.0 or not np.isfinite(var_beta):
        return LogisticGWASResult(
            iterations=iterations,
            status=GWASStatusCode.NUMERIC_ERROR.value,
        )

    se = float(np.sqrt(var_beta))
    beta = float(theta[-1])

    # Check separation by extreme standard error
    if se > 50.0:
        return LogisticGWASResult(
            iterations=iterations,
            status=GWASStatusCode.SEPARATION.value,
        )

    # 10. Wald z-statistic and p-value
    z_stat = beta / se
    p_val = float(sp_special.erfc(abs(z_stat) / np.sqrt(2.0)))
    p_val = max(0.0, min(1.0, p_val))
    odds_ratio = float(np.exp(np.clip(beta, -30.0, 30.0)))

    return LogisticGWASResult(
        beta=beta,
        standard_error=se,
        z_stat=z_stat,
        p_value=p_val,
        odds_ratio=odds_ratio,
        converged=True,
        iterations=iterations,
        status=GWASStatusCode.OK.value,
    )
