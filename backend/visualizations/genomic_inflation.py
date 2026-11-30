"""
visualizations/genomic_inflation.py - Genomic Inflation Factor (lambda_GC) Analysis.

Computes the Genomic Inflation Factor (lambda_GC) for valid association p-values,
measuring deviation of the median test statistic from the theoretical null distribution
using SciPy chi-square quantile transformations with edge-case protection.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Union

import numpy as np
import scipy.stats as stats


def calculate_genomic_inflation(
    p_values: Union[np.ndarray, List[float]],
    min_variants: int = 10,
    pvalue_floor: float = 1e-300,
) -> Dict[str, Any]:
    """
    Computes the Genomic Inflation Factor (lambda_GC) from association p-values.

    Formula:
        chi2_i = chi2.isf(p_i, df=1)
        lambda_GC = median(chi2_i) / chi2.ppf(0.5, df=1)

    Args:
        p_values: 1D array or sequence of association p-values.
        min_variants: Minimum valid variant count required for reliable calculation (default 10).
        pvalue_floor: Positive floor for underflowed p-values (p == 0.0) to prevent inf.

    Returns:
        Dictionary containing lambda_gc, median_chi2, theoretical_median, valid_count, and interpretation.
    """
    arr = np.asarray(p_values, dtype=np.float64)

    # Filter out NaNs, infinities, and invalid probability bounds
    valid_mask = np.isfinite(arr) & (arr >= 0.0) & (arr <= 1.0)
    clean_pvals = arr[valid_mask]
    n_valid = len(clean_pvals)

    theoretical_median = float(stats.chi2.ppf(0.5, df=1))  # ~0.4549364231195728

    if n_valid < min_variants:
        return {
            "lambda_gc": None,
            "median_chi2": None,
            "theoretical_median": theoretical_median,
            "valid_variant_count": n_valid,
            "error": f"Insufficient valid variants ({n_valid} < {min_variants}) to compute genomic inflation",
            "interpretation": "Unavailable: sample size too small for aggregate distribution analysis",
        }

    # Handle underflowed p-values (0.0): floor to avoid infinite chi-square
    underflow_count = int(np.sum(clean_pvals == 0.0))
    pvals_for_chi2 = np.where(clean_pvals == 0.0, pvalue_floor, clean_pvals)

    # Compute 1-DOF chi-square statistics
    chi2_values = stats.chi2.isf(pvals_for_chi2, df=1)

    # Compute median chi-square
    median_chi2 = float(np.median(chi2_values))
    lambda_gc = float(median_chi2 / theoretical_median)

    # Interpretation context
    if abs(lambda_gc - 1.0) <= 0.05:
        interp = "Limited aggregate deviation from the theoretical null distribution (lambda_GC ≈ 1.0)."
    elif lambda_gc > 1.05:
        interp = (
            f"Observed inflation (lambda_GC = {lambda_gc:.3f} > 1.0); in this synthetic benchmark, "
            "this reflects planted causal associations, potential LD correlation, or covariate confounding."
        )
    else:
        interp = (
            f"Observed deflation (lambda_GC = {lambda_gc:.3f} < 1.0); test statistics appear conservative "
            "relative to the theoretical standard null distribution."
        )

    warning = None
    if np.all(clean_pvals == clean_pvals[0]):
        warning = "All analyzed p-values are identical; test distribution is degenerate."

    return {
        "lambda_gc": round(lambda_gc, 4),
        "median_chi2": round(median_chi2, 4),
        "theoretical_median": round(theoretical_median, 7),
        "valid_variant_count": n_valid,
        "underflow_zero_count": underflow_count,
        "warning": warning,
        "interpretation": interp,
    }
