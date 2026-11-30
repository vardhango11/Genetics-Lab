"""
tests/test_genomic_inflation.py - Unit Tests for Genomic Inflation Factor (lambda_GC).
Covers:
- Formula verification against SciPy reference
- Null expectation (lambda_GC ≈ 1.0)
- Inflated and deflated test distributions
- Insufficient variants handling (< 10)
- Exact underflow zero p-values
- Degenerate distribution handling
"""

import math
import numpy as np
import scipy.stats as stats
import pytest

from visualizations.genomic_inflation import calculate_genomic_inflation


def test_01_theoretical_median_accuracy():
    res = calculate_genomic_inflation([0.5] * 20)
    expected_ppf = stats.chi2.ppf(0.5, df=1)
    assert abs(res["theoretical_median"] - expected_ppf) < 1e-6
    assert abs(res["theoretical_median"] - 0.4549364) < 1e-6


def test_02_deterministic_null_distribution():
    # Deterministic uniform order statistics on [0, 1]
    # For a perfectly calibrated uniform null, median p-value is 0.5,
    # chi2.isf(0.5, 1) == chi2.ppf(0.5, 1) -> lambda_GC == 1.0
    n = 1001
    pvals = np.linspace(1.0 / (n + 1), n / (n + 1), n)
    res = calculate_genomic_inflation(pvals)
    assert res["lambda_gc"] is not None
    assert abs(res["lambda_gc"] - 1.0) < 0.01
    assert "Limited aggregate deviation" in res["interpretation"]


def test_03_inflated_distribution():
    # P-values heavily skewed toward 0
    # median p-value = 0.001 -> chi2.isf(0.001, 1) ~ 10.82 -> lambda_GC >> 1.0
    pvals = np.array([0.001] * 50 + [0.01] * 50)
    res = calculate_genomic_inflation(pvals)
    assert res["lambda_gc"] > 10.0
    assert "Observed inflation" in res["interpretation"]


def test_04_deflated_distribution():
    # P-values heavily skewed toward 1
    # median p-value = 0.9 -> chi2.isf(0.9, 1) ~ 0.0157 -> lambda_GC << 1.0
    pvals = np.array([0.9] * 50 + [0.95] * 50)
    res = calculate_genomic_inflation(pvals)
    assert res["lambda_gc"] < 0.2
    assert "Observed deflation" in res["interpretation"]


def test_05_insufficient_variants():
    # Less than min_variants (10)
    res = calculate_genomic_inflation([0.1, 0.2, 0.3])
    assert res["lambda_gc"] is None
    assert "Insufficient valid variants" in res["error"]


def test_06_empty_input():
    res = calculate_genomic_inflation([])
    assert res["lambda_gc"] is None
    assert res["valid_variant_count"] == 0


def test_07_underflow_zero_pvalues():
    # Contains p=0.0 from floating point underflow
    pvals = np.array([0.0] * 5 + [0.05] * 40 + [0.5] * 50)
    res = calculate_genomic_inflation(pvals)
    assert res["lambda_gc"] is not None
    assert math.isfinite(res["lambda_gc"])
    assert res["underflow_zero_count"] == 5


def test_08_degenerate_all_equal_pvalues():
    pvals = np.array([0.05] * 20)
    res = calculate_genomic_inflation(pvals)
    assert res["warning"] is not None
    assert "identical" in res["warning"]
