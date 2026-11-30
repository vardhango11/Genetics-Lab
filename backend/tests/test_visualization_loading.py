"""
tests/test_visualization_loading.py - Unit Tests for GWAS Result Loading & Normalization.
Covers:
- Valid linear and logistic result loading
- Missing required columns
- Duplicate SNP indices
- Non-numeric or invalid p-values
- NaN filtering and status-based exclusions
- Exact-zero and small positive p-values
- P-value floor documentation and preservation
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from visualizations.load_results import (
    load_and_validate_results,
    normalize_column_names,
    GWASResultDataset,
    DEFAULT_PVALUE_FLOOR,
)


@pytest.fixture
def sample_linear_csv(tmp_path):
    p = tmp_path / "linear_test.csv"
    data = {
        "variant_id": [f"rs{i:04d}" for i in range(10)],
        "variant_index": list(range(10)),
        "chromosome": [1] * 10,
        "position": [1000 * (i + 1) for i in range(10)],
        "sample_count": [2048] * 10,
        "effect_beta": [0.1 * (i + 1) for i in range(10)],
        "standard_error": [0.05] * 10,
        "statistic": [2.0] * 10,
        "p_value": [0.05, 0.01, 1e-4, 1e-8, 1e-15, 0.5, 0.8, 0.9, 0.0, 0.045],
        "status": ["OK"] * 8 + ["OK", "CONSTANT_GENOTYPE"],
    }
    df = pd.DataFrame(data)
    df.to_csv(p, index=False)
    return p


@pytest.fixture
def sample_logistic_csv(tmp_path):
    p = tmp_path / "logistic_test.csv"
    data = {
        "variant_id": [f"rs{i:04d}" for i in range(6)],
        "variant_index": list(range(6)),
        "chromosome": [1, 1, 2, 2, 3, 3],
        "position": [1000, 2000, 1000, 2000, 1000, 2000],
        "sample_count": [2048] * 6,
        "effect_beta": [0.2, -0.3, 0.4, 0.0, 0.15, 0.5],
        "standard_error": [0.1, 0.15, 0.2, 0.1, 0.05, 0.2],
        "statistic": [2.0, -2.0, 2.0, 0.0, 3.0, 2.5],
        "p_value": [0.04, 0.045, 0.04, 1.0, 0.002, 0.012],
        "odds_ratio": [math.exp(0.2), math.exp(-0.3), math.exp(0.4), 1.0, math.exp(0.15), math.exp(0.5)],
        "converged": [True] * 6,
        "iterations": [4] * 6,
        "status": ["OK"] * 6,
    }
    df = pd.DataFrame(data)
    df.to_csv(p, index=False)
    return p


def test_01_valid_linear_result_loading(sample_linear_csv):
    dataset = load_and_validate_results(sample_linear_csv, model="linear", expected_sample_count=2048)
    assert isinstance(dataset, GWASResultDataset)
    assert dataset.model == "linear"
    assert dataset.total_variants == 10
    # 9 rows are OK, 1 is CONSTANT_GENOTYPE -> 9 valid
    assert dataset.valid_variants == 9
    assert dataset.excluded_variants == 1
    assert dataset.status_counts["CONSTANT_GENOTYPE"] == 1


def test_02_valid_logistic_result_loading(sample_logistic_csv):
    dataset = load_and_validate_results(sample_logistic_csv, model="logistic")
    assert dataset.model == "logistic"
    assert dataset.total_variants == 6
    assert dataset.valid_variants == 6
    assert "odds_ratio" in dataset.valid_df.columns


def test_03_missing_csv_columns(tmp_path):
    p = tmp_path / "missing_col.csv"
    # Missing p_value
    df = pd.DataFrame({
        "variant_id": ["rs1"], "variant_index": [0], "chromosome": [1],
        "position": [100], "sample_count": [100], "effect_beta": [0.1],
        "standard_error": [0.05], "statistic": [2.0], "status": ["OK"],
    })
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        load_and_validate_results(p, model="linear")


def test_04_duplicate_snp_indices(tmp_path):
    p = tmp_path / "dup_idx.csv"
    df = pd.DataFrame({
        "variant_id": ["rs1", "rs2"],
        "variant_index": [0, 0],  # Duplicate index
        "chromosome": [1, 1], "position": [100, 200], "sample_count": [100, 100],
        "effect_beta": [0.1, 0.2], "standard_error": [0.05, 0.05],
        "statistic": [2.0, 4.0], "p_value": [0.05, 0.001], "status": ["OK", "OK"],
    })
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="Duplicate variant_index"):
        load_and_validate_results(p, model="linear")


def test_05_non_numeric_pvalues(tmp_path):
    p = tmp_path / "non_num_p.csv"
    df = pd.DataFrame({
        "variant_id": ["rs1"], "variant_index": [0], "chromosome": [1],
        "position": [100], "sample_count": [100], "effect_beta": [0.1],
        "standard_error": [0.05], "statistic": [2.0],
        "p_value": ["invalid_str"], "status": ["OK"],
    })
    df.to_csv(p, index=False)
    dataset = load_and_validate_results(p, model="linear")
    # Coerced to NaN, should be classified as excluded
    assert dataset.valid_variants == 0
    assert dataset.excluded_variants == 1


def test_06_invalid_pvalue_ranges(tmp_path):
    p = tmp_path / "out_of_range_p.csv"
    df = pd.DataFrame({
        "variant_id": ["rs1", "rs2"], "variant_index": [0, 1], "chromosome": [1, 1],
        "position": [100, 200], "sample_count": [100, 100], "effect_beta": [0.1, 0.2],
        "standard_error": [0.05, 0.05], "statistic": [2.0, 4.0],
        "p_value": [-0.05, 1.5],  # Out of bounds
        "status": ["OK", "OK"],
    })
    df.to_csv(p, index=False)
    dataset = load_and_validate_results(p, model="linear")
    assert dataset.valid_variants == 0
    assert dataset.excluded_variants == 2


def test_07_nan_filtering(tmp_path):
    p = tmp_path / "nan_test.csv"
    df = pd.DataFrame({
        "variant_id": ["rs1", "rs2"], "variant_index": [0, 1], "chromosome": [1, 1],
        "position": [100, 200], "sample_count": [100, 100],
        "effect_beta": [np.nan, 0.2],
        "standard_error": [0.05, np.nan],
        "statistic": [np.nan, 2.0],
        "p_value": [np.nan, 0.05],
        "status": ["NUMERIC_ERROR", "OK"],
    })
    df.to_csv(p, index=False)
    dataset = load_and_validate_results(p, model="linear")
    assert dataset.valid_variants == 0  # Both have NaNs in beta or SE
    assert dataset.excluded_variants == 2


def test_08_status_based_exclusion(sample_linear_csv):
    dataset = load_and_validate_results(sample_linear_csv, model="linear")
    # Verify excluded contains CONSTANT_GENOTYPE
    ex = dataset.excluded_df
    assert len(ex) == 1
    assert ex.iloc[0]["status"] == "CONSTANT_GENOTYPE"


def test_09_exact_zero_pvalue_handling(sample_linear_csv):
    dataset = load_and_validate_results(sample_linear_csv, model="linear")
    # Row index 8 has p_value = 0.0
    assert dataset.zero_pvalue_count == 1
    # Check that raw p_value is still 0.0 (unmutated)
    zero_row = dataset.valid_df[dataset.valid_df["is_underflow_zero"]].iloc[0]
    assert zero_row["p_value"] == 0.0
    # Check display -log10(p) is floored
    assert zero_row["display_neglog10_p"] == min(-math.log10(DEFAULT_PVALUE_FLOOR), 300.0)


def test_10_synonymous_column_mapping(tmp_path):
    p = tmp_path / "synonyms.csv"
    # Using rsid, beta, se, t_stat, pval
    df = pd.DataFrame({
        "rsid": ["rs101"], "variant_index": [0], "chromosome": [1],
        "position": [500], "n_samples": [2048], "beta": [0.25],
        "se": [0.05], "t_stat": [5.0], "pval": [1e-6], "status": ["OK"],
    })
    df.to_csv(p, index=False)
    dataset = load_and_validate_results(p, model="linear")
    assert dataset.valid_variants == 1
    assert dataset.valid_df.iloc[0]["variant_id"] == "rs101"
    assert dataset.valid_df.iloc[0]["effect_beta"] == 0.25
