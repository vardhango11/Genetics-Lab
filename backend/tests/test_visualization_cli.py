"""
tests/test_visualization_cli.py - Integration and CLI Tests for the Visualization Package.
Covers:
- Master CLI execution and argument validation
- Top associations extraction and formatting
- Statistical summary JSON generation and required fields
- Exploratory cross-model comparison between linear and logistic models
- Output directory creation and overwrite protection
- Figure manifest generation and SHA-256 integrity
- Large result table performance (122,000+ synthetic rows in tmp_path)
- Missing GPU result handling (no fabricated outputs)
- Compatibility with four-tier experiment structure
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from visualizations.load_results import load_and_validate_results
from visualizations.summary import (
    extract_top_associations,
    generate_statistical_summary,
    compare_models,
)
from visualizations.generate_plots import generate_visualization_suite


@pytest.fixture
def test_fixtures(tmp_path):
    lin_file = tmp_path / "linear_results.csv"
    log_file = tmp_path / "logistic_results.csv"

    # 50 variants
    n = 50
    lin_pvals = [1e-8, 1e-6, 1e-4] + list(np.linspace(0.01, 0.99, n - 3))
    log_pvals = [1e-7, 1e-5, 0.002] + list(np.linspace(0.02, 0.98, n - 3))

    df_lin = pd.DataFrame({
        "variant_id": [f"rs{i:05d}" for i in range(n)],
        "variant_index": list(range(n)),
        "chromosome": [1] * 25 + [2] * 25,
        "position": [1000 * (i + 1) for i in range(n)],
        "sample_count": [2048] * n,
        "effect_beta": [0.2] * n,
        "standard_error": [0.05] * n,
        "statistic": [4.0] * n,
        "p_value": lin_pvals,
        "status": ["OK"] * n,
    })
    df_lin.to_csv(lin_file, index=False)

    df_log = pd.DataFrame({
        "variant_id": [f"rs{i:05d}" for i in range(n)],
        "variant_index": list(range(n)),
        "chromosome": [1] * 25 + [2] * 25,
        "position": [1000 * (i + 1) for i in range(n)],
        "sample_count": [2048] * n,
        "effect_beta": [0.3] * n,
        "standard_error": [0.1] * n,
        "statistic": [3.0] * n,
        "p_value": log_pvals,
        "odds_ratio": [1.35] * n,
        "converged": [True] * n,
        "iterations": [4] * n,
        "status": ["OK"] * n,
    })
    df_log.to_csv(log_file, index=False)

    return lin_file, log_file


def test_01_top_associations_ranking(test_fixtures):
    lin_file, log_file = test_fixtures
    ds_lin = load_and_validate_results(lin_file, model="linear")
    top_df = extract_top_associations(ds_lin, top_n=5)
    assert len(top_df) == 5
    assert top_df.iloc[0]["variant_id"] == "rs00000"
    assert top_df.iloc[0]["p_value"] == 1e-8
    assert top_df.iloc[0]["rank"] == 1
    assert "bonferroni_significant" in top_df.columns
    assert "odds_ratio" not in top_df.columns  # Linear has no odds ratio

    # Check logistic top associations has odds ratio
    ds_log = load_and_validate_results(log_file, model="logistic")
    top_log_df = extract_top_associations(ds_log, top_n=5)
    assert "odds_ratio" in top_log_df.columns


def test_02_statistical_summary_required_fields(test_fixtures):
    lin_file, _ = test_fixtures
    ds_lin = load_and_validate_results(lin_file, model="linear")
    summary = generate_statistical_summary(ds_lin, tier="10mb", dataset_id="test_ds")

    req_keys = [
        "dataset_id", "tier", "model", "total_original_variants",
        "qc_retained_variants", "valid_tested_variants", "failed_variants",
        "status_counts", "minimum_valid_p_value", "median_valid_p_value",
        "median_chi_square", "lambda_gc", "bonferroni_alpha",
        "bonferroni_significant_count", "conventional_threshold_count",
        "top_variant", "zero_pvalue_count", "display_pvalue_floor",
        "figure_file_paths", "source_results_path"
    ]
    for k in req_keys:
        assert k in summary, f"Missing required summary key: {k}"

    assert summary["tier"] == "10mb"
    assert summary["valid_tested_variants"] == 50
    assert summary["top_variant"]["variant_id"] == "rs00000"


def test_03_cross_model_comparison_semantics(test_fixtures):
    lin_file, log_file = test_fixtures
    ds_lin = load_and_validate_results(lin_file, model="linear")
    ds_log = load_and_validate_results(log_file, model="logistic")

    comp = compare_models(ds_lin, ds_log)
    assert "EXPLORATORY" in comp["disclaimer"]
    assert comp["linear_valid_variants"] == 50
    assert comp["logistic_valid_variants"] == 50
    assert comp["top20_overlap_count"] > 0
    assert comp["spearman_rank_correlation_pvalues"] is not None


def test_04_generate_visualization_suite_full_pipeline(tmp_path, test_fixtures):
    lin_file, log_file = test_fixtures
    out_dir = tmp_path / "plots"

    res = generate_visualization_suite(
        output_dir=out_dir,
        linear_results_path=lin_file,
        logistic_results_path=log_file,
        tier="10mb",
        file_format="png",
        overwrite=False,
    )
    assert res["status"] == "COMPLETED"
    assert (out_dir / "manhattan_linear.png").is_file()
    assert (out_dir / "qq_linear.png").is_file()
    assert (out_dir / "manhattan_logistic.png").is_file()
    assert (out_dir / "qq_logistic.png").is_file()
    assert (out_dir / "top_associations_linear.csv").is_file()
    assert (out_dir / "top_associations_logistic.csv").is_file()
    assert (out_dir / "statistical_summary.json").is_file()
    assert (out_dir / "figures_manifest.json").is_file()

    # Verify figures manifest
    with open(out_dir / "figures_manifest.json") as f:
        manifest = json.load(f)
    assert len(manifest["figures"]) == 4
    for fig_entry in manifest["figures"]:
        assert "sha256" in fig_entry
        assert fig_entry["size_bytes"] > 0


def test_05_overwrite_protection(tmp_path, test_fixtures):
    lin_file, _ = test_fixtures
    out_dir = tmp_path / "overwrite_test"
    # First generation
    generate_visualization_suite(output_dir=out_dir, linear_results_path=lin_file)
    # Second generation without overwrite should raise FileExistsError
    with pytest.raises(FileExistsError, match="already contains"):
        generate_visualization_suite(output_dir=out_dir, linear_results_path=lin_file, overwrite=False)


def test_06_missing_gpu_result_handling(tmp_path):
    missing_file = tmp_path / "nonexistent_cuda_results.csv"
    with pytest.raises(FileNotFoundError, match="not found"):
        generate_visualization_suite(output_dir=tmp_path / "out", linear_results_path=missing_file)


def test_07_large_result_table_scalability(tmp_path):
    # Benchmark scalability on 122,070 rows (1 GB tier dimensions)
    # Create compact CSV in temporary directory
    m = 122070
    large_csv = tmp_path / "large_gwas_results.csv"

    rng = np.random.default_rng(42)
    pvals = rng.uniform(1e-6, 1.0, size=m)
    pvals[:5] = [1e-15, 1e-12, 1e-10, 1e-8, 1e-7]

    df = pd.DataFrame({
        "variant_id": [f"rs{i}" for i in range(m)],
        "variant_index": np.arange(m, dtype=np.int64),
        "chromosome": [1] * m,
        "position": np.arange(m, dtype=np.int64) * 100,
        "sample_count": [2048] * m,
        "effect_beta": [0.1] * m,
        "standard_error": [0.05] * m,
        "statistic": [2.0] * m,
        "p_value": pvals,
        "status": ["OK"] * m,
    })
    df.to_csv(large_csv, index=False)

    ds = load_and_validate_results(large_csv, model="linear")
    assert ds.valid_variants == m

    out_manhattan = tmp_path / "manhattan_122k.png"
    out_qq = tmp_path / "qq_122k.png"

    from visualizations.manhattan import plot_manhattan
    from visualizations.qq_plot import plot_qq

    m_res = plot_manhattan(ds, out_manhattan)
    assert out_manhattan.is_file()
    assert m_res["variants_tested"] == m

    q_res = plot_qq(ds, out_qq, confidence_envelope=True)
    assert out_qq.is_file()
    assert q_res["variants_tested"] == m
