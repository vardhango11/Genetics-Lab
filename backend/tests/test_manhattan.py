"""
tests/test_manhattan.py - Unit Tests for Manhattan Plot Generation.
Covers:
- Single chromosome coordinate handling
- Multi-chromosome cumulative offsets
- Bonferroni and conventional threshold lines
- Known causal variant annotations
- Top significant variant annotations
- Figure creation and Matplotlib resource hygiene
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from visualizations.manhattan import plot_manhattan
from visualizations.load_results import GWASResultDataset


@pytest.fixture
def multi_chr_dataset():
    # 20 variants across 3 chromosomes
    df = pd.DataFrame({
        "variant_id": [f"rs{i:04d}" for i in range(20)],
        "variant_index": list(range(20)),
        "chromosome": [1] * 8 + [2] * 6 + [3] * 6,
        "position": [1000 * (i + 1) for i in range(8)] + [500 * (i + 1) for i in range(6)] + [200 * (i + 1) for i in range(6)],
        "sample_count": [2048] * 20,
        "effect_beta": [0.1] * 20,
        "standard_error": [0.05] * 20,
        "statistic": [2.0] * 20,
        "p_value": [0.5] * 18 + [1e-8, 1e-12],  # 2 highly significant
        "status": ["OK"] * 20,
        "display_neglog10_p": [-np.log10(0.5)] * 18 + [8.0, 12.0],
    })
    return GWASResultDataset(
        df=df,
        valid_df=df,
        excluded_df=pd.DataFrame(),
        model="linear",
        source_file="mock.csv",
        total_variants=20,
        valid_variants=20,
        excluded_variants=0,
        status_counts={"OK": 20},
        zero_pvalue_count=0,
        display_pvalue_floor=1e-300,
        sample_count=2048,
    )


@pytest.fixture
def single_chr_dataset():
    df = pd.DataFrame({
        "variant_id": [f"rs{i:04d}" for i in range(15)],
        "variant_index": list(range(15)),
        "chromosome": [1] * 15,
        "position": [100_000 * (i + 1) for i in range(15)],
        "sample_count": [2048] * 15,
        "effect_beta": [0.1] * 15,
        "standard_error": [0.05] * 15,
        "statistic": [2.0] * 15,
        "p_value": [0.1] * 14 + [1e-5],
        "status": ["OK"] * 15,
        "display_neglog10_p": [1.0] * 14 + [5.0],
    })
    return GWASResultDataset(
        df=df,
        valid_df=df,
        excluded_df=pd.DataFrame(),
        model="linear",
        source_file="mock_single.csv",
        total_variants=15,
        valid_variants=15,
        excluded_variants=0,
        status_counts={"OK": 15},
        zero_pvalue_count=0,
        display_pvalue_floor=1e-300,
        sample_count=2048,
    )


def test_01_single_chromosome_plotting(tmp_path, single_chr_dataset):
    out_file = tmp_path / "manhattan_single.png"
    meta = plot_manhattan(single_chr_dataset, output_path=out_file)
    assert out_file.is_file()
    assert out_file.stat().st_size > 1000
    assert meta["single_chromosome"] is True
    assert meta["variants_tested"] == 15
    # Matplotlib figure must be closed
    assert len(plt.get_fignums()) == 0


def test_02_multi_chromosome_plotting(tmp_path, multi_chr_dataset):
    out_file = tmp_path / "manhattan_multi.png"
    meta = plot_manhattan(multi_chr_dataset, output_path=out_file)
    assert out_file.is_file()
    assert meta["single_chromosome"] is False
    assert len(meta["chromosomes_present"]) == 3
    assert meta["variants_tested"] == 20
    assert meta["significant_variant_count"] == 2
    assert len(plt.get_fignums()) == 0


def test_03_bonferroni_threshold_calculation(tmp_path, multi_chr_dataset):
    out_file = tmp_path / "manhattan_bonf.png"
    # alpha=0.05, M=20 -> Bonferroni p = 0.05 / 20 = 0.0025 -> -log10(0.0025) ≈ 2.60206
    meta = plot_manhattan(multi_chr_dataset, output_path=out_file, alpha=0.05)
    assert abs(meta["bonferroni_threshold"] - 2.6021) < 1e-3


def test_04_causal_variant_annotation(tmp_path, multi_chr_dataset):
    out_file = tmp_path / "manhattan_causal.png"
    causal_df = pd.DataFrame({"variant_id": ["rs0018", "rs0019"]})
    meta = plot_manhattan(multi_chr_dataset, output_path=out_file, causal_variants_df=causal_df)
    assert meta["causal_annotated_count"] == 2


def test_05_unsorted_chromosome_input(tmp_path):
    # Pass DataFrame with rows out of order
    df = pd.DataFrame({
        "variant_id": ["rs1", "rs2", "rs3"],
        "variant_index": [0, 1, 2],
        "chromosome": [3, 1, 2],
        "position": [300, 100, 200],
        "sample_count": [100, 100, 100],
        "effect_beta": [0.1, 0.2, 0.3],
        "standard_error": [0.05, 0.05, 0.05],
        "statistic": [2.0, 4.0, 6.0],
        "p_value": [0.05, 0.01, 0.001],
        "status": ["OK", "OK", "OK"],
    })
    out_file = tmp_path / "manhattan_unsorted.png"
    meta = plot_manhattan(df, output_path=out_file)
    assert out_file.is_file()
    assert meta["chromosomes_present"] == ["1", "2", "3"]


def test_06_empty_dataset_rejection(tmp_path):
    empty_df = pd.DataFrame(columns=["p_value", "chromosome", "position"])
    with pytest.raises(ValueError, match="0 valid variants"):
        plot_manhattan(empty_df, output_path=tmp_path / "empty.png")
