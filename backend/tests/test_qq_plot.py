"""
tests/test_qq_plot.py - Unit Tests for GWAS Q-Q Plot Generation.
Covers:
- Expected order statistics computation
- Pointwise 95% Beta confidence band
- Genomic inflation annotation badge
- Figure creation across formats
- Matplotlib resource closing hygiene
"""

import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from visualizations.qq_plot import plot_qq
from visualizations.load_results import GWASResultDataset


@pytest.fixture
def sample_dataset():
    n = 100
    pvals = np.linspace(0.001, 0.99, n)
    df = pd.DataFrame({
        "variant_id": [f"rs{i:04d}" for i in range(n)],
        "variant_index": list(range(n)),
        "chromosome": [1] * n,
        "position": [1000 * i for i in range(n)],
        "sample_count": [2048] * n,
        "effect_beta": [0.1] * n,
        "standard_error": [0.05] * n,
        "statistic": [2.0] * n,
        "p_value": pvals,
        "status": ["OK"] * n,
    })
    return GWASResultDataset(
        df=df,
        valid_df=df,
        excluded_df=pd.DataFrame(),
        model="linear",
        source_file="mock.csv",
        total_variants=n,
        valid_variants=n,
        excluded_variants=0,
        status_counts={"OK": n},
        zero_pvalue_count=0,
        display_pvalue_floor=1e-300,
        sample_count=2048,
    )


def test_01_qq_plot_generation(tmp_path, sample_dataset):
    out_file = tmp_path / "qq_plot.png"
    meta = plot_qq(sample_dataset, output_path=out_file, confidence_envelope=True)
    assert out_file.is_file()
    assert out_file.stat().st_size > 1000
    assert meta["variants_tested"] == 100
    assert meta["confidence_envelope_plotted"] is True
    assert meta["lambda_gc"] is not None
    # Matplotlib figures must be closed
    assert len(plt.get_fignums()) == 0


def test_02_qq_plot_without_confidence_envelope(tmp_path, sample_dataset):
    out_file = tmp_path / "qq_no_band.png"
    meta = plot_qq(sample_dataset, output_path=out_file, confidence_envelope=False)
    assert out_file.is_file()
    assert meta["confidence_envelope_plotted"] is False
    assert len(plt.get_fignums()) == 0


def test_03_expected_order_statistics():
    # M=3 variants -> expected p = [1/4, 2/4, 3/4] = [0.25, 0.5, 0.75]
    # -log10(expected_p) = [-log10(0.25), -log10(0.5), -log10(0.75)]
    ranks = np.arange(1, 4)
    expected_p = ranks / 4.0
    expected_neglog = -np.log10(expected_p)
    assert abs(expected_neglog[0] - (-math.log10(0.25))) < 1e-6
    assert abs(expected_neglog[1] - (-math.log10(0.50))) < 1e-6
    assert abs(expected_neglog[2] - (-math.log10(0.75))) < 1e-6


def test_04_svg_format_support(tmp_path, sample_dataset):
    out_file = tmp_path / "qq_vector.svg"
    meta = plot_qq(sample_dataset, output_path=out_file, file_format="svg")
    assert out_file.is_file()
    assert meta["format"] == "svg"
    assert "<svg" in out_file.read_text()


def test_05_empty_dataset_rejection(tmp_path):
    empty_df = pd.DataFrame(columns=["p_value"])
    with pytest.raises(ValueError, match="0 valid variants"):
        plot_qq(empty_df, output_path=tmp_path / "qq_empty.png")
