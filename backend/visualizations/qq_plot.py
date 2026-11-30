"""
visualizations/qq_plot.py - Statistical Q-Q Plot Generator with Pointwise Beta Envelope.

Generates high-resolution Quantile-Quantile (Q-Q) plots comparing observed association
-log10(p) against expected theoretical null uniform order statistics, with pointwise
95% Beta confidence bands and Genomic Inflation Factor (lambda_GC) annotations.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Union

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

from visualizations.load_results import GWASResultDataset, DEFAULT_PVALUE_FLOOR
from visualizations.genomic_inflation import calculate_genomic_inflation


COLOR_POINTS = "#2b5c8f"    # Deep Slate Blue
COLOR_DIAGONAL = "#d62728"  # Crimson Red
COLOR_ENVELOPE = "#b0c4de"  # Light Steel Blue


def plot_qq(
    results_data: Union[GWASResultDataset, pd.DataFrame],
    output_path: Path | str,
    confidence_envelope: bool = True,
    title: Optional[str] = None,
    dpi: int = 300,
    file_format: str = "png",
) -> Dict[str, Any]:
    """
    Renders a statistically rigorous GWAS Q-Q plot.

    Args:
        results_data: GWASResultDataset or DataFrame with valid association p-values.
        output_path: Destination file path for the figure.
        confidence_envelope: Whether to draw pointwise 95% Beta distribution confidence band.
        title: Custom plot title (optional).
        dpi: Resolution in dots per inch (default 300).
        file_format: Output format ('png', 'svg', 'pdf').

    Returns:
        Dictionary containing Q-Q metadata, lambda_GC, sample sizes, and coordinate bounds.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(results_data, GWASResultDataset):
        valid_df = results_data.valid_df
        model_name = results_data.model.capitalize()
        p_floor = results_data.display_pvalue_floor
    else:
        if len(results_data) == 0:
            raise ValueError("Cannot render Q-Q plot: 0 valid variants in results dataset.")
        num_p = pd.to_numeric(results_data["p_value"], errors="coerce")
        valid_mask = num_p.notna() & np.isfinite(num_p)
        if "status" in results_data.columns:
            valid_mask &= (results_data["status"] == "OK")
        valid_df = results_data[valid_mask].copy()
        valid_df["p_value"] = num_p[valid_mask]
        model_name = "GWAS"
        p_floor = DEFAULT_PVALUE_FLOOR

    m_tested = len(valid_df)
    if m_tested == 0:
        raise ValueError("Cannot render Q-Q plot: 0 valid variants in results dataset.")

    # Sort p-values ascending
    raw_pvals = np.sort(valid_df["p_value"].values.astype(np.float64))

    # Calculate expected null order statistics: E[p_(i)] = i / (M + 1)
    ranks = np.arange(1, m_tested + 1, dtype=np.float64)
    expected_p = ranks / (m_tested + 1.0)
    expected_neglog10 = -np.log10(expected_p)

    # Observed -log10(p) with positive display floor for underflowed zeroes
    observed_p = np.where(raw_pvals == 0.0, p_floor, raw_pvals)
    observed_neglog10 = -np.log10(observed_p)

    # Compute Genomic Inflation Factor lambda_GC
    inflation_stats = calculate_genomic_inflation(raw_pvals, min_variants=10, pvalue_floor=p_floor)
    lambda_gc = inflation_stats.get("lambda_gc")

    fig, ax = plt.subplots(figsize=(7, 7), dpi=dpi)

    # Pointwise 95% Confidence Envelope via Beta(i, M + 1 - i)
    has_envelope = False
    if confidence_envelope and m_tested > 1:
        has_envelope = True
        alpha_param = ranks
        beta_param = (m_tested + 1.0) - ranks

        # Lower and upper quantiles of p_(i) under null
        p_lower = stats.beta.ppf(0.025, alpha_param, beta_param)
        p_upper = stats.beta.ppf(0.975, alpha_param, beta_param)

        # In -log10 space, order reverses: -log10(upper) is lower bound, -log10(lower) is upper bound
        y_lower = -np.log10(p_upper)
        y_upper = -np.log10(p_lower)

        ax.fill_between(
            expected_neglog10,
            y_lower,
            y_upper,
            color=COLOR_ENVELOPE,
            alpha=0.45,
            label="Pointwise 95% CI (Beta)",
        )

    # Observed vs Expected Scatter
    ax.scatter(
        expected_neglog10,
        observed_neglog10,
        c=COLOR_POINTS,
        s=18,
        alpha=0.85,
        edgecolors="none",
        label=f"Observed SNPs (M={m_tested:,d})",
        rasterized=True if m_tested > 10000 else False,
        zorder=3,
    )

    # Diagonal Null Reference Line (y = x)
    max_axis = max(expected_neglog10.max(), observed_neglog10.max()) * 1.05 + 0.2
    ax.plot(
        [0, max_axis],
        [0, max_axis],
        color=COLOR_DIAGONAL,
        linestyle="--",
        linewidth=1.2,
        label="Null Expectation (y = x)",
        zorder=2,
    )

    # Axes configuration and limits
    ax.set_xlim(left=0.0, right=expected_neglog10.max() * 1.08)
    ax.set_ylim(bottom=0.0, top=max_axis)

    ax.set_xlabel(r"Expected $-\log_{10}(p)$", fontsize=11, fontweight="bold")
    ax.set_ylabel(r"Observed $-\log_{10}(p)$", fontsize=11, fontweight="bold")

    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    else:
        ax.set_title(f"Q–Q Plot — {model_name} GWAS", fontsize=12, fontweight="bold", pad=12)

    # Inflation factor text annotation badge
    lambda_str = fr"$\lambda_{{GC}} = {lambda_gc:.4f}$" if lambda_gc is not None else r"$\lambda_{GC}$ = N/A"
    badge_text = f"{lambda_str}\n$M = {m_tested:,d}$"
    ax.text(
        0.05,
        0.88,
        badge_text,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.9),
    )

    ax.grid(linestyle=":", alpha=0.5, color="#cccccc")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_p, dpi=dpi, format=file_format)
    plt.close(fig)

    return {
        "output_path": str(out_p.resolve()),
        "model": model_name.lower(),
        "variants_tested": m_tested,
        "lambda_gc": lambda_gc,
        "confidence_envelope_plotted": has_envelope,
        "max_observed_neglog10_p": round(float(observed_neglog10.max()), 4),
        "max_expected_neglog10_p": round(float(expected_neglog10.max()), 4),
        "dpi": dpi,
        "format": file_format,
    }
