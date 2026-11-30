"""
visualizations/manhattan.py - Publication-Quality Manhattan Plot Generator.

Generates high-resolution Manhattan plots displaying association -log10(p) across
chromosomes or genomic coordinates, with alternating colorblind-friendly styling,
Bonferroni and conventional GWAS significance lines, and planted causal SNP annotations.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualizations.load_results import GWASResultDataset


# Colorblind-friendly alternating palette for chromosomes
PALETTE_PRIMARY = "#2b5c8f"    # Deep Slate Blue
PALETTE_SECONDARY = "#7097c2"  # Steel Light Blue
COLOR_BONFERRONI = "#d62728"   # Crimson Red
COLOR_GWAS_LINE = "#7f7f7f"    # Neutral Grey
COLOR_CAUSAL = "#2ca02c"       # Forest Green (Diamond)


def natural_sort_key(chr_str: str) -> Tuple[int, str]:
    """Helper to sort chromosomes naturally (1, 2, ..., 22, X, Y, MT)."""
    clean = str(chr_str).replace("chr", "").upper()
    try:
        return (0, f"{int(clean):04d}")
    except ValueError:
        return (1, clean)


def plot_manhattan(
    results_data: Union[GWASResultDataset, pd.DataFrame],
    output_path: Path | str,
    causal_variants_df: Optional[pd.DataFrame] = None,
    alpha: float = 0.05,
    top_n_annotate: int = 5,
    title: Optional[str] = None,
    dpi: int = 300,
    file_format: str = "png",
) -> Dict[str, Any]:
    """
    Renders a publication-quality Manhattan plot.

    Args:
        results_data: GWASResultDataset or validated DataFrame with GWAS results.
        output_path: Destination path for the saved image.
        causal_variants_df: Optional DataFrame with planted causal SNPs.
        alpha: Genome-wide family-wise significance level (default 0.05).
        top_n_annotate: Maximum number of top significant SNPs to label with text.
        title: Custom plot title (optional).
        dpi: Resolution in dots per inch (default 300).
        file_format: Image file format ('png', 'svg', 'pdf').

    Returns:
        Dictionary containing plotting metadata, thresholds, and variant counts.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(results_data, GWASResultDataset):
        valid_df = results_data.valid_df.copy()
        model_name = results_data.model.capitalize()
        sample_count = results_data.sample_count
    else:
        if len(results_data) == 0:
            raise ValueError("Cannot render Manhattan plot: 0 valid variants in results dataset.")
        num_p = pd.to_numeric(results_data["p_value"], errors="coerce")
        valid_mask = num_p.notna() & np.isfinite(num_p)
        if "status" in results_data.columns:
            valid_mask &= (results_data["status"] == "OK")
        valid_df = results_data[valid_mask].copy()
        valid_df["p_value"] = num_p[valid_mask]
        model_name = "GWAS"
        sample_count = None

    m_tested = len(valid_df)
    if m_tested == 0:
        raise ValueError("Cannot render Manhattan plot: 0 valid variants in results dataset.")

    # Ensure chromosome is string
    valid_df["chromosome"] = valid_df["chromosome"].astype(str)

    # Compute Bonferroni threshold
    bonferroni_p = alpha / m_tested
    bonferroni_neglog10 = -math.log10(bonferroni_p)
    conventional_gwas_neglog10 = -math.log10(5e-8)  # 7.30103

    # Ensure display_neglog10_p is computed
    if "display_neglog10_p" not in valid_df.columns:
        pvals = valid_df["p_value"].values
        floored_pvals = np.where(pvals == 0.0, 1e-300, pvals)
        valid_df["display_neglog10_p"] = -np.log10(floored_pvals)

    # Sort by chromosome and position
    valid_df["chr_sort_key"] = valid_df["chromosome"].apply(natural_sort_key)
    valid_df = valid_df.sort_values(by=["chr_sort_key", "position"])

    unique_chroms = sorted(valid_df["chromosome"].unique(), key=natural_sort_key)
    is_single_chromosome = len(unique_chroms) == 1

    fig, ax = plt.subplots(figsize=(12, 6), dpi=dpi)

    chr_ticks = []
    chr_labels = []

    if is_single_chromosome:
        chr_name = unique_chroms[0]
        # Single chromosome: plot against position in megabases (Mbp)
        x_coords = valid_df["position"] / 1_000_000.0
        ax.scatter(
            x_coords,
            valid_df["display_neglog10_p"],
            c=PALETTE_PRIMARY,
            s=18,
            alpha=0.75,
            edgecolors="none",
            rasterized=True if m_tested > 10000 else False,
            label="Variants",
        )
        ax.set_xlabel(f"Genomic Position on Chromosome {chr_name} (Mbp)", fontsize=11, fontweight="bold")
    else:
        # Multiple chromosomes: construct cumulative offsets with gap padding
        chr_offsets = {}
        cumulative_offset = 0.0

        for ch in unique_chroms:
            ch_sub = valid_df[valid_df["chromosome"] == ch]
            max_pos = ch_sub["position"].max()
            min_pos = ch_sub["position"].min()
            span = max(max_pos - min_pos, 1)

            chr_offsets[ch] = cumulative_offset
            midpoint = cumulative_offset + (min_pos + max_pos) / 2.0
            chr_ticks.append(midpoint)
            chr_labels.append(str(ch))

            gap_padding = max(500_000, int(span * 0.03))
            cumulative_offset += max_pos + gap_padding

        x_coords = valid_df["position"] + valid_df["chromosome"].map(chr_offsets)
        valid_df["cumulative_x"] = x_coords

        # Plot alternating colors
        for i, ch in enumerate(unique_chroms):
            ch_mask = (valid_df["chromosome"] == ch)
            color = PALETTE_PRIMARY if (i % 2 == 0) else PALETTE_SECONDARY
            ax.scatter(
                x_coords[ch_mask],
                valid_df.loc[ch_mask, "display_neglog10_p"],
                c=color,
                s=16,
                alpha=0.75,
                edgecolors="none",
                rasterized=True if m_tested > 10000 else False,
            )

        ax.set_xticks(chr_ticks)
        ax.set_xticklabels(chr_labels, fontsize=9)
        ax.set_xlabel("Chromosome", fontsize=11, fontweight="bold")

    # Add Horizontal Significance Reference Lines
    ax.axhline(
        y=bonferroni_neglog10,
        color=COLOR_BONFERRONI,
        linestyle="--",
        linewidth=1.2,
        label=f"Bonferroni α={alpha} (p={bonferroni_p:.2e})",
    )
    if bonferroni_neglog10 != conventional_gwas_neglog10:
        ax.axhline(
            y=conventional_gwas_neglog10,
            color=COLOR_GWAS_LINE,
            linestyle=":",
            linewidth=1.0,
            label="Conventional GWAS (p=5.0e-08)",
        )

    # Highlight Planted Causal Variants if metadata provided
    causal_annotated_count = 0
    if causal_variants_df is not None and not causal_variants_df.empty:
        causal_ids = set()
        if "variant_id" in causal_variants_df.columns:
            causal_ids.update(causal_variants_df["variant_id"].astype(str))
        if "rsid" in causal_variants_df.columns:
            causal_ids.update(causal_variants_df["rsid"].astype(str))

        causal_mask = valid_df["variant_id"].astype(str).isin(causal_ids)
        if causal_mask.any():
            causal_df_sub = valid_df[causal_mask]
            causal_x = x_coords[causal_mask] if is_single_chromosome else causal_df_sub["cumulative_x"]
            ax.scatter(
                causal_x,
                causal_df_sub["display_neglog10_p"],
                marker="D",
                s=55,
                c=COLOR_CAUSAL,
                edgecolors="black",
                linewidth=0.8,
                label=f"Planted Causal SNPs (N={len(causal_df_sub)})",
                zorder=5,
            )
            causal_annotated_count = len(causal_df_sub)

    # Annotate Top Significant Variants
    sig_mask = valid_df["display_neglog10_p"] >= bonferroni_neglog10
    significant_count = int(sig_mask.sum())

    if significant_count > 0 and top_n_annotate > 0:
        top_sig = valid_df[sig_mask].nlargest(top_n_annotate, "display_neglog10_p")
        for _, row in top_sig.iterrows():
            px = row["position"] / 1_000_000.0 if is_single_chromosome else row["cumulative_x"]
            py = row["display_neglog10_p"]
            ax.annotate(
                str(row["variant_id"]),
                xy=(px, py),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                fontweight="bold",
                color="#111111",
            )

    # Configure axes, title, and styling
    ax.set_ylabel(r"$-\log_{10}(p)$", fontsize=11, fontweight="bold")
    max_y = max(valid_df["display_neglog10_p"].max(), bonferroni_neglog10, conventional_gwas_neglog10)
    ax.set_ylim(bottom=0.0, top=max_y * 1.12 + 0.5)

    if title:
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    else:
        sample_txt = f", N={sample_count}" if sample_count else ""
        ax.set_title(
            f"Manhattan Plot — {model_name} GWAS ({m_tested:,d} Variants Tested{sample_txt})",
            fontsize=13,
            fontweight="bold",
            pad=12,
        )

    ax.grid(axis="y", linestyle=":", alpha=0.6, color="#cccccc")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_p, dpi=dpi, format=file_format)
    plt.close(fig)

    return {
        "output_path": str(out_p.resolve()),
        "model": model_name.lower(),
        "variants_tested": m_tested,
        "single_chromosome": is_single_chromosome,
        "chromosomes_present": unique_chroms,
        "bonferroni_threshold": round(bonferroni_neglog10, 4),
        "significant_variant_count": significant_count,
        "causal_annotated_count": causal_annotated_count,
        "dpi": dpi,
        "format": file_format,
    }
