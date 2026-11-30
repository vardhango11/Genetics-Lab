"""
visualizations/summary.py - Statistical Association Summaries and Cross-Model Reporting.

Generates structured statistical summaries, top association rankings, and exploratory
comparative evaluations across linear and logistic GWAS regression outputs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import scipy.stats as stats

from visualizations.load_results import GWASResultDataset
from visualizations.genomic_inflation import calculate_genomic_inflation


def extract_top_associations(
    results_data: Union[GWASResultDataset, pd.DataFrame],
    top_n: int = 20,
    alpha: float = 0.05,
    output_csv_path: Optional[Path | str] = None,
) -> pd.DataFrame:
    """
    Extracts, ranks, and formats the strongest valid association signals.

    Args:
        results_data: Validated GWASResultDataset or DataFrame.
        top_n: Number of top signals to return (default 20).
        alpha: Nominal alpha for Bonferroni threshold calculation (default 0.05).
        output_csv_path: Optional path to save the formatted top associations table.

    Returns:
        Formatted pandas DataFrame sorted by p-value ascending.
    """
    if isinstance(results_data, GWASResultDataset):
        valid_df = results_data.valid_df.copy()
        model_name = results_data.model
    else:
        valid_mask = results_data["p_value"].notna() & np.isfinite(results_data["p_value"])
        if "status" in results_data.columns:
            valid_mask &= (results_data["status"] == "OK")
        valid_df = results_data[valid_mask].copy()
        model_name = "linear"

    m_tested = len(valid_df)
    if m_tested == 0:
        return pd.DataFrame()

    bonferroni_p = alpha / m_tested

    # Sort ascending by p-value, resolving ties with absolute test statistic descending
    sort_cols = ["p_value"]
    ascending_orders = [True]
    if "statistic" in valid_df.columns:
        valid_df["abs_statistic"] = valid_df["statistic"].abs()
        sort_cols.append("abs_statistic")
        ascending_orders.append(False)

    sorted_df = valid_df.sort_values(by=sort_cols, ascending=ascending_orders).head(top_n).copy()

    # Build standardized output columns
    sorted_df["rank"] = np.arange(1, len(sorted_df) + 1)
    sorted_df["bonferroni_significant"] = sorted_df["p_value"] <= bonferroni_p
    sorted_df["model"] = model_name

    col_order = [
        "rank", "variant_id", "variant_index", "chromosome", "position",
        "effect_beta", "standard_error", "statistic", "p_value",
        "bonferroni_significant", "model"
    ]
    if "odds_ratio" in sorted_df.columns and model_name == "logistic":
        col_order.insert(8, "odds_ratio")

    # Filter to existing columns
    final_cols = [c for c in col_order if c in sorted_df.columns]
    top_df = sorted_df[final_cols].copy()

    if output_csv_path:
        out_p = Path(output_csv_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        top_df.to_csv(out_p, index=False)

    return top_df


def generate_statistical_summary(
    results_data: GWASResultDataset,
    tier: Optional[str] = None,
    dataset_id: Optional[str] = None,
    alpha: float = 0.05,
    figure_paths: Optional[Dict[str, str]] = None,
    output_json_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Constructs a comprehensive statistical association summary report for a GWAS model run.

    Args:
        results_data: Validated GWASResultDataset instance.
        tier: Workload tier identifier (e.g. '10mb', '100mb').
        dataset_id: Dataset identifier string.
        alpha: Significance level for Bonferroni calculation (default 0.05).
        figure_paths: Dictionary mapping figure labels to generated file paths.
        output_json_path: Optional destination path for JSON export.

    Returns:
        Structured summary dictionary.
    """
    valid_df = results_data.valid_df
    m_tested = len(valid_df)

    # Compute inflation metrics
    inflation = calculate_genomic_inflation(
        valid_df["p_value"].values if m_tested > 0 else np.array([]),
        min_variants=10,
        pvalue_floor=results_data.display_pvalue_floor,
    )

    bonferroni_p = (alpha / m_tested) if m_tested > 0 else None
    bonferroni_sig_count = int((valid_df["p_value"] <= bonferroni_p).sum()) if (bonferroni_p and m_tested > 0) else 0
    conventional_sig_count = int((valid_df["p_value"] <= 5e-8).sum()) if m_tested > 0 else 0

    # Top variant details
    top_variant_id = None
    top_variant_index = None
    top_variant_chromosome = None
    top_variant_position = None
    top_variant_beta = None
    top_variant_p_value = None

    if m_tested > 0:
        top_row = valid_df.sort_values(by="p_value", ascending=True).iloc[0]
        top_variant_id = str(top_row.get("variant_id", ""))
        top_variant_index = int(top_row.get("variant_index", -1))
        top_variant_chromosome = str(top_row.get("chromosome", ""))
        top_variant_position = int(top_row.get("position", 0)) if pd.notna(top_row.get("position")) else None
        top_variant_beta = round(float(top_row.get("effect_beta", 0.0)), 6)
        top_variant_p_value = float(top_row.get("p_value", 1.0))

    min_p = float(valid_df["p_value"].min()) if m_tested > 0 else None
    med_p = float(valid_df["p_value"].median()) if m_tested > 0 else None

    summary = {
        "dataset_id": dataset_id,
        "tier": tier,
        "model": results_data.model,
        "total_original_variants": results_data.total_variants,
        "qc_retained_variants": results_data.total_variants,
        "valid_tested_variants": m_tested,
        "failed_variants": results_data.excluded_variants,
        "status_counts": results_data.status_counts,
        "minimum_valid_p_value": min_p,
        "median_valid_p_value": round(med_p, 6) if med_p is not None else None,
        "median_chi_square": inflation.get("median_chi2"),
        "lambda_gc": inflation.get("lambda_gc"),
        "inflation_interpretation": inflation.get("interpretation"),
        "bonferroni_alpha": alpha,
        "bonferroni_threshold_p": bonferroni_p,
        "bonferroni_significant_count": bonferroni_sig_count,
        "conventional_threshold_count": conventional_sig_count,
        "top_variant": {
            "variant_id": top_variant_id,
            "variant_index": top_variant_index,
            "chromosome": top_variant_chromosome,
            "position": top_variant_position,
            "effect_beta": top_variant_beta,
            "p_value": top_variant_p_value,
        },
        "zero_pvalue_count": results_data.zero_pvalue_count,
        "display_pvalue_floor": results_data.display_pvalue_floor,
        "figure_file_paths": figure_paths or {},
        "source_results_path": results_data.source_file,
    }

    if output_json_path:
        out_p = Path(output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary


def compare_models(
    linear_dataset: GWASResultDataset,
    logistic_dataset: GWASResultDataset,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Performs exploratory comparison of association outputs between linear and logistic GWAS.

    Scientific Disclaimer:
        Linear GWAS (continuous trait) and Logistic GWAS (binary case-control) evaluate
        fundamentally different likelihood models. Standard effect sizes, odds ratios,
        and test statistics cannot be directly equated.
    """
    lin_valid = linear_dataset.valid_df
    log_valid = logistic_dataset.valid_df

    lin_m = len(lin_valid)
    log_m = len(log_valid)

    lin_bonf = alpha / lin_m if lin_m > 0 else 0.0
    log_bonf = alpha / log_m if log_m > 0 else 0.0

    lin_sig = set(lin_valid[lin_valid["p_value"] <= lin_bonf]["variant_id"].astype(str)) if lin_m > 0 else set()
    log_sig = set(log_valid[log_valid["p_value"] <= log_bonf]["variant_id"].astype(str)) if log_m > 0 else set()

    sig_intersection = sorted(list(lin_sig.intersection(log_sig)))
    sig_jaccard = len(sig_intersection) / max(len(lin_sig.union(log_sig)), 1)

    # Top 20 rank agreement
    top_lin = set(lin_valid.sort_values(by="p_value").head(20)["variant_id"].astype(str)) if lin_m > 0 else set()
    top_log = set(log_valid.sort_values(by="p_value").head(20)["variant_id"].astype(str)) if log_m > 0 else set()
    top20_overlap = sorted(list(top_lin.intersection(top_log)))

    # Rank correlation across common variants
    spearman_corr = None
    spearman_pval = None
    if lin_m > 0 and log_m > 0:
        common = pd.merge(
            lin_valid[["variant_id", "p_value"]].rename(columns={"p_value": "p_lin"}),
            log_valid[["variant_id", "p_value"]].rename(columns={"p_value": "p_log"}),
            on="variant_id",
        )
        if len(common) >= 5:
            res = stats.spearmanr(common["p_lin"], common["p_log"])
            spearman_corr = round(float(res.statistic), 4)
            spearman_pval = float(res.pvalue)

    return {
        "disclaimer": (
            "EXPLORATORY COMPARISON ONLY: Linear and Logistic GWAS analyze distinct phenotypes "
            "(continuous vs. case-control). Effect sizes, odds ratios, and p-values are not directly "
            "interchangeable and represent separate likelihood models."
        ),
        "linear_valid_variants": lin_m,
        "logistic_valid_variants": log_m,
        "linear_significant_count": len(lin_sig),
        "logistic_significant_count": len(log_sig),
        "significant_overlap_count": len(sig_intersection),
        "significant_jaccard_similarity": round(sig_jaccard, 4),
        "significant_common_snps": sig_intersection,
        "top20_overlap_count": len(top20_overlap),
        "top20_common_snps": top20_overlap,
        "spearman_rank_correlation_pvalues": spearman_corr,
        "spearman_pvalue": spearman_pval,
    }
