"""
visualizations/load_results.py - Data Loader and Schema Normalizer for GWAS Association Results.

Validates and normalizes output CSV files from linear and logistic GWAS CUDA solvers,
enforcing schema conformance, data integrity, numerical bounds, p-value underflow handling,
and transparent exclusion accounting without fabricating data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# Documented positive display floor for underflowed p-values (p == 0.0)
DEFAULT_PVALUE_FLOOR = 1e-300
MAX_DISPLAY_NEGLOG10_P = 300.0


@dataclass
class GWASResultDataset:
    """Normalized, validated container for a GWAS association result set."""
    df: pd.DataFrame
    valid_df: pd.DataFrame
    excluded_df: pd.DataFrame
    model: str  # 'linear' or 'logistic'
    source_file: str
    total_variants: int
    valid_variants: int
    excluded_variants: int
    status_counts: Dict[str, int]
    zero_pvalue_count: int
    display_pvalue_floor: float
    sample_count: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def normalize_column_names(df: pd.DataFrame, model: str = "linear") -> pd.DataFrame:
    """
    Normalizes synonymous column names to the canonical approved schema.
    Canonical columns:
        variant_id, variant_index, chromosome, position, sample_count,
        effect_beta, standard_error, statistic, p_value, status
        (logistic also: odds_ratio, converged, iterations)
    """
    mapping = {
        "rsid": "variant_id",
        "snp_id": "variant_id",
        "beta": "effect_beta",
        "se": "standard_error",
        "t_stat": "statistic",
        "t_statistic": "statistic",
        "wald_z": "statistic",
        "z_stat": "statistic",
        "z_statistic": "statistic",
        "pval": "p_value",
        "pvalue": "p_value",
        "n_samples": "sample_count",
    }
    renamed = df.rename(columns=mapping)
    return renamed


def load_and_validate_results(
    csv_path: Path | str,
    model: str = "linear",
    expected_sample_count: Optional[int] = None,
    pvalue_floor: float = DEFAULT_PVALUE_FLOOR,
) -> GWASResultDataset:
    """
    Loads, normalizes, and validates a GWAS regression results CSV.

    Args:
        csv_path: Path to the association results CSV file.
        model: 'linear' or 'logistic'.
        expected_sample_count: Expected biological sample count N (optional).
        pvalue_floor: Positive floor for logarithmic display of underflowed p-values.

    Returns:
        GWASResultDataset containing validated DataFrames and accounting metrics.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If required columns are missing, data is corrupt, or indices duplicate.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"GWAS results CSV file not found: {path}")

    if path.stat().st_size == 0:
        raise ValueError(f"GWAS results CSV file is completely empty: {path}")

    # Load raw CSV
    try:
        raw_df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Failed to parse CSV file {path}: {e}")

    model_clean = model.lower()
    df = normalize_column_names(raw_df, model=model_clean)

    # 1. Required columns validation
    base_required = [
        "variant_id", "variant_index", "chromosome", "position",
        "sample_count", "effect_beta", "standard_error", "statistic",
        "p_value", "status"
    ]
    if model_clean == "logistic":
        # Logistic must contain odds_ratio
        if "odds_ratio" not in df.columns:
            raise ValueError(f"Missing required logistic column 'odds_ratio' in {path.name}")

    missing_cols = [col for col in base_required if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {path.name}: {missing_cols}")

    total_variants = len(df)
    if total_variants == 0:
        raise ValueError(f"GWAS result CSV contains 0 variant rows: {path.name}")

    # 2. Variant index uniqueness and types
    try:
        df["variant_index"] = pd.to_numeric(df["variant_index"], errors="raise").astype(np.int64)
    except Exception as e:
        raise ValueError(f"Non-integer or unparseable variant_index in {path.name}: {e}")

    if df["variant_index"].duplicated().any():
        dups = df["variant_index"][df["variant_index"].duplicated()].tolist()
        raise ValueError(f"Duplicate variant_index found in {path.name}: {dups[:5]} (total {len(dups)})")

    # 3. Numeric conversion with strict error tracking
    numeric_cols = ["effect_beta", "standard_error", "statistic", "p_value"]
    if "odds_ratio" in df.columns:
        numeric_cols.append("odds_ratio")
    if "position" in df.columns:
        numeric_cols.append("position")
    if "sample_count" in df.columns:
        numeric_cols.append("sample_count")

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 4. Chromosome handling (supports int or str, e.g. 'chr1' or '1')
    df["chromosome"] = df["chromosome"].astype(str).str.replace("^chr", "", regex=True)

    # 5. P-value bounds and underflow checking
    # Filter valid vs invalid
    # Valid row conditions:
    #   - status == 'OK'
    #   - p_value is finite and 0.0 <= p_value <= 1.0
    #   - effect_beta is finite
    #   - standard_error is finite and > 0.0
    is_ok_status = (df["status"] == "OK")
    has_finite_beta = df["effect_beta"].notna() & np.isfinite(df["effect_beta"])
    has_valid_se = df["standard_error"].notna() & np.isfinite(df["standard_error"]) & (df["standard_error"] > 0)
    has_valid_p = df["p_value"].notna() & (df["p_value"] >= 0.0) & (df["p_value"] <= 1.0) & np.isfinite(df["p_value"])

    is_valid = is_ok_status & has_finite_beta & has_valid_se & has_valid_p

    # Identify zero p-values (genuine numerical underflows from extreme t/z)
    zero_pvalues = is_valid & (df["p_value"] == 0.0)
    zero_pvalue_count = int(zero_pvalues.sum())

    # Compute display -log10(p) without mutating raw p_value
    # For p == 0.0, use the display floor (-log10(floor) capped at 300)
    display_neglog_p = pd.Series(index=df.index, dtype=np.float64)
    display_neglog_p[is_valid & ~zero_pvalues] = -np.log10(df.loc[is_valid & ~zero_pvalues, "p_value"])
    display_neglog_p[zero_pvalues] = min(-math.log10(pvalue_floor), MAX_DISPLAY_NEGLOG10_P)
    display_neglog_p[~is_valid] = np.nan
    df["display_neglog10_p"] = display_neglog_p
    df["is_underflow_zero"] = zero_pvalues

    # Check sample count consistency if requested
    detected_samples = None
    if "sample_count" in df.columns and df["sample_count"].notna().any():
        detected_samples = int(df["sample_count"].dropna().iloc[0])
        if expected_sample_count is not None and detected_samples != expected_sample_count:
            raise ValueError(f"Sample count mismatch in {path.name}: expected {expected_sample_count}, found {detected_samples}")

    # Accounting breakdown
    valid_df = df[is_valid].copy()
    excluded_df = df[~is_valid].copy()

    status_counts = df["status"].value_counts().to_dict()

    return GWASResultDataset(
        df=df,
        valid_df=valid_df,
        excluded_df=excluded_df,
        model=model_clean,
        source_file=str(path.resolve()),
        total_variants=total_variants,
        valid_variants=len(valid_df),
        excluded_variants=len(excluded_df),
        status_counts=status_counts,
        zero_pvalue_count=zero_pvalue_count,
        display_pvalue_floor=pvalue_floor,
        sample_count=detected_samples,
    )
