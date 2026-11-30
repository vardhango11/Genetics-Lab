"""
data/quality_control.py - Variant-Level and Sample-Level Genomic Quality Control.

Implements rigorous quality control metrics for synthetic and biobank-scale GWAS:
  - Variant-level call rate, allele frequencies, MAF, MAC, and dosage variance
  - Categorization of QC rejections (LOW_MAF, LOW_CALL_RATE, MONOMORPHIC, LOW_VARIANCE, etc.)
  - Mean-dosage imputation for missing genotypes in retained variants
  - Sample-level missingness and phenotype/covariate completeness validation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class QCRejectionReason(str, Enum):
    """Canonical categories for variant QC failure."""
    NO_VALID_CALLS = "NO_VALID_CALLS"
    INVALID_DOSAGE = "INVALID_DOSAGE"
    LOW_CALL_RATE = "LOW_CALL_RATE"
    MONOMORPHIC = "MONOMORPHIC"
    LOW_MAF = "LOW_MAF"
    LOW_VARIANCE = "LOW_VARIANCE"


# Canonical priority order for evaluating QC failure reasons
CANONICAL_QC_CHECK_ORDER = [
    QCRejectionReason.NO_VALID_CALLS,
    QCRejectionReason.INVALID_DOSAGE,
    QCRejectionReason.LOW_CALL_RATE,
    QCRejectionReason.MONOMORPHIC,
    QCRejectionReason.LOW_MAF,
    QCRejectionReason.LOW_VARIANCE,
]


@dataclass
class VariantQCConfig:
    """Threshold configuration for variant-level quality control."""
    min_maf: float = 0.01
    min_call_rate: float = 0.98
    min_variance: float = 1e-8

    def validate(self) -> None:
        if not (0.0 <= self.min_maf <= 0.5):
            raise ValueError(f"min_maf must be in [0.0, 0.5], got {self.min_maf}")
        if not (0.0 <= self.min_call_rate <= 1.0):
            raise ValueError(f"min_call_rate must be in [0.0, 1.0], got {self.min_call_rate}")
        if self.min_variance < 0.0:
            raise ValueError(f"min_variance must be >= 0.0, got {self.min_variance}")


@dataclass
class VariantQCMetrics:
    """Calculated QC metrics and evaluation status for a single variant."""
    call_rate: float
    alt_allele_frequency: float
    maf: float
    mac: float
    genotype_variance: float
    missing_count: int
    imputed_count: int
    passed_qc: bool
    rejection_reasons: List[str] = field(default_factory=list)

    @property
    def rejection_reasons_str(self) -> str:
        """Semicolon-separated string of rejection reasons in canonical order."""
        return ";".join(self.rejection_reasons)


def compute_variant_qc_metrics(
    dosages: np.ndarray,
    config: VariantQCConfig,
) -> VariantQCMetrics:
    """
    Computes quality control metrics for a single variant dosage vector.

    Args:
        dosages: 1D float32 array of sample genotype dosages (length N).
        config: Thresholds for filtering.

    Returns:
        VariantQCMetrics containing all statistical values and pass/fail status.
    """
    num_samples = len(dosages)
    if num_samples == 0:
        return VariantQCMetrics(
            call_rate=0.0,
            alt_allele_frequency=0.0,
            maf=0.0,
            mac=0.0,
            genotype_variance=0.0,
            missing_count=0,
            imputed_count=0,
            passed_qc=False,
            rejection_reasons=[QCRejectionReason.NO_VALID_CALLS.value],
        )

    is_missing = np.isnan(dosages)
    missing_count = int(np.sum(is_missing))
    called_count = num_samples - missing_count
    call_rate = float(called_count / num_samples)

    rejection_reasons: List[str] = []

    # Check 1: No valid calls
    if called_count == 0:
        rejection_reasons.append(QCRejectionReason.NO_VALID_CALLS.value)
        return VariantQCMetrics(
            call_rate=0.0,
            alt_allele_frequency=0.0,
            maf=0.0,
            mac=0.0,
            genotype_variance=0.0,
            missing_count=missing_count,
            imputed_count=0,
            passed_qc=False,
            rejection_reasons=rejection_reasons,
        )

    valid_dosages = dosages[~is_missing]

    # Check 2: Invalid dosage values (must be in [0, 2] within numerical tolerance)
    has_invalid_dosage = bool(
        np.any(valid_dosages < -1e-4) or np.any(valid_dosages > 2.0 + 1e-4) or not np.all(np.isfinite(valid_dosages))
    )
    if has_invalid_dosage:
        rejection_reasons.append(QCRejectionReason.INVALID_DOSAGE.value)

    # Check 3: Call rate threshold
    if call_rate < config.min_call_rate:
        rejection_reasons.append(QCRejectionReason.LOW_CALL_RATE.value)

    # Frequency and variance statistics
    dosage_sum = float(np.sum(valid_dosages))
    alt_af = float(dosage_sum / (2.0 * called_count))
    # Clamp alt_af to [0, 1] for safety against slight float imprecision
    alt_af = max(0.0, min(1.0, alt_af))
    maf = min(alt_af, 1.0 - alt_af)
    mac = float(2.0 * called_count * maf)
    variance = float(np.var(valid_dosages))

    # Check 4: Monomorphic (no variation in minor allele)
    if maf <= 0.0 or mac <= 0.0 or np.isclose(alt_af, 0.0) or np.isclose(alt_af, 1.0):
        rejection_reasons.append(QCRejectionReason.MONOMORPHIC.value)

    # Check 5: Low MAF
    if maf < config.min_maf and QCRejectionReason.MONOMORPHIC.value not in rejection_reasons:
        rejection_reasons.append(QCRejectionReason.LOW_MAF.value)

    # Check 6: Low genotype variance
    if variance < config.min_variance and QCRejectionReason.MONOMORPHIC.value not in rejection_reasons:
        rejection_reasons.append(QCRejectionReason.LOW_VARIANCE.value)

    passed_qc = (len(rejection_reasons) == 0)

    return VariantQCMetrics(
        call_rate=call_rate,
        alt_allele_frequency=alt_af,
        maf=maf,
        mac=mac,
        genotype_variance=variance,
        missing_count=missing_count,
        imputed_count=0,
        passed_qc=passed_qc,
        rejection_reasons=rejection_reasons,
    )


def impute_missing_dosages(dosages: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Mean-imputes missing (NaN) genotype entries using the mean of observed calls for that SNP.
    Operates without using phenotype information and preserves original dosage scale.

    Args:
        dosages: 1D float32 array of genotypes with potential NaN entries.

    Returns:
        Tuple of (imputed_dosages, count_of_imputed_entries).
    """
    is_missing = np.isnan(dosages)
    missing_count = int(np.sum(is_missing))

    if missing_count == 0:
        return dosages.copy(), 0

    valid_mask = ~is_missing
    if not np.any(valid_mask):
        raise ValueError("Cannot impute SNP with zero valid genotype calls.")

    mean_dosage = float(np.mean(dosages[valid_mask]))
    imputed = dosages.copy()
    imputed[is_missing] = mean_dosage

    return imputed.astype(np.float32), missing_count


def compute_sample_qc_summary(
    sample_ids: List[str],
    sample_missing_counts: np.ndarray,
    total_variants: int,
    pheno_cont: np.ndarray,
    pheno_bin: np.ndarray,
    covariates: np.ndarray,
    max_missing_rate: float = 0.05,
) -> List[Dict[str, Any]]:
    """
    Computes sample-level QC metrics across all biological individuals.

    Args:
        sample_ids: List of sample IDs.
        sample_missing_counts: Array of missing genotype counts per sample (length N).
        total_variants: Total number of evaluated variants (M).
        pheno_cont: 1D array of continuous phenotype values (length N).
        pheno_bin: 1D array of binary phenotype values (length N).
        covariates: 2D array of covariates (shape N, K).
        max_missing_rate: Maximum permissible sample missingness rate.

    Returns:
        List of dictionaries containing per-sample QC status.
    """
    num_samples = len(sample_ids)
    sample_records = []

    for i in range(num_samples):
        miss_count = int(sample_missing_counts[i])
        miss_rate = float(miss_count / total_variants) if total_variants > 0 else 0.0
        cont_valid = bool(np.isfinite(pheno_cont[i]))
        bin_valid = bool(pheno_bin[i] in (0, 1, 0.0, 1.0) and np.isfinite(pheno_bin[i]))
        cov_valid = bool(np.all(np.isfinite(covariates[i])))
        passed = (miss_rate <= max_missing_rate) and cont_valid and bin_valid and cov_valid

        sample_records.append({
            "sample_id": sample_ids[i],
            "genotype_missing_count": miss_count,
            "genotype_missing_rate": miss_rate,
            "phenotype_continuous_valid": cont_valid,
            "phenotype_binary_valid": bin_valid,
            "covariates_valid": cov_valid,
            "passed_qc": passed,
        })

    return sample_records
