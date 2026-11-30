"""
tests/test_quality_control.py - Unit tests for genomic quality control algorithms and imputation.
Verifies MAF, MAC, call rate, variance, monomorphic/low-MAF rejection, NaN handling, and mean imputation.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.quality_control import (
    QCRejectionReason,
    VariantQCConfig,
    VariantQCMetrics,
    compute_sample_qc_summary,
    compute_variant_qc_metrics,
    impute_missing_dosages,
)


def test_call_rate_and_missingness_calculation():
    """Verify call rate correctly reflects non-missing observations."""
    config = VariantQCConfig(min_call_rate=0.90)
    # 8 valid calls, 2 NaNs -> 80% call rate
    dosages = np.array([0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, np.nan, np.nan], dtype=np.float32)
    metrics = compute_variant_qc_metrics(dosages, config)

    assert metrics.call_rate == 0.8
    assert metrics.missing_count == 2
    assert metrics.passed_qc is False
    assert QCRejectionReason.LOW_CALL_RATE.value in metrics.rejection_reasons


def test_maf_and_mac_calculation():
    """Verify ALT_AF, MAF, and MAC calculations for additive dosages."""
    config = VariantQCConfig(min_maf=0.01)

    # 10 samples: dosages [0, 0, 0, 0, 1, 1, 1, 2, 2, 2] -> sum = 9, 2*N = 20
    # ALT_AF = 9 / 20 = 0.45. MAF = 0.45, MAC = 9.0
    dosages_a = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.float32)
    metrics_a = compute_variant_qc_metrics(dosages_a, config)
    assert np.isclose(metrics_a.alt_allele_frequency, 0.45)
    assert np.isclose(metrics_a.maf, 0.45)
    assert np.isclose(metrics_a.mac, 9.0)

    # High ALT_AF: sum = 18 / 20 = 0.90 -> MAF = min(0.9, 0.1) = 0.10, MAC = 20 * 0.10 = 2.0
    dosages_b = np.array([2, 2, 2, 2, 2, 2, 2, 2, 1, 1], dtype=np.float32)
    metrics_b = compute_variant_qc_metrics(dosages_b, config)
    assert np.isclose(metrics_b.alt_allele_frequency, 0.90)
    assert np.isclose(metrics_b.maf, 0.10)
    assert np.isclose(metrics_b.mac, 2.0)


def test_monomorphic_snp_rejection():
    """Verify monomorphic variants (all 0s or all 2s) are explicitly rejected."""
    config = VariantQCConfig(min_maf=0.01)

    # All ref (0)
    dosages_zeros = np.zeros(100, dtype=np.float32)
    metrics_zeros = compute_variant_qc_metrics(dosages_zeros, config)
    assert metrics_zeros.passed_qc is False
    assert QCRejectionReason.MONOMORPHIC.value in metrics_zeros.rejection_reasons
    assert metrics_zeros.maf == 0.0
    assert metrics_zeros.mac == 0.0

    # All alt (2)
    dosages_twos = np.full(100, 2.0, dtype=np.float32)
    metrics_twos = compute_variant_qc_metrics(dosages_twos, config)
    assert metrics_twos.passed_qc is False
    assert QCRejectionReason.MONOMORPHIC.value in metrics_twos.rejection_reasons
    assert metrics_twos.maf == 0.0


def test_low_maf_rejection():
    """Verify variant with MAF below configured threshold is rejected."""
    config = VariantQCConfig(min_maf=0.05)  # 5% threshold

    # 100 samples (200 alleles), 2 heterozygotes -> ALT_AF = 2 / 200 = 0.01 (1%)
    dosages = np.zeros(100, dtype=np.float32)
    dosages[0] = 1.0
    dosages[1] = 1.0
    metrics = compute_variant_qc_metrics(dosages, config)

    assert metrics.passed_qc is False
    assert QCRejectionReason.LOW_MAF.value in metrics.rejection_reasons
    assert QCRejectionReason.MONOMORPHIC.value not in metrics.rejection_reasons


def test_low_variance_rejection():
    """Verify variant with variance below threshold is rejected."""
    config = VariantQCConfig(min_variance=0.01)

    # 1000 samples, 1 heterozygote -> variance ~ 1/1000 = 0.001 < 0.01
    dosages = np.zeros(1000, dtype=np.float32)
    dosages[0] = 1.0
    metrics = compute_variant_qc_metrics(dosages, config)

    assert metrics.passed_qc is False
    assert QCRejectionReason.LOW_VARIANCE.value in metrics.rejection_reasons


def test_invalid_dosage_rejection():
    """Verify variants with out-of-range or malformed dosages are rejected."""
    config = VariantQCConfig()

    # Negative dosage
    dosages_neg = np.array([0.0, 1.0, -0.5, 2.0, 1.0], dtype=np.float32)
    metrics_neg = compute_variant_qc_metrics(dosages_neg, config)
    assert metrics_neg.passed_qc is False
    assert QCRejectionReason.INVALID_DOSAGE.value in metrics_neg.rejection_reasons

    # Dosage > 2.0
    dosages_over = np.array([0.0, 1.0, 2.5, 2.0, 1.0], dtype=np.float32)
    metrics_over = compute_variant_qc_metrics(dosages_over, config)
    assert metrics_over.passed_qc is False
    assert QCRejectionReason.INVALID_DOSAGE.value in metrics_over.rejection_reasons


def test_no_valid_calls_rejection():
    """Verify all-NaN variant is handled cleanly without division by zero."""
    config = VariantQCConfig()
    dosages = np.full(50, np.nan, dtype=np.float32)
    metrics = compute_variant_qc_metrics(dosages, config)

    assert metrics.passed_qc is False
    assert metrics.call_rate == 0.0
    assert metrics.missing_count == 50
    assert QCRejectionReason.NO_VALID_CALLS.value in metrics.rejection_reasons


def test_multiple_failure_categories_canonical_order():
    """Verify variants failing multiple checks record all reasons in canonical order."""
    # Variant with: low call rate (<0.98), and monomorphic (all remaining calls are 0)
    config = VariantQCConfig(min_call_rate=0.98, min_maf=0.01)
    dosages = np.zeros(100, dtype=np.float32)
    dosages[:10] = np.nan  # 90% call rate

    metrics = compute_variant_qc_metrics(dosages, config)
    assert metrics.passed_qc is False
    assert QCRejectionReason.LOW_CALL_RATE.value in metrics.rejection_reasons
    assert QCRejectionReason.MONOMORPHIC.value in metrics.rejection_reasons
    # Verify order
    assert metrics.rejection_reasons == [
        QCRejectionReason.LOW_CALL_RATE.value,
        QCRejectionReason.MONOMORPHIC.value,
    ]


def test_missing_genotype_imputation_correctness():
    """Verify mean-dosage imputation replaces NaNs with the exact mean of observed calls."""
    # Observed: [0.0, 1.0, 2.0, 1.0] -> mean = 1.0
    dosages = np.array([0.0, 1.0, np.nan, 2.0, 1.0, np.nan], dtype=np.float32)
    imputed, count = impute_missing_dosages(dosages)

    assert count == 2
    assert not np.isnan(imputed).any()
    assert imputed[2] == 1.0
    assert imputed[5] == 1.0
    # Original non-missing dosages remain unmodified
    assert np.array_equal(imputed[[0, 1, 3, 4]], [0.0, 1.0, 2.0, 1.0])


def test_sample_qc_summary_metrics():
    """Verify sample QC profiling flags high missingness and non-finite phenotypes."""
    sample_ids = ["s1", "s2", "s3"]
    # s1: 0 missing, valid phenos
    # s2: 10 missing (high missingness)
    # s3: non-finite phenotype
    sample_missing = np.array([0, 10, 0], dtype=np.int64)
    total_variants = 50
    pheno_cont = np.array([1.5, 0.8, np.nan], dtype=np.float32)
    pheno_bin = np.array([1, 0, 1], dtype=np.float32)
    covariates = np.ones((3, 2), dtype=np.float32)

    records = compute_sample_qc_summary(
        sample_ids=sample_ids,
        sample_missing_counts=sample_missing,
        total_variants=total_variants,
        pheno_cont=pheno_cont,
        pheno_bin=pheno_bin,
        covariates=covariates,
        max_missing_rate=0.05,  # 5% max missingness
    )

    assert len(records) == 3
    assert records[0]["passed_qc"] is True
    assert records[1]["passed_qc"] is False  # 10/50 = 20% > 5%
    assert records[2]["passed_qc"] is False  # NaN continuous phenotype
