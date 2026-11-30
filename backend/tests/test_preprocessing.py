"""
tests/test_preprocessing.py - Unit and Integration Tests for Preprocessing and GPU Staging.
Verifies dataset integrity validation, covariate rank checks, phenotype buffers,
variant index tracking, streaming chunk iterator, and preservation of raw inputs.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.gen_dataset import generate_dataset
from data.preprocess import (
    GenotypeChunk,
    iter_genotype_chunks,
    preprocess_covariates,
    preprocess_phenotypes,
    run_preprocessing_pipeline,
    validate_dataset_integrity,
)


@pytest.fixture
def small_synthetic_dataset(tmp_path):
    """Fixture generating a small valid synthetic dataset (N=40, M=30, 2 causal)."""
    dataset_dir = tmp_path / "raw_dataset"
    summary = generate_dataset(
        output_dir=dataset_dir,
        num_samples=40,
        num_variants=30,
        num_causal=2,
        seed=42,
    )
    return dataset_dir, summary


def test_validate_dataset_integrity_valid(small_synthetic_dataset):
    """Verify integrity validation passes on a well-formed synthetic dataset."""
    dataset_dir, summary = small_synthetic_dataset
    integrity = validate_dataset_integrity(dataset_dir)

    assert integrity["num_samples"] == 40
    assert integrity["num_variants"] == 30
    assert len(integrity["sample_ids"]) == 40
    assert len(integrity["variant_ids"]) == 30
    assert len(integrity["causal_variant_ids"]) == 2


def test_validate_dataset_integrity_missing_file(small_synthetic_dataset):
    """Verify integrity check fails when a mandatory dataset file is missing."""
    dataset_dir, _ = small_synthetic_dataset
    (dataset_dir / "phenotypes.csv").unlink()

    with pytest.raises(FileNotFoundError, match="Required dataset file 'phenotypes.csv' missing"):
        validate_dataset_integrity(dataset_dir)


def test_validate_dataset_integrity_corrupt_binary_size(small_synthetic_dataset):
    """Verify integrity check fails if genotypes.bin has corrupted byte size."""
    dataset_dir, _ = small_synthetic_dataset
    # Truncate genotypes.bin
    bin_path = dataset_dir / "genotypes.bin"
    with open(bin_path, "wb") as f:
        f.write(b"\x00" * 100)  # Incorrect size

    with pytest.raises(ValueError, match="Genotype binary size mismatch"):
        validate_dataset_integrity(dataset_dir)


def test_validate_dataset_integrity_duplicate_sample_ids(small_synthetic_dataset):
    """Verify integrity check catches duplicate sample IDs in samples.csv."""
    dataset_dir, _ = small_synthetic_dataset
    samples_path = dataset_dir / "samples.csv"
    with open(samples_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    # Duplicate first sample
    lines[2] = lines[1]
    with open(samples_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    with pytest.raises(ValueError, match="Duplicate sample IDs detected"):
        validate_dataset_integrity(dataset_dir)


def test_validate_dataset_integrity_sample_order_mismatch(small_synthetic_dataset):
    """Verify integrity check catches sample ID order discrepancy across files."""
    dataset_dir, _ = small_synthetic_dataset
    cov_path = dataset_dir / "covariates.csv"
    with open(cov_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    # Swap row 1 and row 2 in covariates.csv
    lines[1], lines[2] = lines[2], lines[1]
    with open(cov_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    with pytest.raises(ValueError, match="Sample ID order mismatch between 'samples.csv' and 'covariates.csv'"):
        validate_dataset_integrity(dataset_dir)


def test_validate_dataset_integrity_constant_covariate(small_synthetic_dataset):
    """Verify integrity check detects constant (zero-variance) covariate columns."""
    dataset_dir, _ = small_synthetic_dataset
    cov_path = dataset_dir / "covariates.csv"
    with open(cov_path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
    # Set first covariate column to constant 1.0
    for row in reader[1:]:
        row[1] = "1.000000"
    with open(cov_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(reader)

    with pytest.raises(ValueError, match="constant \\(zero variance\\)"):
        validate_dataset_integrity(dataset_dir)


def test_validate_dataset_integrity_rank_deficient_covariate(small_synthetic_dataset):
    """Verify integrity check catches perfectly collinear / rank deficient covariates."""
    dataset_dir, _ = small_synthetic_dataset
    cov_path = dataset_dir / "covariates.csv"
    with open(cov_path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
    # Make col 2 an exact multiple of col 1
    for row in reader[1:]:
        row[2] = f"{float(row[1]) * 2.0:.6f}"
    with open(cov_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(reader)

    with pytest.raises(ValueError, match="Covariate matrix is rank deficient"):
        validate_dataset_integrity(dataset_dir)


def test_validate_dataset_integrity_single_class_binary_phenotype(small_synthetic_dataset):
    """Verify integrity check rejects datasets where binary phenotype has only 1 class."""
    dataset_dir, _ = small_synthetic_dataset
    pheno_path = dataset_dir / "phenotypes.csv"
    with open(pheno_path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
    for row in reader[1:]:
        row[2] = "0"  # All controls
    with open(pheno_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(reader)

    with pytest.raises(ValueError, match="Binary phenotype does not contain both classes"):
        validate_dataset_integrity(dataset_dir)


def test_full_preprocessing_pipeline_execution(small_synthetic_dataset, tmp_path):
    """Verify complete end-to-end preprocessing, QC filtering, and staging output contract."""
    raw_dir, _ = small_synthetic_dataset
    preprocessed_dir = tmp_path / "preprocessed_out"

    summary = run_preprocessing_pipeline(
        input_dir=raw_dir,
        output_dir=preprocessed_dir,
        min_maf=0.01,
        min_call_rate=0.98,
        min_variance=1e-8,
        chunk_variants=10,
        impute=True,
        materialize=True,
    )

    assert summary["num_samples"] == 40
    assert summary["original_variants"] == 30
    assert summary["retained_variants"] > 0
    assert summary["causal_retained"] == 2

    # Check required output files exist
    expected_files = [
        "variant_qc.csv",
        "sample_qc.csv",
        "selected_variant_indices.npy",
        "analysis_covariates.bin",
        "analysis_phenotype_continuous.bin",
        "analysis_phenotype_binary.bin",
        "analysis_genotypes.bin",
        "preprocessing_manifest.json",
    ]
    for fn in expected_files:
        assert (preprocessed_dir / fn).is_file(), f"Output file missing: {fn}"

    # Verify selected_variant_indices.npy
    indices = np.load(preprocessed_dir / "selected_variant_indices.npy")
    assert len(indices) == summary["retained_variants"]
    assert np.all(indices >= 0) and np.all(indices < 30)

    # Verify staged binary sizes
    cov_bytes = (preprocessed_dir / "analysis_covariates.bin").stat().st_size
    assert cov_bytes == 40 * 3 * 4  # N=40, K=3 float32

    pheno_cont_bytes = (preprocessed_dir / "analysis_phenotype_continuous.bin").stat().st_size
    assert pheno_cont_bytes == 40 * 4

    pheno_bin_bytes = (preprocessed_dir / "analysis_phenotype_binary.bin").stat().st_size
    assert pheno_bin_bytes == 40 * 4

    # Verify materialized genotypes binary size
    mat_bytes = (preprocessed_dir / "analysis_genotypes.bin").stat().st_size
    assert mat_bytes == summary["retained_variants"] * 40 * 4

    # Verify original raw dataset was not modified
    assert (raw_dir / "genotypes.bin").stat().st_size == 30 * 40 * 4


def test_streaming_chunk_iterator(small_synthetic_dataset):
    """Verify iter_genotype_chunks correctly yields contiguous blocks and preserves indices."""
    raw_dir, _ = small_synthetic_dataset
    genotypes_path = raw_dir / "genotypes.bin"

    # Select arbitrary subset of variants: [2, 5, 10, 15, 20]
    selected_indices = np.array([2, 5, 10, 15, 20], dtype=np.int64)
    chunk_size = 2  # Uneven chunking: chunks of 2, 2, 1

    chunks = list(iter_genotype_chunks(
        genotypes_bin_path=genotypes_path,
        num_samples=40,
        total_variants=30,
        selected_indices=selected_indices,
        chunk_size=chunk_size,
    ))

    assert len(chunks) == 3
    assert chunks[0].num_variants == 2
    assert chunks[1].num_variants == 2
    assert chunks[2].num_variants == 1

    assert np.array_equal(chunks[0].variant_indices, [2, 5])
    assert np.array_equal(chunks[1].variant_indices, [10, 15])
    assert np.array_equal(chunks[2].variant_indices, [20])

    # Check contiguous array shape
    assert chunks[0].genotypes.shape == (2, 40)
    assert chunks[0].genotypes.dtype == np.float32

    # Verify loaded values match raw memory map
    raw_mmap = np.memmap(genotypes_path, dtype=np.float32, mode="r", shape=(30, 40))
    assert np.array_equal(chunks[0].genotypes[0], raw_mmap[2])
    assert np.array_equal(chunks[0].genotypes[1], raw_mmap[5])


def test_reproducible_preprocessing(small_synthetic_dataset, tmp_path):
    """Verify preprocessing executed twice produces bitwise identical artifacts."""
    raw_dir, _ = small_synthetic_dataset
    out1 = tmp_path / "prep_1"
    out2 = tmp_path / "prep_2"

    run_preprocessing_pipeline(input_dir=raw_dir, output_dir=out1, chunk_variants=15)
    run_preprocessing_pipeline(input_dir=raw_dir, output_dir=out2, chunk_variants=15)

    assert (out1 / "selected_variant_indices.npy").read_bytes() == (out2 / "selected_variant_indices.npy").read_bytes()
    assert (out1 / "analysis_covariates.bin").read_bytes() == (out2 / "analysis_covariates.bin").read_bytes()
    assert (out1 / "analysis_phenotype_continuous.bin").read_bytes() == (out2 / "analysis_phenotype_continuous.bin").read_bytes()
    assert (out1 / "analysis_phenotype_binary.bin").read_bytes() == (out2 / "analysis_phenotype_binary.bin").read_bytes()


def test_compatibility_with_baseline_10mb_dataset(tmp_path):
    """Verify preprocessing on the actual generated 10 MB dataset in datasets/synthetic_10mb."""
    baseline_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb"
    if not baseline_dir.is_dir():
        pytest.skip("datasets/synthetic_10mb not found on disk.")

    out_dir = tmp_path / "preprocessed_10mb"
    summary = run_preprocessing_pipeline(
        input_dir=baseline_dir,
        output_dir=out_dir,
        min_maf=0.01,
        min_call_rate=0.98,
        min_variance=1e-8,
        chunk_variants=500,
        impute=True,
        materialize=False,
    )

    assert summary["num_samples"] == 2048
    assert summary["original_variants"] == 1221
    assert summary["retained_variants"] > 0
    # All 5 causal SNPs must be retained
    assert summary["causal_retained"] == 5

    # Check manifest
    with open(out_dir / "preprocessing_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["input_dataset_reference"]["original_variant_count"] == 1221
    assert manifest["staged_analysis_buffers"]["covariates_shape"] == [2048, 3]


def test_analysis_covariates_unstandardized_contract(small_synthetic_dataset, tmp_path):
    """
    Regression test for Stage 05 data contract:
    - analysis_covariates.bin has shape (N, K) with NO intercept column.
    - Values are raw unstandardized float32 entries matching covariates.csv bit-for-bit.
    - Intercept is constructed on GPU in linear and logistic GWAS solvers.
    """
    raw_dir, _ = small_synthetic_dataset
    out_dir = tmp_path / "preprocessed_contract"
    run_preprocessing_pipeline(
        input_dir=raw_dir,
        output_dir=out_dir,
        impute=True,
    )

    cov_bin_path = out_dir / "analysis_covariates.bin"
    assert cov_bin_path.is_file()

    # Read covariates.csv
    with open(raw_dir / "covariates.csv", "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        cov_names = reader[0][1:]
        K = len(cov_names)
        raw_rows = [[float(v) for v in row[1:]] for row in reader[1:]]
        N = len(raw_rows)

    expected_cov = np.array(raw_rows, dtype=np.float32)

    # Read analysis_covariates.bin
    actual_bytes = cov_bin_path.stat().st_size
    assert actual_bytes == N * K * 4, f"Expected {N*K*4} bytes, got {actual_bytes}"
    actual_cov = np.fromfile(cov_bin_path, dtype=np.float32).reshape((N, K))

    # 1. Exact match with unstandardized covariates.csv
    np.testing.assert_array_equal(actual_cov, expected_cov)

    # 2. Verify NO intercept column exists in analysis_covariates.bin
    for col_idx in range(K):
        assert not np.allclose(actual_cov[:, col_idx], 1.0), f"Column {col_idx} appears to be an intercept column"

