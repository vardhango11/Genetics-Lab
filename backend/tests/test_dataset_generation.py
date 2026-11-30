"""
tests/test_dataset_generation.py - Unit and Integration Tests for Synthetic Genomic Dataset Generator.
Verifies raw float32 variant-major storage, reproducibility, metadata alignment, causal variants,
and error handling without large memory allocation.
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

from data.gen_dataset import (
    calculate_variant_count,
    generate_dataset,
    sigmoid,
)


def test_calculate_variant_count():
    """Verify calculation of M variants from target MB and sample count N."""
    # 10 MB with 2048 samples: 10,000,000 / (2048 * 4) = 1220.703 -> 1221 variants
    num_v, target_b, actual_b, diff = calculate_variant_count(10.0, 2048)
    assert num_v == 1221
    assert target_b == 10_000_000
    assert actual_b == 1221 * 2048 * 4
    assert actual_b == 10_002_432
    assert diff == 2432

    # Custom size
    num_v_c, target_b_c, actual_b_c, diff_c = calculate_variant_count(1.0, 100)
    assert num_v_c == round(1_000_000 / (100 * 4))  # 2500
    assert actual_b_c == 2500 * 400


def test_sigmoid_numerical_stability():
    """Verify sigmoid handles extreme values without NaN or overflow."""
    extreme_vals = np.array([-1000.0, -30.0, 0.0, 30.0, 1000.0])
    res = sigmoid(extreme_vals)
    assert np.all(np.isfinite(res))
    assert res[0] >= 0.0
    assert res[2] == 0.5
    assert res[4] <= 1.0


def test_matrix_shape_and_binary_size(tmp_path):
    """Verify generated binary file matches exact shape (M, N) and byte size 4 * M * N."""
    num_samples = 64
    num_variants = 30
    out_dir = tmp_path / "test_shape"

    summary = generate_dataset(
        output_dir=out_dir,
        num_samples=num_samples,
        num_variants=num_variants,
        seed=101,
        num_causal=2,
    )

    bin_path = out_dir / "genotypes.bin"
    assert bin_path.is_file()

    expected_bytes = num_variants * num_samples * 4
    assert bin_path.stat().st_size == expected_bytes
    assert summary["genotype_bytes"] == expected_bytes

    # Load with memory mapping
    mmap_data = np.memmap(bin_path, dtype=np.float32, mode="r", shape=(num_variants, num_samples))
    assert mmap_data.shape == (num_variants, num_samples)


def test_genotype_values_and_allele_frequencies(tmp_path):
    """Verify genotypes are strictly in {0.0, 1.0, 2.0} and match target MAF distributions."""
    num_samples = 400
    num_variants = 25
    out_dir = tmp_path / "test_values"

    generate_dataset(
        output_dir=out_dir,
        num_samples=num_samples,
        num_variants=num_variants,
        min_maf=0.10,
        max_maf=0.45,
        seed=202,
    )

    bin_path = out_dir / "genotypes.bin"
    data = np.memmap(bin_path, dtype=np.float32, mode="r", shape=(num_variants, num_samples))

    # All values must be valid allele dosages
    unique_vals = np.unique(data)
    for v in unique_vals:
        assert v in [0.0, 1.0, 2.0], f"Invalid genotype dosage encountered: {v}"

    # Observed minor allele frequencies
    obs_maf = np.mean(data, axis=1) / 2.0
    assert np.all(obs_maf > 0.05), "Observed MAF too low"
    assert np.all(obs_maf < 0.55), "Observed MAF too high"


def test_reproducibility_same_seed(tmp_path):
    """Verify same seed and parameters produce 100% bitwise identical files."""
    dir1 = tmp_path / "seed_a"
    dir2 = tmp_path / "seed_b"

    generate_dataset(output_dir=dir1, num_samples=50, num_variants=20, seed=42)
    generate_dataset(output_dir=dir2, num_samples=50, num_variants=20, seed=42)

    # Compare genotypes.bin byte-for-byte
    bytes1 = (dir1 / "genotypes.bin").read_bytes()
    bytes2 = (dir2 / "genotypes.bin").read_bytes()
    assert bytes1 == bytes2, "Genotype binaries differ despite identical seed"

    # Compare phenotypes.csv
    pheno1 = (dir1 / "phenotypes.csv").read_text(encoding="utf-8")
    pheno2 = (dir2 / "phenotypes.csv").read_text(encoding="utf-8")
    assert pheno1 == pheno2, "Phenotypes differ despite identical seed"

    # Compare covariates.csv
    cov1 = (dir1 / "covariates.csv").read_text(encoding="utf-8")
    cov2 = (dir2 / "covariates.csv").read_text(encoding="utf-8")
    assert cov1 == cov2, "Covariates differ despite identical seed"


def test_different_seeds_produce_different_data(tmp_path):
    """Verify different seeds produce distinct datasets."""
    dir1 = tmp_path / "seed_1"
    dir2 = tmp_path / "seed_2"

    generate_dataset(output_dir=dir1, num_samples=50, num_variants=20, seed=111)
    generate_dataset(output_dir=dir2, num_samples=50, num_variants=20, seed=222)

    bytes1 = (dir1 / "genotypes.bin").read_bytes()
    bytes2 = (dir2 / "genotypes.bin").read_bytes()
    assert bytes1 != bytes2, "Genotypes should differ for different random seeds"


def test_phenotype_and_covariate_lengths_and_finite(tmp_path):
    """Verify sample counts, finite values, and CSV formatting."""
    num_samples = 80
    num_variants = 15
    out_dir = tmp_path / "test_pheno_cov"

    generate_dataset(
        output_dir=out_dir,
        num_samples=num_samples,
        num_variants=num_variants,
        seed=303,
    )

    # Verify covariates.csv
    with open(out_dir / "covariates.csv", "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        assert reader[0] == ["sample_id", "cov_continuous_1", "cov_continuous_2", "cov_binary_1"]
        assert len(reader) == num_samples + 1
        for row in reader[1:]:
            c1, c2, b1 = float(row[1]), float(row[2]), int(row[3])
            assert np.isfinite(c1) and np.isfinite(c2)
            assert b1 in (0, 1)

    # Verify phenotypes.csv
    with open(out_dir / "phenotypes.csv", "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        assert reader[0] == ["sample_id", "phenotype_continuous", "phenotype_binary"]
        assert len(reader) == num_samples + 1
        for row in reader[1:]:
            y_cont, y_bin = float(row[1]), int(row[2])
            assert np.isfinite(y_cont)
            assert y_bin in (0, 1)


def test_binary_phenotype_both_classes(tmp_path):
    """Verify binary phenotype contains both case (1) and control (0) samples."""
    out_dir = tmp_path / "test_classes"
    summary = generate_dataset(
        output_dir=out_dir,
        num_samples=200,
        num_variants=20,
        seed=404,
    )

    assert summary["cases"] > 0
    assert summary["controls"] > 0
    assert summary["cases"] + summary["controls"] == 200

    # Read CSV directly
    with open(out_dir / "phenotypes.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        classes = {int(r["phenotype_binary"]) for r in reader}
    assert classes == {0, 1}


def test_causal_variants_integrity(tmp_path):
    """Verify causal variant indices and IDs correctly align with variants catalog."""
    num_variants = 50
    num_causal = 4
    out_dir = tmp_path / "test_causal"

    generate_dataset(
        output_dir=out_dir,
        num_samples=40,
        num_variants=num_variants,
        num_causal=num_causal,
        seed=505,
    )

    # Read all variants
    with open(out_dir / "variants.csv", "r", encoding="utf-8") as f:
        variants = list(csv.DictReader(f))
    assert len(variants) == num_variants

    # Read causal variants
    with open(out_dir / "causal_variants.csv", "r", encoding="utf-8") as f:
        causals = list(csv.DictReader(f))
    assert len(causals) == num_causal

    for c in causals:
        v_idx = int(c["variant_index"])
        v_id = c["variant_id"]
        assert 0 <= v_idx < num_variants
        # Verify zero-based index mapping matches variants.csv exactly
        assert variants[v_idx]["variant_id"] == v_id
        assert np.isfinite(float(c["continuous_effect"]))
        assert np.isfinite(float(c["binary_effect"]))


def test_id_alignment_across_files(tmp_path):
    """Verify that sample IDs align identically across samples, covariates, and phenotypes."""
    out_dir = tmp_path / "test_align"
    num_samples = 35
    generate_dataset(output_dir=out_dir, num_samples=num_samples, num_variants=10, seed=606)

    with open(out_dir / "samples.csv", "r", encoding="utf-8") as f:
        sample_ids_1 = [r["sample_id"] for r in csv.DictReader(f)]

    with open(out_dir / "covariates.csv", "r", encoding="utf-8") as f:
        sample_ids_2 = [r["sample_id"] for r in csv.DictReader(f)]

    with open(out_dir / "phenotypes.csv", "r", encoding="utf-8") as f:
        sample_ids_3 = [r["sample_id"] for r in csv.DictReader(f)]

    assert sample_ids_1 == sample_ids_2 == sample_ids_3
    assert len(sample_ids_1) == num_samples


def test_invalid_configuration_handling(tmp_path):
    """Verify generator cleanly raises exceptions on invalid inputs."""
    out_dir = tmp_path / "test_err"

    # Too few samples
    with pytest.raises(ValueError, match="num_samples must be >= 10"):
        generate_dataset(output_dir=out_dir, num_samples=5, num_variants=10)

    # Zero variants
    with pytest.raises(ValueError, match="num_variants must be >= 1"):
        generate_dataset(output_dir=out_dir, num_samples=50, num_variants=0)

    # Invalid MAF
    with pytest.raises(ValueError, match="Invalid MAF range"):
        generate_dataset(output_dir=out_dir, num_samples=50, num_variants=10, min_maf=0.6, max_maf=0.7)

    # More causal than total variants
    with pytest.raises(ValueError, match="num_causal must be in range"):
        generate_dataset(output_dir=out_dir, num_samples=50, num_variants=5, num_causal=10)


def test_overwrite_protection(tmp_path):
    """Verify generator protects against unintended directory overwriting."""
    out_dir = tmp_path / "test_overwrite"
    generate_dataset(output_dir=out_dir, num_samples=30, num_variants=10, seed=707)

    # Attempt to write again without overwrite flag
    with pytest.raises(FileExistsError, match="already exists and contains files"):
        generate_dataset(output_dir=out_dir, num_samples=30, num_variants=10, seed=707, overwrite=False)

    # Writing with overwrite=True succeeds
    summary = generate_dataset(output_dir=out_dir, num_samples=30, num_variants=10, seed=707, overwrite=True)
    assert summary["num_variants"] == 10


def test_memmap_read_and_offset_formula(tmp_path):
    """Verify byte offset formula: byte_offset = 4 * (m * N + n)."""
    out_dir = tmp_path / "test_offset"
    M, N = 15, 20
    generate_dataset(output_dir=out_dir, num_samples=N, num_variants=M, seed=808)

    bin_path = out_dir / "genotypes.bin"
    mmap_data = np.memmap(bin_path, dtype=np.float32, mode="r", shape=(M, N))

    with open(bin_path, "rb") as f:
        for m in [0, 5, M - 1]:
            for n in [0, 7, N - 1]:
                expected_offset = 4 * (m * N + n)
                f.seek(expected_offset)
                raw_bytes = f.read(4)
                val_from_file = np.frombuffer(raw_bytes, dtype=np.float32)[0]
                val_from_mmap = mmap_data[m, n]
                assert val_from_file == val_from_mmap


def test_chunking_invariance(tmp_path):
    """Verify that varying the chunk size produces bitwise identical genotype binaries."""
    dir_chunk5 = tmp_path / "chunk5"
    dir_chunk20 = tmp_path / "chunk20"

    generate_dataset(
        output_dir=dir_chunk5,
        num_samples=40,
        num_variants=25,
        seed=909,
        chunk_variants=5,
    )
    generate_dataset(
        output_dir=dir_chunk20,
        num_samples=40,
        num_variants=25,
        seed=909,
        chunk_variants=20,
    )

    bytes_chunk5 = (dir_chunk5 / "genotypes.bin").read_bytes()
    bytes_chunk20 = (dir_chunk20 / "genotypes.bin").read_bytes()
    assert bytes_chunk5 == bytes_chunk20, "Chunk size must not alter deterministic genotype generation"


def test_configurable_covariates(tmp_path):
    """Verify support for configurable continuous and binary covariate counts, including zero."""
    # Test zero covariates
    dir_zero = tmp_path / "zero_cov"
    generate_dataset(
        output_dir=dir_zero,
        num_samples=30,
        num_variants=10,
        num_continuous_covariates=0,
        num_binary_covariates=0,
        seed=12,
    )
    with open(dir_zero / "covariates.csv", "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        assert reader[0] == ["sample_id"]
        assert len(reader) == 31

    # Test multiple covariates (3 continuous, 2 binary)
    dir_multi = tmp_path / "multi_cov"
    generate_dataset(
        output_dir=dir_multi,
        num_samples=30,
        num_variants=10,
        num_continuous_covariates=3,
        num_binary_covariates=2,
        seed=12,
    )
    with open(dir_multi / "covariates.csv", "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        assert reader[0] == [
            "sample_id",
            "cov_continuous_1",
            "cov_continuous_2",
            "cov_continuous_3",
            "cov_binary_1",
            "cov_binary_2",
        ]
        assert len(reader) == 31

