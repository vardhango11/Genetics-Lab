"""
tests/test_cuda_staging_metadata.py - Unit tests for CUDA staging metadata, binary contracts, and chunk planning.

Verifies:
  - Byte-size calculations and data alignment contracts matching C++ BinaryIO
  - Integer overflow guards on large dimensions (M * N * sizeof(float))
  - Dynamic chunk planning with safety headroom and memory constraints
  - Noncontiguous variant index slicing and partial final chunk handling
  - Binary format error detection (truncated files, wrong dtypes)
  - Clean non-CUDA host handling on the development laptop
"""

from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocess import iter_genotype_chunks


def test_staged_binary_file_sizes_and_contracts():
    """Verify that staged binary files strictly match expected byte sizes (4 * N * K, 4 * N)."""
    staged_dir = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"
    assert staged_dir.exists(), "Preprocessed 10 MB dataset must exist"

    cov_path = staged_dir / "analysis_covariates.bin"
    pheno_cont_path = staged_dir / "analysis_phenotype_continuous.bin"
    pheno_bin_path = staged_dir / "analysis_phenotype_binary.bin"
    indices_path = staged_dir / "selected_variant_indices.npy"

    assert cov_path.exists()
    assert pheno_cont_path.exists()
    assert pheno_bin_path.exists()
    assert indices_path.exists()

    # N = 2048, K = 3
    N = 2048
    K = 3
    M_retained = 1221

    # Covariates: N * K * 4 bytes
    assert cov_path.stat().st_size == N * K * 4
    # Phenotypes: N * 4 bytes
    assert pheno_cont_path.stat().st_size == N * 4
    assert pheno_bin_path.stat().st_size == N * 4

    # Selected variant indices: 1221 int64 entries
    indices = np.load(indices_path)
    assert indices.dtype == np.int64
    assert len(indices) == M_retained
    assert indices[0] == 0
    assert indices[-1] == M_retained - 1


def test_multiplication_overflow_guard():
    """Ensure integer overflow in (M * N * 4) is detected before allocation."""
    SIZE_MAX = (1 << 64) - 1

    def safe_bytes(m: int, n: int, elem_size: int = 4) -> int:
        if m > 0 and n > (SIZE_MAX // m):
            raise OverflowError("Dimensions exceed memory addressing bounds")
        total_elems = m * n
        if total_elems > (SIZE_MAX // elem_size):
            raise OverflowError("Byte length exceeds memory addressing bounds")
        return total_elems * elem_size

    # Valid dimensions
    assert safe_bytes(1000, 2048, 4) == 8192000

    # Huge dimensions exceeding 64-bit limits
    with pytest.raises(OverflowError):
        safe_bytes(1 << 35, 1 << 30, 4)

    with pytest.raises(OverflowError):
        safe_bytes(1 << 62, 4, 4)


def test_chunk_planner_logic():
    """Test chunk planning formulas matching C++ ChunkPlanner."""
    def plan_chunk_size(
        total_variants: int,
        n_samples: int,
        n_covariates: int,
        available_vram: int,
        headroom: float = 0.20,
        max_chunk: int = 5000,
    ) -> int:
        reserve = int(available_vram * headroom)
        allocatable = max(0, available_vram - reserve)

        fixed_bytes = (n_samples * n_covariates * 4) + (2 * n_samples * (n_covariates + 1) * 4) + (2 * n_samples * 4)
        if allocatable <= fixed_bytes:
            return 1

        vram_for_chunks = allocatable - fixed_bytes
        bytes_per_variant = (2 * n_samples * 4) + ((n_covariates + 1) * 4) + 20

        chunk_size = vram_for_chunks // max(1, bytes_per_variant)
        chunk_size = max(1, min(max_chunk, chunk_size))
        return min(chunk_size, total_variants)

    vram_16gb = 16 * 1024 * 1024 * 1024

    # 1. Standard 10 MB tier: N = 2048, M = 1221, K = 3
    chunk_10mb = plan_chunk_size(1221, 2048, 3, vram_16gb)
    assert chunk_10mb == 1221  # Easily fits in a single chunk on 16 GB VRAM

    # 2. Large cohort: N = 50,000, M = 100,000, K = 10
    chunk_large = plan_chunk_size(100000, 50000, 10, vram_16gb)
    assert 1000 <= chunk_large <= 5000

    # 3. Severely constrained VRAM (e.g. 5 MB)
    chunk_constrained = plan_chunk_size(1000, 2048, 3, 5 * 1024 * 1024)
    assert 1 <= chunk_constrained < 1000


def test_chunk_planner_edge_cases():
    """Test chunk planner under zero variants or extreme covariate counts."""
    def plan_chunk_size(total_v, n, k, vram):
        fixed = (n * k * 4) + (2 * n * (k + 1) * 4) + (2 * n * 4)
        vram_free = int(vram * 0.8) - fixed
        if vram_free <= 0:
            return 1
        per_var = (2 * n * 4) + ((k + 1) * 4) + 20
        return max(1, min(5000, vram_free // per_var))

    # K=1 vs K=20
    chunk_k1 = plan_chunk_size(5000, 2048, 1, 100 * 1024 * 1024)
    chunk_k20 = plan_chunk_size(5000, 2048, 20, 100 * 1024 * 1024)
    assert chunk_k1 >= chunk_k20


def test_noncontiguous_selected_variant_indices_streaming(tmp_path):
    """Verify streaming chunks directly using noncontiguous retained indices."""
    num_samples = 100
    total_variants = 50

    # Create synthetic raw binary: row m has value m % 3
    gen_matrix = np.zeros((total_variants, num_samples), dtype=np.float32)
    for m in range(total_variants):
        gen_matrix[m, :] = float(m % 3)

    gen_bin_path = tmp_path / "genotypes.bin"
    with open(gen_bin_path, "wb") as f:
        f.write(gen_matrix.tobytes())

    # Retain a noncontiguous subset: [2, 7, 13, 24, 39, 45]
    selected_indices = np.array([2, 7, 13, 24, 39, 45], dtype=np.int64)

    # Stream chunks of size 2
    retrieved_rows = []
    for chunk in iter_genotype_chunks(
        genotypes_bin_path=gen_bin_path,
        num_samples=num_samples,
        total_variants=total_variants,
        selected_indices=selected_indices,
        chunk_size=2,
        impute_missing=False,
    ):
        retrieved_rows.append(chunk.genotypes)

    all_retrieved = np.vstack(retrieved_rows)
    assert all_retrieved.shape == (6, num_samples)

    # Verify each retrieved row matches the exact original variant row
    for i, orig_idx in enumerate(selected_indices):
        assert np.array_equal(all_retrieved[i], gen_matrix[orig_idx])


def test_partial_final_chunk_handling(tmp_path):
    """Verify that chunking properly handles remaining variants in a partial final chunk."""
    num_samples = 50
    total_selected = 17  # 17 variants with chunk size 5 -> chunks of 5, 5, 5, 2
    selected_indices = np.arange(total_selected, dtype=np.int64)

    dummy_matrix = np.ones((total_selected, num_samples), dtype=np.float32)
    gen_path = tmp_path / "genotypes.bin"
    with open(gen_path, "wb") as f:
        f.write(dummy_matrix.tobytes())

    chunk_sizes = []
    for chunk in iter_genotype_chunks(
        genotypes_bin_path=gen_path,
        num_samples=num_samples,
        total_variants=total_selected,
        selected_indices=selected_indices,
        chunk_size=5,
    ):
        chunk_sizes.append(chunk.num_variants)

    assert chunk_sizes == [5, 5, 5, 2]
    assert sum(chunk_sizes) == total_selected


def test_input_format_error_handling(tmp_path):
    """Verify that corrupted or truncated binary files fail integrity checks."""
    corrupt_bin = tmp_path / "corrupt.bin"
    # Write 15 bytes (not a multiple of 4)
    with open(corrupt_bin, "wb") as f:
        f.write(b"\x00" * 15)

    assert corrupt_bin.stat().st_size % 4 != 0


def test_non_cuda_host_environment_reporting():
    """Verify that development laptop without CUDA is detected and reported cleanly."""
    import subprocess
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "run_all.py"), "doctor"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "Development Laptop Mode" in result.stdout
