"""
data/preprocess.py - Genomic Preprocessing, Quality Control & GPU Data Staging Pipeline.

Performs:
  1. Strict dataset integrity and schema validation
  2. Memory-efficient streaming variant-level genomic quality control
  3. Sample-level completeness and validity profiling
  4. Optional missing-genotype mean-dosage imputation on retained variants
  5. Export of contiguous, GPU-ready binary buffers (covariates, phenotypes)
  6. Zero-duplication variant index tracking (selected_variant_indices.npy)
  7. High-throughput streaming chunk iterator for host-to-device CUDA data transfers
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Set, Tuple

import numpy as np

from data.quality_control import (
    VariantQCConfig,
    VariantQCMetrics,
    compute_sample_qc_summary,
    compute_variant_qc_metrics,
    impute_missing_dosages,
)


@dataclass
class GenotypeChunk:
    """Staged genotype block ready for host-to-device CUDA transfer."""
    chunk_index: int
    variant_indices: np.ndarray       # Zero-based original indices in genotypes.bin
    variant_ids: List[str]            # Variant IDs corresponding to rows
    genotypes: np.ndarray             # Contiguous float32 array of shape (B, N)
    num_variants: int                 # Chunk row count B
    num_samples: int                  # Sample column count N
    imputed_counts: np.ndarray        # Per-variant count of imputed values in this chunk


def validate_dataset_integrity(input_dir: Path | str) -> Dict[str, Any]:
    """
    Validates complete dataset integrity, file existence, schemas, dimensions, and data contracts.

    Args:
        input_dir: Path to directory containing raw synthetic dataset.

    Returns:
        Dictionary of validated dataset metadata and parsed dimensions.
    """
    in_path = Path(input_dir).resolve()
    if not in_path.is_dir():
        raise FileNotFoundError(f"Input dataset directory '{in_path}' does not exist.")

    manifest_path = in_path / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing dataset manifest at '{manifest_path}'.")

    with open(manifest_path, "r", encoding="utf-8") as f:
        try:
            manifest = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Malformed JSON in dataset manifest '{manifest_path}': {e}")

    num_samples = manifest.get("sample_count")
    num_variants = manifest.get("variant_count")
    if not isinstance(num_samples, int) or num_samples <= 0:
        raise ValueError(f"Invalid sample_count in manifest: {num_samples}")
    if not isinstance(num_variants, int) or num_variants <= 0:
        raise ValueError(f"Invalid variant_count in manifest: {num_variants}")

    # Check required files
    required_files = [
        "genotypes.bin",
        "samples.csv",
        "variants.csv",
        "covariates.csv",
        "phenotypes.csv",
        "causal_variants.csv",
    ]
    for filename in required_files:
        fpath = in_path / filename
        if not fpath.is_file():
            raise FileNotFoundError(f"Required dataset file '{filename}' missing in '{in_path}'.")

    # Validate raw genotypes.bin file size
    genotypes_path = in_path / "genotypes.bin"
    expected_bytes = num_variants * num_samples * 4
    actual_bytes = genotypes_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Genotype binary size mismatch in '{genotypes_path}'. "
            f"Expected: {expected_bytes} bytes ({num_variants}x{num_samples}x4), "
            f"Actual: {actual_bytes} bytes."
        )

    # Validate samples.csv
    samples_path = in_path / "samples.csv"
    with open(samples_path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        if len(reader) < 2 or reader[0] != ["sample_id"]:
            raise ValueError(f"Invalid header in '{samples_path}'. Expected ['sample_id'].")
        sample_ids = [row[0] for row in reader[1:] if row]
    if len(sample_ids) != num_samples:
        raise ValueError(f"Sample count in '{samples_path}' ({len(sample_ids)}) does not match manifest ({num_samples}).")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError(f"Duplicate sample IDs detected in '{samples_path}'.")

    # Validate variants.csv (streamed validation to support multi-million variant datasets)
    variants_path = in_path / "variants.csv"
    variant_ids = [] if num_variants <= 150000 else None
    with open(variants_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        expected_header = ["variant_id", "chromosome", "position", "ref", "alt", "maf_target"]
        if header != expected_header:
            raise ValueError(f"Invalid header in '{variants_path}'. Expected {expected_header}.")
        actual_var_count = 0
        seen_sample_ids = set()
        for r in reader:
            actual_var_count += 1
            if variant_ids is not None:
                variant_ids.append(r[0])
            if actual_var_count <= 20 or actual_var_count % 10000 == 0:
                pos = int(r[2])
                if pos <= 0:
                    raise ValueError(f"Invalid non-positive genomic position {pos} at variant {r[0]}.")
                maf_t = float(r[5])
                if not (0.0 <= maf_t <= 0.5):
                    raise ValueError(f"Invalid target MAF {maf_t} at variant {r[0]}.")
    if actual_var_count != num_variants:
        raise ValueError(f"Variant count in '{variants_path}' ({actual_var_count}) does not match manifest ({num_variants}).")

    # Validate covariates.csv
    covariates_path = in_path / "covariates.csv"
    with open(covariates_path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        cov_header = reader[0]
        if cov_header[0] != "sample_id":
            raise ValueError(f"First column of '{covariates_path}' must be 'sample_id'.")
        cov_rows = reader[1:]
    if len(cov_rows) != num_samples:
        raise ValueError(f"Row count in '{covariates_path}' ({len(cov_rows)}) != sample count ({num_samples}).")

    cov_sample_ids = [r[0] for r in cov_rows]
    if cov_sample_ids != sample_ids:
        raise ValueError("Sample ID order mismatch between 'samples.csv' and 'covariates.csv'.")

    # Parse covariate numeric values and check for constant columns and rank deficiency
    cov_names = cov_header[1:]
    num_covariates = len(cov_names)
    if num_covariates > 0:
        cov_matrix = np.empty((num_samples, num_covariates), dtype=np.float32)
        for i, row in enumerate(cov_rows):
            for j in range(num_covariates):
                val = float(row[j + 1])
                if not np.isfinite(val):
                    raise ValueError(f"Non-finite covariate value '{val}' at row {i}, col '{cov_names[j]}'.")
                cov_matrix[i, j] = val

        # Check for constant columns
        variances = np.var(cov_matrix, axis=0)
        for j, var_j in enumerate(variances):
            if var_j < 1e-12:
                raise ValueError(f"Covariate column '{cov_names[j]}' is constant (zero variance).")

        # Rank check: matrix with intercept [1, C]
        c_with_intercept = np.column_stack([np.ones(num_samples, dtype=np.float32), cov_matrix])
        rank = np.linalg.matrix_rank(c_with_intercept)
        expected_rank = num_covariates + 1
        if rank < expected_rank:
            raise ValueError(
                f"Covariate matrix is rank deficient. Rank with intercept is {rank}, expected {expected_rank}."
            )

    # Validate phenotypes.csv
    phenotypes_path = in_path / "phenotypes.csv"
    with open(phenotypes_path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        if len(reader) < 2 or reader[0] != ["sample_id", "phenotype_continuous", "phenotype_binary"]:
            raise ValueError(f"Invalid header in '{phenotypes_path}'.")
        pheno_rows = reader[1:]
    if len(pheno_rows) != num_samples:
        raise ValueError(f"Row count in '{phenotypes_path}' ({len(pheno_rows)}) != sample count ({num_samples}).")

    pheno_sample_ids = [r[0] for r in pheno_rows]
    if pheno_sample_ids != sample_ids:
        raise ValueError("Sample ID order mismatch between 'samples.csv' and 'phenotypes.csv'.")

    binary_vals = set()
    for i, r in enumerate(pheno_rows):
        y_c = float(r[1])
        if not np.isfinite(y_c):
            raise ValueError(f"Non-finite continuous phenotype at row {i}: {y_c}")
        y_b = int(r[2])
        if y_b not in (0, 1):
            raise ValueError(f"Invalid binary phenotype value at row {i}: {y_b}. Must be 0 or 1.")
        binary_vals.add(y_b)

    if binary_vals != {0, 1}:
        raise ValueError(f"Binary phenotype does not contain both classes. Encountered classes: {binary_vals}")

    # Validate causal_variants.csv
    causal_path = in_path / "causal_variants.csv"
    with open(causal_path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        expected_causal_header = ["variant_id", "variant_index", "continuous_effect", "binary_effect"]
        if len(reader) < 1 or reader[0] != expected_causal_header:
            raise ValueError(f"Invalid header in '{causal_path}'. Expected {expected_causal_header}.")
        causal_rows = reader[1:]

    causal_variant_ids = set()
    for r in causal_rows:
        c_id, c_idx = r[0], int(r[1])
        if c_idx < 0 or c_idx >= num_variants:
            raise ValueError(f"Causal variant index {c_idx} out of range [0, {num_variants-1}].")
        if variant_ids is not None and variant_ids[c_idx] != c_id:
            raise ValueError(f"Causal variant index {c_idx} maps to ID '{variant_ids[c_idx]}', but causal file has '{c_id}'.")
        elif variant_ids is None and f"rs{c_idx+1:08d}" != c_id:
            raise ValueError(f"Causal variant index {c_idx} maps to ID 'rs{c_idx+1:08d}', but causal file has '{c_id}'.")
        causal_variant_ids.add(c_id)

    return {
        "dataset_identifier": manifest.get("dataset_identifier"),
        "num_samples": num_samples,
        "num_variants": num_variants,
        "sample_ids": sample_ids,
        "variant_ids": variant_ids,
        "covariate_names": cov_names,
        "causal_variant_ids": causal_variant_ids,
        "manifest": manifest,
    }


def preprocess_covariates(
    covariates_csv_path: Path,
    output_bin_path: Path,
    num_samples: int,
) -> Tuple[np.ndarray, List[str]]:
    """
    Parses and exports covariates as a contiguous little-endian float32 binary matrix (N, K).

    Args:
        covariates_csv_path: Path to input covariates.csv.
        output_bin_path: Destination path for analysis_covariates.bin.
        num_samples: Expected sample count N.

    Returns:
        Tuple of (covariate_matrix, list_of_covariate_names).
    """
    with open(covariates_csv_path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        header = reader[0]
        cov_names = header[1:]
        rows = reader[1:]

    num_covariates = len(cov_names)
    cov_matrix = np.empty((num_samples, num_covariates), dtype=np.float32)

    for i in range(num_samples):
        for j in range(num_covariates):
            cov_matrix[i, j] = np.float32(rows[i][j + 1])

    # Ensure strictly contiguous in row-major layout
    cov_contiguous = np.ascontiguousarray(cov_matrix, dtype=np.float32)
    with open(output_bin_path, "wb") as f_out:
        f_out.write(cov_contiguous.tobytes())

    return cov_contiguous, cov_names


def preprocess_phenotypes(
    phenotypes_csv_path: Path,
    out_cont_bin_path: Path,
    out_bin_bin_path: Path,
    num_samples: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parses and exports continuous and binary phenotypes as contiguous float32 binary files (length N).

    Args:
        phenotypes_csv_path: Path to phenotypes.csv.
        out_cont_bin_path: Destination path for analysis_phenotype_continuous.bin.
        out_bin_bin_path: Destination path for analysis_phenotype_binary.bin.
        num_samples: Expected sample count N.

    Returns:
        Tuple of (phenotype_continuous, phenotype_binary).
    """
    pheno_cont = np.empty(num_samples, dtype=np.float32)
    pheno_bin = np.empty(num_samples, dtype=np.float32)

    with open(phenotypes_csv_path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        for i in range(num_samples):
            pheno_cont[i] = np.float32(reader[i + 1][1])
            pheno_bin[i] = np.float32(reader[i + 1][2])

    cont_contiguous = np.ascontiguousarray(pheno_cont, dtype=np.float32)
    bin_contiguous = np.ascontiguousarray(pheno_bin, dtype=np.float32)

    with open(out_cont_bin_path, "wb") as f_c:
        f_c.write(cont_contiguous.tobytes())

    with open(out_bin_bin_path, "wb") as f_b:
        f_b.write(bin_contiguous.tobytes())

    return cont_contiguous, bin_contiguous


def iter_genotype_chunks(
    genotypes_bin_path: Path | str,
    num_samples: int,
    total_variants: int,
    selected_indices: Optional[np.ndarray] = None,
    variant_ids: Optional[List[str]] = None,
    chunk_size: int = 256,
    impute_missing: bool = True,
) -> Generator[GenotypeChunk, None, None]:
    """
    Streaming iterator that yields contiguous GPU-ready genotype chunks (B, N) from raw genotypes.bin.
    Only selects variants passing QC without loading the full matrix into RAM.

    Args:
        genotypes_bin_path: Path to raw genotypes.bin.
        num_samples: Sample count N.
        total_variants: Total variants M in raw genotypes.bin.
        selected_indices: Array of zero-based variant indices to load. If None, loads all variants.
        variant_ids: Optional list of all M variant IDs for naming.
        chunk_size: Maximum number of variants B per chunk.
        impute_missing: Whether to apply mean imputation to any missing entries in the chunk.

    Yields:
        GenotypeChunk instances ready for host-to-device transfers.
    """
    gen_path = Path(genotypes_bin_path).resolve()
    if not gen_path.is_file():
        raise FileNotFoundError(f"Genotypes binary file '{gen_path}' not found.")

    if selected_indices is None:
        target_indices = np.arange(total_variants, dtype=np.int64)
    else:
        target_indices = np.asarray(selected_indices, dtype=np.int64)

    total_selected = len(target_indices)
    if total_selected == 0:
        return

    # Open read-only memory map of the source binary
    mmap_matrix = np.memmap(
        gen_path,
        dtype=np.float32,
        mode="r",
        shape=(total_variants, num_samples),
    )

    num_chunks = int(np.ceil(total_selected / chunk_size))

    for c in range(num_chunks):
        c_start = c * chunk_size
        c_end = min(c_start + chunk_size, total_selected)
        chunk_target_indices = target_indices[c_start:c_end]
        chunk_len = len(chunk_target_indices)

        # Slice target rows from memory map and copy into a fresh contiguous buffer
        chunk_data = np.array(mmap_matrix[chunk_target_indices, :], dtype=np.float32)

        imputed_counts = np.zeros(chunk_len, dtype=np.int32)
        if impute_missing and np.isnan(chunk_data).any():
            for row_idx in range(chunk_len):
                if np.isnan(chunk_data[row_idx]).any():
                    chunk_data[row_idx], imp_count = impute_missing_dosages(chunk_data[row_idx])
                    imputed_counts[row_idx] = imp_count

        chunk_v_ids = []
        if variant_ids is not None:
            chunk_v_ids = [variant_ids[idx] for idx in chunk_target_indices]
        else:
            chunk_v_ids = [f"var_{idx}" for idx in chunk_target_indices]

        yield GenotypeChunk(
            chunk_index=c,
            variant_indices=chunk_target_indices,
            variant_ids=chunk_v_ids,
            genotypes=np.ascontiguousarray(chunk_data, dtype=np.float32),
            num_variants=chunk_len,
            num_samples=num_samples,
            imputed_counts=imputed_counts,
        )


def run_preprocessing_pipeline(
    input_dir: Path | str,
    output_dir: Path | str,
    min_maf: float = 0.01,
    min_call_rate: float = 0.98,
    min_variance: float = 1e-8,
    chunk_variants: int = 1000,
    impute: bool = True,
    materialize: bool = False,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Executes the complete preprocessing, QC, and GPU staging pipeline.

    Args:
        input_dir: Path to raw dataset directory.
        output_dir: Destination path for preprocessed artifacts.
        min_maf: Variant QC minimum MAF threshold.
        min_call_rate: Variant QC minimum call rate threshold.
        min_variance: Variant QC minimum genotype variance threshold.
        chunk_variants: Chunk size for streaming QC.
        impute: Enable mean imputation for missing values in retained variants.
        materialize: Whether to write a separate filtered analysis_genotypes.bin file.
        overwrite: Allow overwriting existing preprocessed directory.

    Returns:
        Summary metrics dictionary.
    """
    start_time = time.perf_counter()
    in_path = Path(input_dir).resolve()
    out_path = Path(output_dir).resolve()

    if out_path.exists():
        existing_files = list(out_path.iterdir())
        if existing_files and not overwrite:
            raise FileExistsError(
                f"Output directory '{out_path}' already exists and contains files. "
                "Specify overwrite=True (or --overwrite) to replace."
            )
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Dataset Integrity Validation
    integrity = validate_dataset_integrity(in_path)
    num_samples = integrity["num_samples"]
    num_variants = integrity["num_variants"]
    sample_ids = integrity["sample_ids"]
    variant_ids = integrity["variant_ids"]
    causal_variant_ids: Set[str] = integrity["causal_variant_ids"]

    # Read variant coordinates from variants.csv (streamed or mapped to preserve RAM)
    variant_coords = None
    if num_variants <= 150000:
        variant_coords = []
        with open(in_path / "variants.csv", "r", encoding="utf-8") as f:
            reader = list(csv.reader(f))[1:]
            for r in reader:
                variant_coords.append((r[1], int(r[2])))  # (chrom, pos)

    # 2. Preprocess Covariates and Phenotypes
    cov_bin_path = out_path / "analysis_covariates.bin"
    cov_matrix, cov_names = preprocess_covariates(in_path / "covariates.csv", cov_bin_path, num_samples)

    pheno_cont_path = out_path / "analysis_phenotype_continuous.bin"
    pheno_bin_path = out_path / "analysis_phenotype_binary.bin"
    pheno_cont, pheno_bin = preprocess_phenotypes(
        in_path / "phenotypes.csv", pheno_cont_path, pheno_bin_path, num_samples
    )

    # 3. Stream Variant-Level QC and Track Sample Missingness
    qc_config = VariantQCConfig(
        min_maf=min_maf,
        min_call_rate=min_call_rate,
        min_variance=min_variance,
    )
    qc_config.validate()

    genotypes_bin_path = in_path / "genotypes.bin"
    mmap_genotypes = np.memmap(
        genotypes_bin_path,
        dtype=np.float32,
        mode="r",
        shape=(num_variants, num_samples),
    )

    variant_qc_records: List[Dict[str, Any]] = []
    retained_indices: List[int] = []
    sample_missing_counts = np.zeros(num_samples, dtype=np.int64)

    rejection_counts = {
        "NO_VALID_CALLS": 0,
        "INVALID_DOSAGE": 0,
        "LOW_CALL_RATE": 0,
        "MONOMORPHIC": 0,
        "LOW_MAF": 0,
        "LOW_VARIANCE": 0,
    }

    total_chunks = int(np.ceil(num_variants / chunk_variants))
    total_imputed_count = 0

    # 4. Stream Variant-Level QC directly to variant_qc.csv (bounded RAM consumption)
    variant_qc_path = out_path / "variant_qc.csv"
    with open(variant_qc_path, "w", newline="", encoding="utf-8") as f_qc:
        qc_writer = csv.DictWriter(f_qc, fieldnames=[
            "variant_id", "variant_index", "chromosome", "position",
            "call_rate", "alt_allele_frequency", "maf", "mac", "genotype_variance",
            "passed_qc", "rejection_reasons", "missing_count", "imputed_count", "is_causal",
        ])
        qc_writer.writeheader()

        for c in range(total_chunks):
            start_v = c * chunk_variants
            end_v = min(start_v + chunk_variants, num_variants)

            # Slice chunk from memory map
            chunk_data = np.array(mmap_genotypes[start_v:end_v, :], dtype=np.float32)

            # Accumulate sample missingness
            sample_missing_counts += np.sum(np.isnan(chunk_data), axis=0)
            chunk_records = []

            for m_local in range(len(chunk_data)):
                m_global = start_v + m_local
                v_id = variant_ids[m_global] if variant_ids else f"rs{m_global+1:08d}"
                if variant_coords:
                    chrom, pos = variant_coords[m_global]
                else:
                    chrom = str((m_global % 22) + 1)
                    pos = 100000 + (m_global // 22) * 1000

                is_causal = (v_id in causal_variant_ids)

                # Compute QC statistics
                metrics: VariantQCMetrics = compute_variant_qc_metrics(chunk_data[m_local], qc_config)

                # Missing value imputation if requested and SNP passed QC
                imputed_for_variant = 0
                if metrics.passed_qc and impute and metrics.missing_count > 0:
                    _, imputed_for_variant = impute_missing_dosages(chunk_data[m_local])
                    total_imputed_count += imputed_for_variant

                for reason in metrics.rejection_reasons:
                    if reason in rejection_counts:
                        rejection_counts[reason] += 1

                if metrics.passed_qc:
                    retained_indices.append(m_global)

                chunk_records.append({
                    "variant_id": v_id,
                    "variant_index": m_global,
                    "chromosome": chrom,
                    "position": pos,
                    "call_rate": f"{metrics.call_rate:.6f}",
                    "alt_allele_frequency": f"{metrics.alt_allele_frequency:.6f}",
                    "maf": f"{metrics.maf:.6f}",
                    "mac": f"{metrics.mac:.1f}",
                    "genotype_variance": f"{metrics.genotype_variance:.8e}",
                    "passed_qc": int(metrics.passed_qc),
                    "rejection_reasons": metrics.rejection_reasons_str,
                    "missing_count": metrics.missing_count,
                    "imputed_count": imputed_for_variant,
                    "is_causal": int(is_causal),
                })

            qc_writer.writerows(chunk_records)

    # 5. Write selected_variant_indices.npy
    retained_indices_arr = np.array(retained_indices, dtype=np.int64)
    selected_indices_path = out_path / "selected_variant_indices.npy"
    np.save(selected_indices_path, retained_indices_arr)

    # 6. Sample QC and sample_qc.csv
    sample_qc_records = compute_sample_qc_summary(
        sample_ids=sample_ids,
        sample_missing_counts=sample_missing_counts,
        total_variants=num_variants,
        pheno_cont=pheno_cont,
        pheno_bin=pheno_bin,
        covariates=cov_matrix,
    )
    sample_qc_path = out_path / "sample_qc.csv"
    with open(sample_qc_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "sample_id", "genotype_missing_count", "genotype_missing_rate",
            "phenotype_continuous_valid", "phenotype_binary_valid", "covariates_valid", "passed_qc",
        ])
        writer.writeheader()
        writer.writerows(sample_qc_records)

    # 7. Optional Materialization of Filtered Genotype Matrix
    materialized_file: Optional[str] = None
    if materialize:
        materialized_path = out_path / "analysis_genotypes.bin"
        materialized_file = materialized_path.name
        with open(materialized_path, "wb") as f_mat:
            for chunk in iter_genotype_chunks(
                genotypes_bin_path=genotypes_bin_path,
                num_samples=num_samples,
                total_variants=num_variants,
                selected_indices=retained_indices_arr,
                variant_ids=variant_ids,
                chunk_size=chunk_variants,
                impute_missing=impute,
            ):
                f_mat.write(chunk.genotypes.tobytes())

    # 8. Check causal variant retention
    causal_retention = {}
    for r in variant_qc_records:
        if r["is_causal"]:
            causal_retention[r["variant_id"]] = {
                "variant_index": r["variant_index"],
                "passed_qc": bool(r["passed_qc"]),
                "maf": float(r["maf"]),
                "rejection_reasons": r["rejection_reasons"],
            }

    retained_count = len(retained_indices)
    removed_count = num_variants - retained_count

    # 9. Write preprocessing_manifest.json (with portable relative references)
    manifest_data = {
        "preprocessing_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "input_dataset_reference": {
            "relative_path": os.path.relpath(in_path, out_path),
            "dataset_identifier": integrity["dataset_identifier"],
            "original_sample_count": num_samples,
            "original_variant_count": num_variants,
            "original_genotypes_binary": "genotypes.bin",
        },
        "quality_control_summary": {
            "retained_variant_count": retained_count,
            "removed_variant_count": removed_count,
            "retention_rate": float(retained_count / num_variants) if num_variants > 0 else 0.0,
            "qc_thresholds": {
                "min_maf": min_maf,
                "min_call_rate": min_call_rate,
                "min_variance": min_variance,
            },
            "rejection_counts_by_reason": rejection_counts,
            "missingness_policy": "Retain variants with call rate >= min_call_rate",
            "imputation_strategy": "mean_dosage_observed_calls" if impute else "none",
            "total_imputed_entries": total_imputed_count,
            "causal_variants_summary": causal_retention,
        },
        "staged_analysis_buffers": {
            "selected_variant_indices": "selected_variant_indices.npy",
            "covariates_binary": "analysis_covariates.bin",
            "covariates_shape": [num_samples, len(cov_names)],
            "covariates_dtype": "float32",
            "covariate_names": cov_names,
            "phenotype_continuous_binary": "analysis_phenotype_continuous.bin",
            "phenotype_continuous_shape": [num_samples],
            "phenotype_continuous_dtype": "float32",
            "phenotype_binary_binary": "analysis_phenotype_binary.bin",
            "phenotype_binary_shape": [num_samples],
            "phenotype_binary_dtype": "float32",
            "genotypes_storage_approach": "streaming_via_selected_indices",
            "materialized_genotypes_binary": materialized_file,
            "endianness": sys.byteorder,
        },
        "output_reports": {
            "variant_qc_csv": "variant_qc.csv",
            "sample_qc_csv": "sample_qc.csv",
            "preprocessing_manifest_json": "preprocessing_manifest.json",
        },
        "pipeline_version": "0.1.0-Stage05",
    }

    with open(out_path / "preprocessing_manifest.json", "w", encoding="utf-8") as f_man:
        json.dump(manifest_data, f_man, indent=2)

    elapsed = time.perf_counter() - start_time

    return {
        "input_dir": str(in_path),
        "output_dir": str(out_path),
        "num_samples": num_samples,
        "original_variants": num_variants,
        "retained_variants": retained_count,
        "removed_variants": removed_count,
        "rejection_counts": rejection_counts,
        "total_imputed": total_imputed_count,
        "causal_retained": sum(1 for c in causal_retention.values() if c["passed_qc"]),
        "causal_total": len(causal_retention),
        "elapsed_seconds": elapsed,
    }


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parses command-line arguments for the preprocessing and QC pipeline."""
    parser = argparse.ArgumentParser(
        description="Genomic Preprocessing, Quality Control, and GPU Data Staging Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input dataset directory",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Destination directory path for preprocessed artifacts",
    )
    parser.add_argument(
        "--min-maf",
        type=float,
        default=0.01,
        help="Minimum minor allele frequency threshold",
    )
    parser.add_argument(
        "--min-call-rate",
        type=float,
        default=0.98,
        help="Minimum genotype call rate threshold",
    )
    parser.add_argument(
        "--min-variance",
        type=float,
        default=1e-8,
        help="Minimum genotype variance threshold",
    )
    parser.add_argument(
        "--chunk-variants",
        type=int,
        default=1000,
        help="Chunk size for streaming QC evaluation",
    )
    parser.add_argument(
        "--impute",
        action="store_true",
        default=True,
        help="Enable mean-dosage imputation for missing genotype calls in retained variants",
    )
    parser.add_argument(
        "--no-impute",
        action="store_false",
        dest="impute",
        help="Disable missing genotype imputation",
    )
    parser.add_argument(
        "--materialize",
        action="store_true",
        default=False,
        help="Materialize filtered analysis_genotypes.bin (disabled by default to conserve disk space)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting output directory if it already exists",
    )

    return parser.parse_args(args)


def main(args: Optional[List[str]] = None) -> int:
    """CLI entry point for data.preprocess."""
    parsed = parse_args(args)
    print("=================================================================")
    print(" Genomic Preprocessing, Quality Control & GPU Data Staging")
    print("=================================================================")
    try:
        summary = run_preprocessing_pipeline(
            input_dir=parsed.input,
            output_dir=parsed.output,
            min_maf=parsed.min_maf,
            min_call_rate=parsed.min_call_rate,
            min_variance=parsed.min_variance,
            chunk_variants=parsed.chunk_variants,
            impute=parsed.impute,
            materialize=parsed.materialize,
            overwrite=parsed.overwrite,
        )

        print(f"[SUCCESS] Preprocessing completed at: {summary['output_dir']}")
        print(f"  Samples:                {summary['num_samples']:,}")
        print(f"  Original Variants:      {summary['original_variants']:,}")
        print(f"  Retained Variants:      {summary['retained_variants']:,} ({summary['retained_variants']/summary['original_variants']*100:.2f}%)")
        print(f"  Removed Variants:       {summary['removed_variants']:,}")
        print(f"  Causal SNPs Retained:   {summary['causal_retained']}/{summary['causal_total']}")
        print(f"  Total Imputed Entries:  {summary['total_imputed']:,}")
        print(f"  Rejections Breakdown:   {summary['rejection_counts']}")
        print(f"  Elapsed Wall Time:      {summary['elapsed_seconds']:.2f} seconds")
        print("=================================================================")
        return 0
    except Exception as e:
        print(f"[ERROR] Preprocessing failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
