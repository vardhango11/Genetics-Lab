"""
data/gen_dataset.py - Memory-Efficient Synthetic Genomic Dataset Generator.

Generates reproducible synthetic GWAS datasets for privacy-aware GPU benchmarking:
  - Raw float32 genotype dosages (0, 1, 2) in variant-major storage (M variants, N samples)
  - Continuous phenotypes with planted causal variant effects and environmental covariates
  - Binary case-control phenotypes with logistic Bernoulli sampling
  - Sample-level covariates (2 continuous, 1 binary)
  - Full metadata catalogs (samples, variants, covariates, phenotypes, causal ground truth, manifest)

Extends and formalizes the synthetic VCF concepts from Gyosa (gen_vcf.py, gen_large_vcf.py)
into a rigorous, memory-efficient GWAS simulation engine.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# Default simulation parameters
DEFAULT_SAMPLE_COUNT = 2048
DEFAULT_CHUNK_VARIANTS = 1000
DEFAULT_RANDOM_SEED = 42
DEFAULT_NUM_CAUSAL = 5
DEFAULT_MIN_MAF = 0.05
DEFAULT_MAX_MAF = 0.50
DEFAULT_NUM_CONT_COV = 2
DEFAULT_NUM_BIN_COV = 1


def calculate_variant_count(
    target_size_mb: float,
    num_samples: int,
    bytes_per_dosage: int = 4,
) -> Tuple[int, int, int, int]:
    """
    Computes variant count M from target decimal megabytes and sample count N.

    Args:
        target_size_mb: Target logical genotype size in decimal megabytes (1 MB = 1,000,000 bytes).
        num_samples: Number of biological samples (N).
        bytes_per_dosage: Bytes per float32 dosage (default 4).

    Returns:
        Tuple of (num_variants, target_bytes, actual_bytes, rounding_difference_bytes).
    """
    target_bytes = int(target_size_mb * 1_000_000)
    bytes_per_variant = num_samples * bytes_per_dosage
    num_variants = max(1, round(target_bytes / bytes_per_variant))
    actual_bytes = num_variants * bytes_per_variant
    rounding_diff = actual_bytes - target_bytes
    return num_variants, target_bytes, actual_bytes, rounding_diff


def check_disk_space(target_dir: Path, required_bytes: int, safety_multiplier: float = 1.5) -> None:
    """
    Verifies that sufficient free disk space exists before starting large binary generation.

    Args:
        target_dir: Destination directory path.
        required_bytes: Estimated size of generated data in bytes.
        safety_multiplier: Headroom multiplier (default 1.5x required bytes).
    """
    parent = target_dir.parent if target_dir.parent.exists() else Path.cwd()
    stat = shutil.disk_usage(parent)
    needed = int(required_bytes * safety_multiplier) + 50 * 1024 * 1024  # 50 MB safety margin

    if stat.free < needed:
        raise OSError(
            f"Insufficient disk space on {parent}. Required: {needed / (1024*1024):.2f} MB, "
            f"Available: {stat.free / (1024*1024):.2f} MB."
        )


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid function with clipping to prevent overflow."""
    z_clipped = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def generate_dataset(
    output_dir: Path | str,
    num_samples: int = DEFAULT_SAMPLE_COUNT,
    num_variants: Optional[int] = None,
    target_size_mb: Optional[float] = None,
    seed: int = DEFAULT_RANDOM_SEED,
    chunk_variants: int = DEFAULT_CHUNK_VARIANTS,
    num_causal: int = DEFAULT_NUM_CAUSAL,
    min_maf: float = DEFAULT_MIN_MAF,
    max_maf: float = DEFAULT_MAX_MAF,
    num_continuous_covariates: int = DEFAULT_NUM_CONT_COV,
    num_binary_covariates: int = DEFAULT_NUM_BIN_COV,
    overwrite: bool = False,
    dataset_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generates a complete synthetic genomic dataset and writes files to output_dir.

    Args:
        output_dir: Output directory path.
        num_samples: Number of samples (N).
        num_variants: Exact number of variants (M). If None, calculated from target_size_mb.
        target_size_mb: Target genotype size in MB. Used if num_variants is None.
        seed: Master random seed.
        chunk_variants: Variant chunk size for memory-efficient streaming generation.
        num_causal: Number of planted causal SNPs.
        min_maf: Lower bound for minor allele frequency.
        max_maf: Upper bound for minor allele frequency.
        num_continuous_covariates: Number of continuous covariates to generate (default 2).
        num_binary_covariates: Number of binary covariates to generate (default 1).
        overwrite: Overwrite destination directory if it already exists.
        dataset_id: Optional human-readable dataset identifier.

    Returns:
        Summary dictionary with generated dimensions, paths, and execution time.
    """
    start_time = time.perf_counter()
    out_path = Path(output_dir).resolve()

    # 1. Validate parameters
    if num_samples < 10:
        raise ValueError(f"num_samples must be >= 10, got {num_samples}")
    if min_maf <= 0.0 or max_maf > 0.5 or min_maf > max_maf:
        raise ValueError(f"Invalid MAF range [{min_maf}, {max_maf}]. Must satisfy 0 < min <= max <= 0.5")

    if num_variants is None:
        if target_size_mb is None:
            target_size_mb = 10.0  # Default to 10 MB if unspecified
        num_variants, target_bytes, actual_bytes, rounding_diff = calculate_variant_count(
            target_size_mb, num_samples
        )
    else:
        if num_variants < 1:
            raise ValueError(f"num_variants must be >= 1, got {num_variants}")
        actual_bytes = num_variants * num_samples * 4
        target_bytes = actual_bytes
        rounding_diff = 0
        if target_size_mb is None:
            target_size_mb = actual_bytes / 1_000_000.0

    if num_causal < 0 or num_causal > num_variants:
        raise ValueError(f"num_causal must be in range [0, {num_variants}], got {num_causal}")
    if chunk_variants < 1:
        raise ValueError(f"chunk_variants must be >= 1, got {chunk_variants}")

    if dataset_id is None:
        dataset_id = f"synthetic_n{num_samples}_m{num_variants}_s{seed}"

    # 2. Directory and overwrite check
    if out_path.exists():
        existing_files = list(out_path.iterdir())
        if existing_files and not overwrite:
            raise FileExistsError(
                f"Destination directory '{out_path}' already exists and contains files. "
                "Specify overwrite=True (or --overwrite) to replace."
            )
    out_path.mkdir(parents=True, exist_ok=True)

    # 3. Check available disk space
    check_disk_space(out_path, actual_bytes)

    # 4. Generate Samples and Covariates
    sample_ids = [f"sample_{i+1:07d}" for i in range(num_samples)]

    if num_continuous_covariates < 0 or num_binary_covariates < 0:
        raise ValueError("Covariate counts must be non-negative")

    # Sub-RNG for covariates (spawn_key guarantees determinism independent of genotype chunking)
    cov_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1000000001,)))
    cov_definitions = []
    cov_names = []
    cov_columns = []

    # If exactly (2, 1), preserve exact historical seed sequence and variable names
    if num_continuous_covariates == 2 and num_binary_covariates == 1:
        cov_cont_1 = cov_rng.normal(loc=0.0, scale=1.0, size=num_samples).astype(np.float32)
        cov_cont_2 = cov_rng.normal(loc=0.0, scale=1.0, size=num_samples).astype(np.float32)
        cov_bin_1 = cov_rng.binomial(n=1, p=0.5, size=num_samples).astype(np.float32)
        cov_columns = [cov_cont_1, cov_cont_2, cov_bin_1]
        cov_names = ["cov_continuous_1", "cov_continuous_2", "cov_binary_1"]
        cov_definitions = [
            {"name": "cov_continuous_1", "type": "float32", "distribution": "standard_normal"},
            {"name": "cov_continuous_2", "type": "float32", "distribution": "standard_normal"},
            {"name": "cov_binary_1", "type": "float32", "distribution": "bernoulli_p0.5"},
        ]
        gamma_cont = np.array([0.25, -0.20, 0.35], dtype=np.float32)
        gamma_bin = np.array([0.20, -0.15, 0.30], dtype=np.float32)
    else:
        for k in range(num_continuous_covariates):
            name = f"cov_continuous_{k+1}"
            cov_names.append(name)
            cov_definitions.append({"name": name, "type": "float32", "distribution": "standard_normal"})
            cov_columns.append(cov_rng.normal(loc=0.0, scale=1.0, size=num_samples).astype(np.float32))

        for k in range(num_binary_covariates):
            name = f"cov_binary_{k+1}"
            cov_names.append(name)
            cov_definitions.append({"name": name, "type": "float32", "distribution": "bernoulli_p0.5"})
            cov_columns.append(cov_rng.binomial(n=1, p=0.5, size=num_samples).astype(np.float32))

        total_k = len(cov_names)
        gamma_cont = np.array(
            [0.25 * ((-1) ** i) / (1.0 + i * 0.1) for i in range(total_k)], dtype=np.float32
        )
        gamma_bin = np.array(
            [0.20 * ((-1) ** i) / (1.0 + i * 0.1) for i in range(total_k)], dtype=np.float32
        )

    # 5. Generate Variant Catalog and select Causal Variants
    var_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1000000002,)))
    target_mafs = var_rng.uniform(min_maf, max_maf, size=num_variants).astype(np.float32)

    # Deterministic alleles generator table
    allele_pairs = [("A", "G"), ("C", "T"), ("T", "C"), ("G", "A")]

    # Select causal variants without replacement
    if num_causal > 0:
        causal_indices = np.sort(var_rng.choice(num_variants, size=num_causal, replace=False))
        # Continuous effect sizes: moderate effect sizes with random direction
        causal_beta_cont = (
            var_rng.uniform(0.35, 0.75, size=num_causal) * var_rng.choice([-1.0, 1.0], size=num_causal)
        ).astype(np.float32)
        # Binary effect sizes (log odds-ratio scale)
        causal_beta_bin = (
            var_rng.uniform(0.40, 0.85, size=num_causal) * var_rng.choice([-1.0, 1.0], size=num_causal)
        ).astype(np.float32)
    else:
        causal_indices = np.array([], dtype=int)
        causal_beta_cont = np.array([], dtype=np.float32)
        causal_beta_bin = np.array([], dtype=np.float32)

    causal_map = {int(idx): k for k, idx in enumerate(causal_indices)}
    causal_genotypes = np.zeros((num_causal, num_samples), dtype=np.float32)

    # 6. Stream Chunked Genotypes directly to raw binary file
    genotypes_bin_path = out_path / "genotypes.bin"
    total_chunks = math.ceil(num_variants / chunk_variants)

    with open(genotypes_bin_path, "wb") as f_bin:
        for c in range(total_chunks):
            start_v = c * chunk_variants
            end_v = min(start_v + chunk_variants, num_variants)
            chunk_len = end_v - start_v

            # Allocate chunk buffer in RAM: (chunk_len, num_samples)
            chunk_buffer = np.empty((chunk_len, num_samples), dtype=np.float32)

            for m in range(start_v, end_v):
                # Per-variant seeded generator guarantees identical genotypes regardless of chunk size
                rng_m = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(m,)))
                dosage_vector = rng_m.binomial(n=2, p=float(target_mafs[m]), size=num_samples).astype(np.float32)
                chunk_buffer[m - start_v] = dosage_vector

                if m in causal_map:
                    causal_genotypes[causal_map[m]] = dosage_vector

            # Write raw float32 bytes directly without any header
            f_bin.write(chunk_buffer.tobytes())

    # 7. Generate Continuous and Binary Phenotypes
    pheno_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1000000003,)))

    # Covariate linear component: (N,)
    if cov_columns:
        cov_matrix = np.column_stack(cov_columns)  # (N, K)
        cov_comp_cont = cov_matrix @ gamma_cont
        cov_comp_bin = cov_matrix @ gamma_bin
    else:
        cov_comp_cont = np.zeros(num_samples, dtype=np.float32)
        cov_comp_bin = np.zeros(num_samples, dtype=np.float32)

    # Genetic linear component from planted causal variants: (N,)
    if num_causal > 0:
        genetic_comp_cont = np.dot(causal_beta_cont, causal_genotypes)
        genetic_comp_bin = np.dot(causal_beta_bin, causal_genotypes)
    else:
        genetic_comp_cont = np.zeros(num_samples, dtype=np.float32)
        genetic_comp_bin = np.zeros(num_samples, dtype=np.float32)

    # Continuous phenotype: y = alpha + C*gamma + G*beta + epsilon
    intercept_cont = 1.0
    noise_sigma = 1.0
    epsilon = pheno_rng.normal(loc=0.0, scale=noise_sigma, size=num_samples).astype(np.float32)
    phenotype_continuous = intercept_cont + cov_comp_cont + genetic_comp_cont + epsilon

    # Binary phenotype: logit(P(y=1)) = alpha + C*gamma + G*beta
    intercept_bin = -0.35  # Calibrated for balanced case-control ratio (~35-45% cases)
    logit_prob = intercept_bin + cov_comp_bin + genetic_comp_bin
    pi = sigmoid(logit_prob)
    phenotype_binary = pheno_rng.binomial(n=1, p=pi).astype(np.int32)

    case_count = int(np.sum(phenotype_binary == 1))
    control_count = int(np.sum(phenotype_binary == 0))

    # Guard for small sample sizes in unit tests: ensure both classes are represented
    if case_count == 0 and num_samples >= 2:
        idx_max = int(np.argmax(pi))
        phenotype_binary[idx_max] = 1
        case_count += 1
        control_count -= 1
    elif control_count == 0 and num_samples >= 2:
        idx_min = int(np.argmin(pi))
        phenotype_binary[idx_min] = 0
        control_count += 1
        case_count -= 1

    if case_count == 0 or control_count == 0:
        raise RuntimeError(
            f"Failed to generate valid binary phenotype: cases={case_count}, controls={control_count}."
        )

    # 8. Write Metadata CSV Files

    # samples.csv
    samples_csv_path = out_path / "samples.csv"
    with open(samples_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id"])
        for s_id in sample_ids:
            writer.writerow([s_id])

    # variants.csv (streamed in chunks to preserve host RAM on multi-million variant datasets)
    variants_csv_path = out_path / "variants.csv"
    with open(variants_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["variant_id", "chromosome", "position", "ref", "alt", "maf_target"])
        buf_rows = []
        for m in range(num_variants):
            ref, alt = allele_pairs[m % 4]
            buf_rows.append([
                f"rs{m+1:08d}",
                str((m % 22) + 1),
                100000 + (m // 22) * 1000,
                ref,
                alt,
                f"{target_mafs[m]:.6f}",
            ])
            if len(buf_rows) >= 50000:
                writer.writerows(buf_rows)
                buf_rows = []
        if buf_rows:
            writer.writerows(buf_rows)

    # covariates.csv
    covariates_csv_path = out_path / "covariates.csv"
    with open(covariates_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id"] + cov_names)
        for n in range(num_samples):
            row = [sample_ids[n]]
            for c_idx, c_name in enumerate(cov_names):
                val = cov_columns[c_idx][n]
                if "binary" in c_name:
                    row.append(str(int(val)))
                else:
                    row.append(f"{val:.6f}")
            writer.writerow(row)

    # phenotypes.csv
    phenotypes_csv_path = out_path / "phenotypes.csv"
    with open(phenotypes_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "phenotype_continuous", "phenotype_binary"])
        for n in range(num_samples):
            writer.writerow([
                sample_ids[n],
                f"{phenotype_continuous[n]:.6f}",
                f"{phenotype_binary[n]}",
            ])

    # causal_variants.csv
    causal_csv_path = out_path / "causal_variants.csv"
    with open(causal_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["variant_id", "variant_index", "continuous_effect", "binary_effect"])
        for k, idx in enumerate(causal_indices):
            writer.writerow([
                f"rs{idx+1:08d}",
                idx,  # Zero-based index as specified in contract
                f"{causal_beta_cont[k]:.6f}",
                f"{causal_beta_bin[k]:.6f}",
            ])

    # 9. Write dataset_manifest.json
    manifest_path = out_path / "dataset_manifest.json"
    actual_file_size = genotypes_bin_path.stat().st_size

    manifest_data = {
        "dataset_identifier": dataset_id,
        "generation_seed": seed,
        "sample_count": num_samples,
        "variant_count": num_variants,
        "genotype_shape": [num_variants, num_samples],
        "genotype_dtype": "float32",
        "byte_order": sys.byteorder,
        "storage_layout": "variant_major",
        "byte_offset_formula": "4 * (m * N + n)",
        "genotype_coding": [0.0, 1.0, 2.0],
        "target_size_bytes": target_bytes,
        "actual_binary_bytes": actual_file_size,
        "rounding_difference_bytes": rounding_diff,
        "chunk_size_variants": chunk_variants,
        "covariate_definitions": cov_definitions,
        "phenotype_generation_config": {
            "continuous": {
                "intercept": intercept_cont,
                "covariate_weights": [float(x) for x in gamma_cont],
                "noise_sigma": noise_sigma,
            },
            "binary": {
                "intercept": intercept_bin,
                "covariate_weights": [float(x) for x in gamma_bin],
                "cases": case_count,
                "controls": control_count,
                "prevalence": float(case_count / num_samples),
            },
        },
        "causal_variants_config": {
            "count": num_causal,
            "zero_based_indices": [int(x) for x in causal_indices],
            "variant_ids": [f"rs{int(x)+1:08d}" for x in causal_indices],
        },
        "output_files": {
            "genotypes_binary": "genotypes.bin",
            "samples_csv": "samples.csv",
            "variants_csv": "variants.csv",
            "covariates_csv": "covariates.csv",
            "phenotypes_csv": "phenotypes.csv",
            "causal_variants_csv": "causal_variants.csv",
            "manifest_json": "dataset_manifest.json",
        },
        "generator_version": "0.1.0-Stage04",
        "simplifying_simulation_assumptions": [
            "Independent SNP dosage sampling via Binomial(2, MAF) without linkage disequilibrium (LD).",
            "No missing genotype dosages in baseline dataset.",
            "Sample-level covariates are independent of SNP genotypes.",
            "Purely synthetic genomic simulation; not derived from patient medical data.",
        ],
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    elapsed_time = time.perf_counter() - start_time

    return {
        "dataset_id": dataset_id,
        "output_dir": str(out_path),
        "num_samples": num_samples,
        "num_variants": num_variants,
        "genotype_bytes": actual_file_size,
        "num_causal": num_causal,
        "cases": case_count,
        "controls": control_count,
        "elapsed_seconds": elapsed_time,
    }


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parses command-line arguments for the dataset generator."""
    parser = argparse.ArgumentParser(
        description="Synthetic Genomic Dataset Generator for Privacy-Aware GPU-Based GWAS",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--size-mb",
        type=float,
        default=None,
        help="Target logical genotype size in decimal megabytes (e.g. 10, 100, 250, 1000)",
    )
    group.add_argument(
        "--variants",
        type=int,
        default=None,
        help="Explicit number of variants M (e.g. 100 for smoke testing)",
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_SAMPLE_COUNT,
        help="Number of biological samples N",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="Pseudorandom generation seed",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Destination directory path for generated dataset files",
    )
    parser.add_argument(
        "--chunk-variants",
        type=int,
        default=DEFAULT_CHUNK_VARIANTS,
        help="Variant chunk size for memory-efficient streaming generation",
    )
    parser.add_argument(
        "--num-causal",
        type=int,
        default=DEFAULT_NUM_CAUSAL,
        help="Number of causal SNPs with planted associations",
    )
    parser.add_argument(
        "--num-continuous-covariates",
        type=int,
        default=DEFAULT_NUM_CONT_COV,
        help="Number of continuous covariates to generate (default: 2)",
    )
    parser.add_argument(
        "--num-binary-covariates",
        type=int,
        default=DEFAULT_NUM_BIN_COV,
        help="Number of binary covariates to generate (default: 1)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting destination directory if it already exists",
    )

    return parser.parse_args(args)


def main(args: Optional[List[str]] = None) -> int:
    """Entry point for the command-line interface."""
    parsed = parse_args(args)
    print("=================================================================")
    print(" Synthetic Genomic Dataset Generator (Privacy-Aware GWAS)")
    print("=================================================================")
    try:
        summary = generate_dataset(
            output_dir=parsed.output,
            num_samples=parsed.samples,
            num_variants=parsed.variants,
            target_size_mb=parsed.size_mb,
            seed=parsed.seed,
            chunk_variants=parsed.chunk_variants,
            num_causal=parsed.num_causal,
            num_continuous_covariates=parsed.num_continuous_covariates,
            num_binary_covariates=parsed.num_binary_covariates,
            overwrite=parsed.overwrite,
        )

        mb_size = summary["genotype_bytes"] / 1_000_000.0
        print(f"[SUCCESS] Dataset successfully generated at: {summary['output_dir']}")
        print(f"  Samples (N):         {summary['num_samples']:,}")
        print(f"  Variants (M):        {summary['num_variants']:,}")
        print(f"  Genotype File:       {summary['genotype_bytes']:,} bytes ({mb_size:.2f} MB)")
        print(f"  Binary Phenotype:    {summary['cases']:,} cases, {summary['controls']:,} controls")
        print(f"  Planted Causal SNPs: {summary['num_causal']}")
        print(f"  Generation Time:     {summary['elapsed_seconds']:.2f} seconds")
        print("=================================================================")
        return 0
    except Exception as e:
        print(f"[ERROR] Dataset generation failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
