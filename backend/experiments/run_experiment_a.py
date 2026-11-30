"""
experiments/run_experiment_a.py - Experiment A: Scaling Sample Count (Cohort Size N)
Tests N = [4096, 8192, 16384] with fixed variants M = 122,070.
"""

import csv
import json
import os
import subprocess
import time
from pathlib import Path
import numpy as np

from data.gen_dataset import generate_dataset
from data.preprocess import run_preprocessing_pipeline
from validation.gpu_concordance import run_concordance_validation

CONFIGS = [
    {"id": "A1", "samples": 4096, "variants": 122070, "seed": 4201},
    {"id": "A2", "samples": 8192, "variants": 122070, "seed": 4202},
    {"id": "A3", "samples": 16384, "variants": 122070, "seed": 4203},
]

def main():
    root_ds = Path("datasets/experiments/exp_a_samples")
    root_res = Path("results/experiments/exp_a_samples")
    root_ds.mkdir(parents=True, exist_ok=True)
    root_res.mkdir(parents=True, exist_ok=True)

    metrics_list = []

    for cfg in CONFIGS:
        exp_id = cfg["id"]
        N = cfg["samples"]
        M = cfg["variants"]
        seed = cfg["seed"]

        print(f"\n=======================================================")
        print(f" EXPERIMENT {exp_id}: Samples N={N:,}, Variants M={M:,}")
        print(f"=======================================================")

        ds_dir = root_ds / f"{exp_id.lower()}_n{N}_m{M}"
        pre_dir = root_ds / f"{exp_id.lower()}_n{N}_m{M}_preprocessed"
        out_lin = root_res / f"{exp_id.lower()}_linear_results.csv"
        out_log = root_res / f"{exp_id.lower()}_logistic_results.csv"
        metrics_lin_path = root_res / f"{exp_id.lower()}_linear_metrics.json"
        metrics_log_path = root_res / f"{exp_id.lower()}_logistic_metrics.json"

        # 1. Dataset Generation
        print(f"[{exp_id}] Generating synthetic dataset (N={N}, M={M})...")
        t0_gen = time.perf_counter()
        gen_meta = generate_dataset(
            output_dir=ds_dir,
            num_samples=N,
            num_variants=M,
            seed=seed,
            chunk_variants=2000,
            overwrite=True
        )
        gen_wall_s = time.perf_counter() - t0_gen
        print(f"[{exp_id}] Dataset generated in {gen_wall_s:.2f} s ({gen_meta['genotype_bytes']:,} bytes)")

        # 2. Preprocessing
        print(f"[{exp_id}] Preprocessing dataset...")
        t0_pre = time.perf_counter()
        pre_meta = run_preprocessing_pipeline(
            input_dir=ds_dir,
            output_dir=pre_dir,
            chunk_variants=2000,
            overwrite=True
        )
        pre_wall_s = time.perf_counter() - t0_pre
        print(f"[{exp_id}] Preprocessed in {pre_wall_s:.2f} s (Retained: {pre_meta['retained_variants']:,} SNPs)")

        # 3. Linear GWAS
        print(f"[{exp_id}] Executing CUDA Linear GWAS...")
        cmd_lin = [
            "cuda/build_lab/bin/linear_gwas",
            "--dataset", str(ds_dir),
            "--preprocessed", str(pre_dir),
            "--output", str(out_lin),
            "--chunk-size", "512",
            "--metrics-json", str(metrics_lin_path),
        ]
        t0_lin = time.perf_counter()
        p_lin = subprocess.run(cmd_lin, capture_output=True, text=True, check=True)
        lin_wall_s = time.perf_counter() - t0_lin

        with open(metrics_lin_path) as f:
            m_lin = json.load(f)
        print(f"[{exp_id}] Linear GWAS Complete: Wall={lin_wall_s:.2f}s, Kernel={m_lin['regression_kernel_gpu_ms']:.2f}ms")

        # 4. Logistic GWAS
        print(f"[{exp_id}] Executing CUDA Logistic GWAS...")
        cmd_log = [
            "cuda/build_lab/bin/logistic_gwas",
            "--dataset", str(ds_dir),
            "--preprocessed", str(pre_dir),
            "--output", str(out_log),
            "--chunk-size", "512",
            "--metrics-json", str(metrics_log_path),
        ]
        t0_log = time.perf_counter()
        p_log = subprocess.run(cmd_log, capture_output=True, text=True, check=True)
        log_wall_s = time.perf_counter() - t0_log

        with open(metrics_log_path) as f:
            m_log = json.load(f)
        print(f"[{exp_id}] Logistic GWAS Complete: Wall={log_wall_s:.2f}s, Kernel={m_log['regression_kernel_gpu_ms']:.2f}ms")

        # 5. Statistical Validation on sampled variants
        print(f"[{exp_id}] Running Statistical Concordance Validation (vs statsmodels reference)...")
        val_csv = root_res / f"{exp_id.lower()}_validation.csv"
        val_passed = run_concordance_validation(
            dataset_dir=ds_dir,
            preprocessed_dir=pre_dir,
            linear_results_path=out_lin,
            logistic_results_path=out_log,
            output_csv_path=val_csv,
            num_noncausal=10,
            seed=42,
        )
        print(f"[{exp_id}] Concordance Validation: {'PASSED (100%)' if val_passed else 'FAILED'}")

        # Collect record
        record = {
            "experiment_id": exp_id,
            "samples": N,
            "variants": M,
            "genotype_bytes": gen_meta["genotype_bytes"],
            "gen_time_s": gen_wall_s,
            "pre_time_s": pre_wall_s,
            "linear_wall_s": lin_wall_s,
            "linear_kernel_ms": m_lin["regression_kernel_gpu_ms"],
            "linear_scan_ms": (m_lin.get("precomputation_gpu_ms", 0) or 0) + m_lin["h2d_gpu_ms"] + m_lin["regression_kernel_gpu_ms"] + m_lin["d2h_gpu_ms"],
            "linear_tp_v_s": M / lin_wall_s,
            "linear_tp_kernel_v_s": M / (m_lin["regression_kernel_gpu_ms"] / 1000.0),
            "logistic_wall_s": log_wall_s,
            "logistic_kernel_ms": m_log["regression_kernel_gpu_ms"],
            "logistic_scan_ms": m_log["h2d_gpu_ms"] + m_log["regression_kernel_gpu_ms"] + m_log["d2h_gpu_ms"],
            "logistic_tp_v_s": M / log_wall_s,
            "logistic_tp_kernel_v_s": M / (m_log["regression_kernel_gpu_ms"] / 1000.0),
            "linear_ok": m_lin["successful_variants"],
            "logistic_ok": m_log["successful_variants"],
            "validation_passed": val_passed,
        }
        metrics_list.append(record)

    # Save summary CSV & JSON
    out_summary_json = root_res / "sample_scaling_summary.json"
    out_summary_csv = root_res / "sample_scaling_summary.csv"

    with open(out_summary_json, "w") as f:
        json.dump(metrics_list, f, indent=2)

    with open(out_summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics_list[0].keys()))
        writer.writeheader()
        writer.writerows(metrics_list)

    print("\n=======================================================")
    print(f" EXPERIMENT A COMPLETE. Summaries saved to:")
    print(f"   {out_summary_json}")
    print(f"   {out_summary_csv}")
    print("=======================================================")

if __name__ == "__main__":
    main()
