"""
visualizations/scaling_analysis.py - Performance Statistical Aggregation & Scaling Analysis.

Calculates:
  1. Parametric & non-parametric repetition statistics (mean, median, std, min, max, IQR)
  2. Four-tier scaling ratios against baseline (10 MB)
  3. Variant and observation throughput rates (wall-clock vs GPU-kernel)
  4. Memory footprint scaling across workload sizes
  5. Cryptographic throughput and container overhead summaries
  6. Structured CSV & JSON reporting (performance_summary.csv, performance_summary.json)
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from benchmarks.metrics import BenchmarkRecord, DATASET_TIERS
from benchmarks.crypto_benchmark import CryptoBenchmarkRecord
from visualizations.performance_loader import PerformanceDataBundle


def compute_series_statistics(values: Sequence[float]) -> Dict[str, Optional[float]]:
    """
    Computes summary statistics for a numeric series.
    Handles n=0 (all None), n=1 (std=0, iqr=0), and n>=2 (unbiased sample std, IQR).
    """
    valid = [float(v) for v in values if v is not None and math.isfinite(v)]
    n = len(valid)
    if n == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "iqr": None,
        }

    s_sorted = sorted(valid)
    mean_val = float(np.mean(valid))
    median_val = float(np.median(valid))

    if n > 1:
        # Sample standard deviation with Bessel's correction (ddof=1)
        std_val = float(np.std(valid, ddof=1))
        q75, q25 = np.percentile(valid, [75, 25])
        iqr_val = float(q75 - q25)
    else:
        std_val = 0.0
        iqr_val = 0.0

    return {
        "count": n,
        "mean": mean_val,
        "median": median_val,
        "std": std_val,
        "min": s_sorted[0],
        "max": s_sorted[-1],
        "iqr": iqr_val,
    }


def analyze_performance(bundle: PerformanceDataBundle) -> Dict[str, Any]:
    """
    Aggregates performance measurements from a PerformanceDataBundle.

    Returns:
        Structured dictionary with model/tier summaries, scaling ratios, crypto statistics,
        and provenance metadata.
    """
    summary: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "VALIDATED_GPU_DATA" if bundle.has_gpu_data else "GPU_RESULTS_PENDING",
        "total_benchmark_records": len(bundle.all_benchmark_records),
        "validated_benchmark_records": len(bundle.validated_benchmark_records),
        "unvalidated_benchmark_records": len(bundle.unvalidated_benchmark_records),
        "failed_benchmark_records": len(bundle.failed_benchmark_records),
        "warmup_benchmark_records": len(bundle.warmup_benchmark_records),
        "crypto_benchmark_records": len(bundle.valid_crypto_records),
        "exclusion_counts": dict(bundle.exclusion_counts),
        "source_files": [str(p) for p in bundle.source_files],
        "warnings": list(bundle.warnings),
        "models": {},
        "crypto": {},
    }

    # If no GPU benchmark records, document pending status
    if not bundle.has_gpu_data and not bundle.unvalidated_benchmark_records:
        summary["warnings"].append(
            "No validated GPU benchmark records found. All GPU performance metrics remain PENDING hardware execution."
        )

    # Group validated benchmark records by model -> tier
    # (If validated_records is empty but unvalidated exist and requested, caller handles partitioning)
    target_records = bundle.validated_benchmark_records

    # Grouping key: (model, dataset_tier)
    grouped: Dict[str, Dict[str, List[BenchmarkRecord]]] = {}
    for r in target_records:
        model = r.model.lower()
        tier = r.dataset_tier.lower()
        if model not in grouped:
            grouped[model] = {}
        if tier not in grouped[model]:
            grouped[model][tier] = []
        grouped[model][tier].append(r)

    # Process each model
    for model, tiers_dict in grouped.items():
        summary["models"][model] = {
            "tiers": {},
            "scaling_vs_10mb": {},
        }

        # Find 10mb baseline if present
        baseline_rec_list = tiers_dict.get("10mb")
        baseline_wall_median: Optional[float] = None
        baseline_kernel_median: Optional[float] = None
        baseline_genotype_bytes: Optional[int] = None

        if baseline_rec_list:
            b_walls = [r.total_wall_ms / 1000.0 for r in baseline_rec_list]
            b_kernels = [r.gpu_regression_ms for r in baseline_rec_list if r.gpu_regression_ms is not None]
            b_stats = compute_series_statistics(b_walls)
            baseline_wall_median = b_stats["median"]
            if b_kernels:
                baseline_kernel_median = compute_series_statistics(b_kernels)["median"]
            baseline_genotype_bytes = baseline_rec_list[0].genotype_bytes

        # Aggregate tier statistics
        for tier, recs in sorted(tiers_dict.items()):
            wall_secs = [r.total_wall_ms / 1000.0 for r in recs]
            kernel_ms = [r.gpu_regression_ms for r in recs if r.gpu_regression_ms is not None]
            precomp_ms = [r.gpu_precomputation_ms for r in recs if r.gpu_precomputation_ms is not None]
            h2d_ms = [r.h2d_ms for r in recs if r.h2d_ms is not None]
            d2h_ms = [r.d2h_ms for r in recs if r.d2h_ms is not None]
            v_wall = [r.variants_per_sec_wall for r in recs if r.variants_per_sec_wall > 0]
            v_kernel = [r.variants_per_sec_kernel for r in recs if r.variants_per_sec_kernel is not None and r.variants_per_sec_kernel > 0]
            obs_wall = [r.observations_per_sec_wall for r in recs if r.observations_per_sec_wall > 0]
            obs_kernel = [r.observations_per_sec_kernel for r in recs if r.observations_per_sec_kernel is not None and r.observations_per_sec_kernel > 0]

            vram_peaks = [r.observed_peak_vram_bytes for r in recs if r.observed_peak_vram_bytes is not None]
            vram_scope = recs[0].vram_measurement_scope if recs else "none"

            tier_info: Dict[str, Any] = {
                "repetition_count": len(recs),
                "sample_count": recs[0].sample_count,
                "analyzed_variants": recs[0].analyzed_variants,
                "genotype_bytes": recs[0].genotype_bytes,
                "genotype_mb": recs[0].genotype_bytes / 1e6,
                "gpu_name": recs[0].gpu_name,
                "cuda_runtime_version": recs[0].cuda_runtime_version,
                "validation_status": recs[0].validation_status,
                "wall_time_seconds": compute_series_statistics(wall_secs),
                "kernel_time_ms": compute_series_statistics(kernel_ms),
                "precomputation_time_ms": compute_series_statistics(precomp_ms),
                "h2d_time_ms": compute_series_statistics(h2d_ms),
                "d2h_time_ms": compute_series_statistics(d2h_ms),
                "wall_variants_per_sec": compute_series_statistics(v_wall),
                "kernel_variants_per_sec": compute_series_statistics(v_kernel),
                "wall_observations_per_sec": compute_series_statistics(obs_wall),
                "kernel_observations_per_sec": compute_series_statistics(obs_kernel),
                "peak_vram_bytes": max(vram_peaks) if vram_peaks else None,
                "peak_vram_mb": (max(vram_peaks) / 1e6) if vram_peaks else None,
                "vram_measurement_scope": vram_scope,
            }
            summary["models"][model]["tiers"][tier] = tier_info

            # Compute relative scaling against 10 MB baseline
            if (
                baseline_wall_median is not None
                and baseline_wall_median > 0
                and baseline_genotype_bytes is not None
                and baseline_genotype_bytes > 0
            ):
                current_wall_median = tier_info["wall_time_seconds"]["median"]
                current_kernel_median = tier_info["kernel_time_ms"]["median"]
                current_bytes = recs[0].genotype_bytes

                workload_ratio = current_bytes / float(baseline_genotype_bytes)
                wall_ratio = (current_wall_median / baseline_wall_median) if current_wall_median is not None else None
                kernel_ratio = (
                    (current_kernel_median / baseline_kernel_median)
                    if (current_kernel_median is not None and baseline_kernel_median is not None and baseline_kernel_median > 0)
                    else None
                )
                scaling_efficiency = (
                    (workload_ratio / wall_ratio)
                    if (wall_ratio is not None and wall_ratio > 0)
                    else None
                )

                summary["models"][model]["scaling_vs_10mb"][tier] = {
                    "workload_ratio": workload_ratio,
                    "wall_time_ratio": wall_ratio,
                    "kernel_time_ratio": kernel_ratio,
                    "scaling_efficiency": scaling_efficiency,
                }

    # Aggregate cryptographic records
    if bundle.valid_crypto_records:
        enc_ms = [r.encryption_wall_ms for r in bundle.valid_crypto_records]
        dec_ms = [r.decryption_wall_ms for r in bundle.valid_crypto_records]
        enc_throughput = [r.encryption_mb_s for r in bundle.valid_crypto_records]
        dec_throughput = [r.decryption_mb_s for r in bundle.valid_crypto_records]
        overhead_bytes = [r.overhead_bytes for r in bundle.valid_crypto_records]
        overhead_pct = [r.overhead_pct for r in bundle.valid_crypto_records]
        p_bytes = bundle.valid_crypto_records[0].plaintext_bytes

        summary["crypto"] = {
            "repetition_count": len(bundle.valid_crypto_records),
            "plaintext_bytes": p_bytes,
            "plaintext_mb": p_bytes / 1e6,
            "chunk_size": bundle.valid_crypto_records[0].chunk_size,
            "all_sha256_verified": all(r.sha256_verified for r in bundle.valid_crypto_records),
            "encryption_time_ms": compute_series_statistics(enc_ms),
            "decryption_time_ms": compute_series_statistics(dec_ms),
            "encryption_mb_s": compute_series_statistics(enc_throughput),
            "decryption_mb_s": compute_series_statistics(dec_throughput),
            "overhead_bytes": compute_series_statistics(overhead_bytes),
            "overhead_pct": compute_series_statistics(overhead_pct),
        }

    return summary


def export_performance_summary_json(summary_data: Dict[str, Any], output_path: Path | str) -> Path:
    """
    Serializes performance summary dictionary to JSON.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    return out_p


def export_performance_summary_csv(summary_data: Dict[str, Any], output_path: Path | str) -> Path:
    """
    Serializes flattened model and tier summary metrics to tabular CSV.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "model",
        "dataset_tier",
        "sample_count",
        "analyzed_variants",
        "genotype_bytes",
        "genotype_mb",
        "repetition_count",
        "wall_time_median_s",
        "wall_time_mean_s",
        "wall_time_std_s",
        "wall_time_iqr_s",
        "kernel_time_median_ms",
        "kernel_time_mean_ms",
        "kernel_time_std_ms",
        "wall_variants_per_sec_median",
        "kernel_variants_per_sec_median",
        "peak_vram_mb",
        "vram_scope",
        "workload_ratio_vs_10mb",
        "wall_ratio_vs_10mb",
        "scaling_efficiency_vs_10mb",
        "validation_status",
    ]

    rows: List[Dict[str, Any]] = []
    models = summary_data.get("models", {})

    for model_name, m_data in models.items():
        tiers = m_data.get("tiers", {})
        scaling = m_data.get("scaling_vs_10mb", {})

        for tier_name, t_info in tiers.items():
            sc_info = scaling.get(tier_name, {})
            row = {
                "model": model_name,
                "dataset_tier": tier_name,
                "sample_count": t_info.get("sample_count", 0),
                "analyzed_variants": t_info.get("analyzed_variants", 0),
                "genotype_bytes": t_info.get("genotype_bytes", 0),
                "genotype_mb": f"{t_info.get('genotype_mb', 0.0):.2f}",
                "repetition_count": t_info.get("repetition_count", 0),
                "wall_time_median_s": f"{t_info['wall_time_seconds']['median']:.4f}" if t_info["wall_time_seconds"]["median"] is not None else "",
                "wall_time_mean_s": f"{t_info['wall_time_seconds']['mean']:.4f}" if t_info["wall_time_seconds"]["mean"] is not None else "",
                "wall_time_std_s": f"{t_info['wall_time_seconds']['std']:.4f}" if t_info["wall_time_seconds"]["std"] is not None else "",
                "wall_time_iqr_s": f"{t_info['wall_time_seconds']['iqr']:.4f}" if t_info["wall_time_seconds"]["iqr"] is not None else "",
                "kernel_time_median_ms": f"{t_info['kernel_time_ms']['median']:.2f}" if t_info["kernel_time_ms"]["median"] is not None else "",
                "kernel_time_mean_ms": f"{t_info['kernel_time_ms']['mean']:.2f}" if t_info["kernel_time_ms"]["mean"] is not None else "",
                "kernel_time_std_ms": f"{t_info['kernel_time_ms']['std']:.2f}" if t_info["kernel_time_ms"]["std"] is not None else "",
                "wall_variants_per_sec_median": f"{t_info['wall_variants_per_sec']['median']:.1f}" if t_info["wall_variants_per_sec"]["median"] is not None else "",
                "kernel_variants_per_sec_median": f"{t_info['kernel_variants_per_sec']['median']:.1f}" if t_info["kernel_variants_per_sec"]["median"] is not None else "",
                "peak_vram_mb": f"{t_info['peak_vram_mb']:.2f}" if t_info.get("peak_vram_mb") is not None else "",
                "vram_scope": t_info.get("vram_measurement_scope", "none"),
                "workload_ratio_vs_10mb": f"{sc_info.get('workload_ratio', 0.0):.2f}" if sc_info.get("workload_ratio") is not None else "",
                "wall_ratio_vs_10mb": f"{sc_info.get('wall_time_ratio', 0.0):.2f}" if sc_info.get("wall_time_ratio") is not None else "",
                "scaling_efficiency_vs_10mb": f"{sc_info.get('scaling_efficiency', 0.0):.2f}" if sc_info.get("scaling_efficiency") is not None else "",
                "validation_status": t_info.get("validation_status", "UNVALIDATED"),
            }
            rows.append(row)

    with open(out_p, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return out_p
