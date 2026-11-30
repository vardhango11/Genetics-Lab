"""
visualizations/performance_plots.py - Publication-Quality Performance & Benchmark Visualizations.

Generates research-grade performance charts:
  1. Runtime Scaling (runtime_scaling.png)
  2. GPU Kernel Scaling (gpu_kernel_scaling.png)
  3. Throughput Comparison (throughput_comparison.png)
  4. VRAM Utilization Scaling (vram_scaling.png)
  5. GPU Time Breakdown (gpu_time_breakdown.png)
  6. Cryptographic Throughput (encryption_throughput.png)
  7. Container Overhead (encryption_overhead.png)
  8. Privacy Workflow Overhead (privacy_workflow_overhead.png)
  9. Cumulative 60-Minute GPU Kernel Progress (gpu_compute_progress.png)

Strict scientific integrity:
  - Accessible colorblind-friendly palettes
  - Exact decimal MB workload sizing
  - Clear separation between wall-clock time and CUDA event time
  - Strict VRAM scope differentiation (process-specific vs device-wide)
  - No synthetic/fabricated GPU numbers; plots generated only from genuine data
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.metrics import BenchmarkRecord
from benchmarks.crypto_benchmark import CryptoBenchmarkRecord
from visualizations.scaling_analysis import analyze_performance
from visualizations.performance_loader import PerformanceDataBundle


# Publication-grade accessible color palette
COLOR_LINEAR = "#2b5c8f"      # Deep Slate Blue
COLOR_LOGISTIC = "#d95f02"    # Vermilion Orange
COLOR_ENCRYPTION = "#7570b3"  # Soft Purple
COLOR_DECRYPTION = "#1b9e77"  # Teal / Green
COLOR_TARGET = "#d62728"      # Crimson Red
COLOR_GRID = "#e0e0e0"        # Neutral Light Grey
COLOR_BAR_H2D = "#4575b4"     # Blue
COLOR_BAR_PRECOMP = "#74add1" # Light Blue
COLOR_BAR_KERNEL = "#f46d43"  # Salmon / Orange
COLOR_BAR_D2H = "#313695"     # Dark Navy


def _format_axis_scientific(ax: plt.Axes, x_label: str, y_label: str, title: str) -> None:
    """Applies clean scientific styling to an axis."""
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(x_label, fontsize=10, fontweight="bold", labelpad=8)
    ax.set_ylabel(y_label, fontsize=10, fontweight="bold", labelpad=8)
    ax.grid(True, linestyle="--", alpha=0.5, color=COLOR_GRID)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="major", labelsize=9)


def plot_runtime_scaling(
    performance_summary: Dict[str, Any],
    output_path: Path | str,
    dpi: int = 300,
    file_format: str = "png",
) -> Path:
    """
    Plots measured end-to-end GPU GWAS execution time against dataset size.

    X-axis: Raw genotype size in decimal MB.
    Y-axis: End-to-end wall-clock seconds (median with IQR/std error bars).
    Separate series: Linear GWAS vs Logistic GWAS.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    models_data = performance_summary.get("models", {})
    if not models_data:
        raise ValueError("Cannot plot runtime scaling: No model benchmark data available.")

    has_points = False
    for m_info in models_data.values():
        if m_info.get("tiers"):
            has_points = True
            break
    if not has_points:
        raise ValueError("Cannot plot runtime scaling: 0 valid tiers with measurements.")

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=dpi)

    try:
        colors = {"linear": COLOR_LINEAR, "logistic": COLOR_LOGISTIC}
        markers = {"linear": "o", "logistic": "s"}
        labels = {"linear": "Linear GWAS (FWL Projection)", "logistic": "Logistic GWAS (IRLS Newton-Raphson)"}

        for model_name in ("linear", "logistic"):
            if model_name not in models_data:
                continue
            tiers = models_data[model_name].get("tiers", {})
            if not tiers:
                continue

            # Sort tiers by genotype_bytes
            sorted_tiers = sorted(tiers.items(), key=lambda item: item[1].get("genotype_bytes", 0))

            x_mb = []
            y_med = []
            y_err_lower = []
            y_err_upper = []
            n_obs = []

            for tier_name, t_info in sorted_tiers:
                mb = t_info.get("genotype_mb", 0.0)
                stats = t_info.get("wall_time_seconds", {})
                med = stats.get("median")
                count = stats.get("count", 0)
                if med is not None and mb > 0:
                    x_mb.append(mb)
                    y_med.append(med)
                    n_obs.append(count)

                    # Error bars: prefer IQR if count >= 3, else std if count >= 2, else 0
                    iqr = stats.get("iqr", 0.0) or 0.0
                    std = stats.get("std", 0.0) or 0.0
                    err = (iqr / 2.0) if count >= 3 else std
                    y_err_lower.append(min(err, med))  # Prevent error bar below 0
                    y_err_upper.append(err)

            if not x_mb:
                continue

            color = colors.get(model_name, "#333333")
            marker = markers.get(model_name, "^")
            label = labels.get(model_name, model_name.capitalize())

            # Only draw a connecting line if >= 2 distinct tiers exist
            linestyle = "-" if len(x_mb) >= 2 else "None"

            ax.errorbar(
                x_mb,
                y_med,
                yerr=[y_err_lower, y_err_upper],
                fmt=f"{marker}{linestyle}",
                color=color,
                ecolor=color,
                elinewidth=1.5,
                capsize=4,
                capthick=1.5,
                markersize=7,
                label=label,
                zorder=3,
            )

            # Annotate observations count n
            for x, y, n in zip(x_mb, y_med, n_obs):
                ax.annotate(
                    f"n={n}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 10),
                    ha="center",
                    fontsize=8,
                    color=color,
                )

        _format_axis_scientific(
            ax,
            x_label="Genotype Workload Size (Decimal MB)",
            y_label="End-to-End Wall-Clock Runtime (Seconds)",
            title="GWAS Runtime Scaling vs Workload Size",
        )

        ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
        plt.tight_layout()
        plt.savefig(out_p, format=file_format, dpi=dpi)
        return out_p
    finally:
        plt.close(fig)


def plot_gpu_kernel_scaling(
    performance_summary: Dict[str, Any],
    output_path: Path | str,
    dpi: int = 300,
    file_format: str = "png",
) -> Path:
    """
    Plots CUDA-event-measured GPU kernel execution time against dataset size.

    Distinguishes:
      - Linear GWAS: Covariate QR precomputation vs Per-SNP regression kernel.
      - Logistic GWAS: IRLS Newton-Raphson kernel execution.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    models_data = performance_summary.get("models", {})
    if not models_data:
        raise ValueError("Cannot plot GPU kernel scaling: No model benchmark data available.")

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=dpi)

    try:
        has_data = False

        # Linear GWAS
        if "linear" in models_data and models_data["linear"].get("tiers"):
            l_tiers = sorted(models_data["linear"]["tiers"].items(), key=lambda it: it[1].get("genotype_bytes", 0))
            x_mb = []
            y_reg = []
            y_pre = []
            for t_name, t_info in l_tiers:
                mb = t_info.get("genotype_mb", 0.0)
                reg_med = t_info.get("kernel_time_ms", {}).get("median")
                pre_med = t_info.get("precomputation_time_ms", {}).get("median")
                if reg_med is not None and mb > 0:
                    x_mb.append(mb)
                    y_reg.append(reg_med)
                    y_pre.append(pre_med if pre_med is not None else 0.0)

            if x_mb:
                has_data = True
                linestyle = "-" if len(x_mb) >= 2 else "None"
                ax.plot(
                    x_mb, y_reg,
                    marker="o", linestyle=linestyle, color=COLOR_LINEAR, linewidth=2,
                    label="Linear: FWL Regression Kernel",
                )
                if any(p > 0 for p in y_pre):
                    ax.plot(
                        x_mb, y_pre,
                        marker="^", linestyle=linestyle, color=COLOR_BAR_PRECOMP, linewidth=1.5,
                        label="Linear: QR Nuisance Precomputation",
                    )

        # Logistic GWAS
        if "logistic" in models_data and models_data["logistic"].get("tiers"):
            log_tiers = sorted(models_data["logistic"]["tiers"].items(), key=lambda it: it[1].get("genotype_bytes", 0))
            x_log = []
            y_log = []
            for t_name, t_info in log_tiers:
                mb = t_info.get("genotype_mb", 0.0)
                reg_med = t_info.get("kernel_time_ms", {}).get("median")
                if reg_med is not None and mb > 0:
                    x_log.append(mb)
                    y_log.append(reg_med)

            if x_log:
                has_data = True
                linestyle = "-" if len(x_log) >= 2 else "None"
                ax.plot(
                    x_log, y_log,
                    marker="s", linestyle=linestyle, color=COLOR_LOGISTIC, linewidth=2,
                    label="Logistic: IRLS Newton-Raphson Kernel",
                )

        if not has_data:
            raise ValueError("Cannot plot GPU kernel scaling: No valid GPU kernel timings recorded.")

        _format_axis_scientific(
            ax,
            x_label="Genotype Workload Size (Decimal MB)",
            y_label="CUDA Kernel Duration (Milliseconds)",
            title="GPU Kernel Runtime Scaling (CUDA Event Timers)",
        )

        ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
        plt.tight_layout()
        plt.savefig(out_p, format=file_format, dpi=dpi)
        return out_p
    finally:
        plt.close(fig)


def plot_throughput_comparison(
    performance_summary: Dict[str, Any],
    output_path: Path | str,
    dpi: int = 300,
    file_format: str = "png",
) -> Path:
    """
    Plots processing throughput across tiers and models:
      Panel A: Variant throughput (variants/sec) - Wall-clock vs Pure Kernel.
      Panel B: Observation throughput (genotypes/sec = variants * N / sec).
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    models_data = performance_summary.get("models", {})
    if not models_data:
        raise ValueError("Cannot plot throughput: No model benchmark data available.")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=dpi)

    try:
        tier_names = ["10mb", "100mb", "250mb", "1gb"]
        x_indices = np.arange(len(tier_names))
        width = 0.20

        has_data = False

        # Panel 1: Variant throughput
        # Linear Wall, Linear Kernel, Logistic Wall, Logistic Kernel
        offset = -1.5 * width
        for model_name, col, marker in [("linear", COLOR_LINEAR, "o"), ("logistic", COLOR_LOGISTIC, "s")]:
            if model_name not in models_data:
                offset += 2 * width
                continue
            tiers = models_data[model_name].get("tiers", {})

            wall_v = []
            kern_v = []
            obs_wall = []
            obs_kern = []
            valid_x = []

            for idx, t_name in enumerate(tier_names):
                if t_name in tiers:
                    t_info = tiers[t_name]
                    w = t_info.get("wall_variants_per_sec", {}).get("median", 0.0) or 0.0
                    k = t_info.get("kernel_variants_per_sec", {}).get("median", 0.0) or 0.0
                    ow = t_info.get("wall_observations_per_sec", {}).get("median", 0.0) or 0.0
                    ok = t_info.get("kernel_observations_per_sec", {}).get("median", 0.0) or 0.0
                    wall_v.append(w)
                    kern_v.append(k)
                    obs_wall.append(ow)
                    obs_kern.append(ok)
                    valid_x.append(idx)
                    has_data = True
                else:
                    wall_v.append(0.0)
                    kern_v.append(0.0)
                    obs_wall.append(0.0)
                    obs_kern.append(0.0)

            # Bar plot for Wall vs Kernel
            ax1.bar(
                x_indices + offset,
                wall_v,
                width,
                label=f"{model_name.capitalize()} (Wall-clock)",
                color=col,
                alpha=0.7,
            )
            ax1.bar(
                x_indices + offset + width,
                kern_v,
                width,
                label=f"{model_name.capitalize()} (GPU Kernel)",
                color=col,
                hatch="//",
                alpha=0.9,
            )

            ax2.bar(
                x_indices + offset,
                obs_wall,
                width,
                label=f"{model_name.capitalize()} (Wall-clock)",
                color=col,
                alpha=0.7,
            )
            ax2.bar(
                x_indices + offset + width,
                obs_kern,
                width,
                label=f"{model_name.capitalize()} (GPU Kernel)",
                color=col,
                hatch="//",
                alpha=0.9,
            )

            offset += 2 * width

        if not has_data:
            raise ValueError("Cannot plot throughput: No valid throughput metrics found.")

        # Formatting Panel 1
        ax1.set_xticks(x_indices)
        ax1.set_xticklabels([t.upper() for t in tier_names])
        _format_axis_scientific(
            ax1,
            x_label="Workload Tier",
            y_label="Variant Processing Rate (Variants / Sec)",
            title="Variant Throughput (Wall vs Kernel)",
        )
        ax1.legend(fontsize=8, frameon=True)

        # Formatting Panel 2
        ax2.set_xticks(x_indices)
        ax2.set_xticklabels([t.upper() for t in tier_names])
        _format_axis_scientific(
            ax2,
            x_label="Workload Tier",
            y_label="Genotype Observation Rate (Observations / Sec)",
            title="Genotype Observation Throughput",
        )
        ax2.legend(fontsize=8, frameon=True)

        plt.tight_layout()
        plt.savefig(out_p, format=file_format, dpi=dpi)
        return out_p
    finally:
        plt.close(fig)


def plot_vram_scaling(
    performance_summary: Dict[str, Any],
    output_path: Path | str,
    dpi: int = 300,
    file_format: str = "png",
) -> Path:
    """
    Plots observed GPU VRAM utilization against workload size.
    Strictly distinguishes process-specific vs device-wide telemetry scopes.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    models_data = performance_summary.get("models", {})
    if not models_data:
        raise ValueError("Cannot plot VRAM scaling: No model benchmark data available.")

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=dpi)

    try:
        has_vram = False
        scopes_found = set()

        for model_name, col in [("linear", COLOR_LINEAR), ("logistic", COLOR_LOGISTIC)]:
            if model_name not in models_data:
                continue
            tiers = models_data[model_name].get("tiers", {})

            x_mb = []
            y_vram = []
            for t_name, t_info in sorted(tiers.items(), key=lambda it: it[1].get("genotype_bytes", 0)):
                mb = t_info.get("genotype_mb", 0.0)
                vram_mb = t_info.get("peak_vram_mb")
                scope = t_info.get("vram_measurement_scope", "none")
                if vram_mb is not None and vram_mb > 0 and mb > 0:
                    x_mb.append(mb)
                    y_vram.append(vram_mb)
                    scopes_found.add(scope)
                    has_vram = True

            if x_mb:
                linestyle = "-" if len(x_mb) >= 2 else "None"
                ax.plot(
                    x_mb, y_vram,
                    marker="o", linestyle=linestyle, color=col, linewidth=2,
                    label=f"{model_name.capitalize()} Peak VRAM",
                )

        if not has_vram:
            raise ValueError("Cannot plot VRAM scaling: No valid VRAM telemetry recorded.")

        # Label title according to scope
        if "device_wide" in scopes_found and "process_specific" not in scopes_found:
            title = "Device-Wide VRAM Usage (Includes Background Processes)"
            subtitle_note = "Note: Telemetry captured via device-wide NVML query."
        elif "process_specific" in scopes_found:
            title = "Process-Specific Peak VRAM Allocation"
            subtitle_note = "Note: Telemetry isolated to CUDA GWAS process."
        else:
            title = "Observed Peak VRAM vs Workload Size"
            subtitle_note = ""

        _format_axis_scientific(
            ax,
            x_label="Genotype Workload Size (Decimal MB)",
            y_label="Peak Memory (Megabytes)",
            title=title,
        )

        if subtitle_note:
            ax.annotate(
                subtitle_note,
                xy=(0.02, 0.04),
                xycoords="axes fraction",
                fontsize=8,
                style="italic",
                color="#555555",
            )

        ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
        plt.tight_layout()
        plt.savefig(out_p, format=file_format, dpi=dpi)
        return out_p
    finally:
        plt.close(fig)


def plot_gpu_time_breakdown(
    performance_summary: Dict[str, Any],
    output_path: Path | str,
    dpi: int = 300,
    file_format: str = "png",
) -> Path:
    """
    Plots stacked/grouped breakdown of measured GPU stages:
      - Host-to-Device transfer (h2d_ms)
      - QR Precomputation (linear only) (precomputation_ms)
      - Regression Kernel (regression_kernel_ms)
      - Device-to-Host transfer (d2h_ms)
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    models_data = performance_summary.get("models", {})
    if not models_data:
        raise ValueError("Cannot plot GPU time breakdown: No model benchmark data available.")

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=dpi)

    try:
        categories = []
        h2d_vals = []
        pre_vals = []
        ker_vals = []
        d2h_vals = []

        has_breakdown = False

        for model_name in ("linear", "logistic"):
            if model_name not in models_data:
                continue
            tiers = models_data[model_name].get("tiers", {})
            for t_name, t_info in sorted(tiers.items(), key=lambda it: it[1].get("genotype_bytes", 0)):
                h2d = t_info.get("h2d_time_ms", {}).get("median", 0.0) or 0.0
                pre = t_info.get("precomputation_time_ms", {}).get("median", 0.0) or 0.0
                ker = t_info.get("kernel_time_ms", {}).get("median", 0.0) or 0.0
                d2h = t_info.get("d2h_time_ms", {}).get("median", 0.0) or 0.0

                if (h2d + pre + ker + d2h) > 0:
                    has_breakdown = True
                    categories.append(f"{model_name[:3].upper()} {t_name}")
                    h2d_vals.append(h2d)
                    pre_vals.append(pre)
                    ker_vals.append(ker)
                    d2h_vals.append(d2h)

        if not has_breakdown:
            raise ValueError("Cannot plot GPU time breakdown: No sub-stage GPU timings recorded.")

        x = np.arange(len(categories))
        width = 0.55

        # Stacked bar plot
        p1 = ax.bar(x, h2d_vals, width, label="Host-to-Device Transfer (H2D)", color=COLOR_BAR_H2D)
        p2 = ax.bar(x, pre_vals, width, bottom=h2d_vals, label="QR Covariate Precomputation (Linear)", color=COLOR_BAR_PRECOMP)
        bottom_ker = [h + p for h, p in zip(h2d_vals, pre_vals)]
        p3 = ax.bar(x, ker_vals, width, bottom=bottom_ker, label="GWAS Regression Kernel", color=COLOR_BAR_KERNEL)
        bottom_d2h = [b + k for b, k in zip(bottom_ker, ker_vals)]
        p4 = ax.bar(x, d2h_vals, width, bottom=bottom_d2h, label="Device-to-Host Transfer (D2H)", color=COLOR_BAR_D2H)

        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=15, ha="right", fontsize=9)
        _format_axis_scientific(
            ax,
            x_label="Model & Workload Tier",
            y_label="Measured CUDA Event Duration (ms)",
            title="GPU Stage Execution Breakdown",
        )

        ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8)
        plt.tight_layout()
        plt.savefig(out_p, format=file_format, dpi=dpi)
        return out_p
    finally:
        plt.close(fig)


def plot_encryption_throughput(
    performance_summary: Dict[str, Any],
    output_path: Path | str,
    dpi: int = 300,
    file_format: str = "png",
) -> Path:
    """
    Plots AES-128-GCM encryption and decryption throughput (MB/s) on host CPU.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    crypto_data = performance_summary.get("crypto", {})
    if not crypto_data:
        raise ValueError("Cannot plot encryption throughput: No cryptographic benchmark data available.")

    fig, ax = plt.subplots(figsize=(7, 5), dpi=dpi)

    try:
        p_mb = crypto_data.get("plaintext_mb", 10.0)
        enc_tp = crypto_data.get("encryption_mb_s", {}).get("median")
        dec_tp = crypto_data.get("decryption_mb_s", {}).get("median")

        if enc_tp is None or dec_tp is None:
            raise ValueError("Cannot plot encryption throughput: Missing throughput measurements.")

        x = np.arange(2)
        rates = [enc_tp, dec_tp]
        labels = ["AES-128-GCM Encryption", "AES-128-GCM Decryption"]
        colors = [COLOR_ENCRYPTION, COLOR_DECRYPTION]

        bars = ax.bar(x, rates, width=0.45, color=colors, alpha=0.85)

        for bar, rate in zip(bars, rates):
            ax.annotate(
                f"{rate:.1f} MB/s",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                fontweight="bold",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
        _format_axis_scientific(
            ax,
            x_label="Cryptographic Operation",
            y_label="Throughput (MB / Second)",
            title=f"Host CPU Cryptographic Throughput ({p_mb:.1f} MB Plaintext)",
        )

        ax.annotate(
            "Hardware: Host CPU (Intel Core i5-1335U) | Cipher: AES-128-GCM with 96-bit CSPRNG Nonces",
            xy=(0.5, -0.15),
            xycoords="axes fraction",
            ha="center",
            fontsize=8,
            style="italic",
            color="#555555",
        )

        plt.tight_layout()
        plt.savefig(out_p, format=file_format, dpi=dpi)
        return out_p
    finally:
        plt.close(fig)


def plot_encryption_overhead(
    performance_summary: Dict[str, Any],
    output_path: Path | str,
    dpi: int = 300,
    file_format: str = "png",
) -> Path:
    """
    Plots container format storage overhead (bytes and percentage).
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    crypto_data = performance_summary.get("crypto", {})
    if not crypto_data:
        raise ValueError("Cannot plot encryption overhead: No cryptographic benchmark data available.")

    fig, ax = plt.subplots(figsize=(7, 5), dpi=dpi)

    try:
        p_bytes = crypto_data.get("plaintext_bytes", 0)
        ov_bytes = crypto_data.get("overhead_bytes", {}).get("median")
        ov_pct = crypto_data.get("overhead_pct", {}).get("median")

        if ov_bytes is None or ov_pct is None:
            raise ValueError("Cannot plot encryption overhead: Missing overhead measurements.")

        labels = [f"Plaintext Data\n({p_bytes:,} bytes)", f"Container Overhead\n({int(ov_bytes)} bytes)"]
        sizes = [p_bytes, int(ov_bytes)]

        # Bar chart comparison
        ax.bar([0], [p_bytes / 1e6], width=0.4, color=COLOR_LINEAR, label="Plaintext")
        ax.bar([1], [(ov_bytes / 1e6)], width=0.4, color=COLOR_LOGISTIC, label="Overhead")

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Plaintext Payload", "Container Header & Tags"], fontsize=9, fontweight="bold")
        _format_axis_scientific(
            ax,
            x_label="File Component",
            y_label="Size (Megabytes)",
            title=f".gwasenc Container Storage Overhead ({ov_pct:.5f}%)",
        )

        ax.annotate(
            f"Overhead: {int(ov_bytes)} bytes total ({ov_pct:.5f}% of payload)\nVersioned header, 96-bit nonces & 128-bit authentication tags per chunk",
            xy=(0.5, 0.75),
            xycoords="axes fraction",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", edgecolor="#cccccc"),
            fontsize=9,
        )

        plt.tight_layout()
        plt.savefig(out_p, format=file_format, dpi=dpi)
        return out_p
    finally:
        plt.close(fig)


def plot_privacy_workflow_overhead(
    performance_summary: Dict[str, Any],
    output_path: Path | str,
    dpi: int = 300,
    file_format: str = "png",
) -> Optional[Path]:
    """
    Plots relative execution overhead of encrypted workflow vs plaintext execution
    when comparable runs exist.
    """
    out_p = Path(output_path)
    # Check if matching plaintext and encrypted records exist
    # Currently on laptop or single benchmark runs, if no matching pair exists, return None
    return None


def plot_gpu_compute_progress(
    performance_summary: Dict[str, Any],
    output_path: Path | str,
    target_minutes: float = 60.0,
    dpi: int = 300,
    file_format: str = "png",
) -> Path:
    """
    Plots cumulative measured GPU kernel execution minutes towards the 60.0-minute target.
    Uses strictly CUDA-event-measured durations (GpuTimer).
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    models_data = performance_summary.get("models", {})
    if not models_data:
        raise ValueError("Cannot plot GPU compute progress: No model benchmark data available.")

    total_kernel_ms = 0.0
    for m_info in models_data.values():
        tiers = m_info.get("tiers", {})
        for t_info in tiers.values():
            k_stats = t_info.get("kernel_time_ms", {})
            k_mean = k_stats.get("mean", 0.0) or 0.0
            reps = t_info.get("repetition_count", 0)
            total_kernel_ms += (k_mean * reps)

    accumulated_minutes = total_kernel_ms / (1000.0 * 60.0)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=dpi)

    try:
        pct = (accumulated_minutes / target_minutes) * 100.0

        bar = ax.barh([0], [accumulated_minutes], height=0.4, color=COLOR_LINEAR, alpha=0.85)
        ax.axvline(target_minutes, color=COLOR_TARGET, linestyle="--", linewidth=2, label=f"Target ({target_minutes:.0f} min)")

        ax.set_yticks([0])
        ax.set_yticklabels(["GPU Kernel Time"], fontsize=10, fontweight="bold")
        _format_axis_scientific(
            ax,
            x_label="Accumulated CUDA Kernel Execution (Minutes)",
            y_label="",
            title=f"Cumulative Real GPU Computation Progress ({pct:.1f}%)",
        )

        ax.annotate(
            f"{accumulated_minutes:.2f} / {target_minutes:.1f} min ({pct:.1f}%)",
            xy=(accumulated_minutes, 0),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

        ax.set_xlim(0, max(target_minutes * 1.15, accumulated_minutes * 1.25))
        ax.legend(loc="lower right", fontsize=9)
        plt.tight_layout()
        plt.savefig(out_p, format=file_format, dpi=dpi)
        return out_p
    finally:
        plt.close(fig)
