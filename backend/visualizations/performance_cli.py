"""
visualizations/performance_cli.py - Master CLI for GWAS Performance Visualizations & Scaling Analysis.

Generates:
  1. Performance summaries (performance_summary.csv, performance_summary.json)
  2. Runtime scaling plots (runtime_scaling.png)
  3. GPU kernel execution scaling plots (gpu_kernel_scaling.png)
  4. Variant and observation throughput comparison (throughput_comparison.png)
  5. VRAM utilization scaling plots (vram_scaling.png)
  6. GPU time stage breakdown (gpu_time_breakdown.png)
  7. Host CPU AES-128-GCM throughput and container overhead plots (encryption_throughput.png, encryption_overhead.png)
  8. Cryptographic figure manifest with SHA-256 provenance (performance_figures_manifest.json)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from visualizations.performance_loader import load_performance_data
from visualizations.scaling_analysis import (
    analyze_performance,
    export_performance_summary_csv,
    export_performance_summary_json,
)
from visualizations.performance_plots import (
    plot_encryption_overhead,
    plot_encryption_throughput,
    plot_gpu_compute_progress,
    plot_gpu_kernel_scaling,
    plot_gpu_time_breakdown,
    plot_runtime_scaling,
    plot_throughput_comparison,
    plot_vram_scaling,
)


def compute_file_sha256(path: Path) -> str:
    """Computes SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def generate_performance_suite(
    output_dir: Path | str,
    benchmark_csv: Optional[Path | str] = None,
    crypto_csv: Optional[Path | str] = None,
    experiment_root: Optional[Path | str] = None,
    file_format: str = "png",
    dpi: int = 300,
    models: Optional[Sequence[str]] = None,
    tiers: Optional[Sequence[str]] = None,
    summary_only: bool = False,
    compute_progress: bool = False,
    allow_unvalidated: bool = False,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Main orchestration routine for performance plotting and summary generation.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Overwrite protection check
    if not overwrite:
        existing = [
            f for f in out_dir.iterdir()
            if f.is_file() and (f.suffix.lower() in (f".{file_format}", ".csv", ".json"))
        ]
        if existing:
            raise FileExistsError(
                f"Output directory '{out_dir}' already contains {len(existing)} output files. "
                "Specify --overwrite to replace existing files."
            )

    # 1. Load data
    bundle = load_performance_data(
        benchmark_path=benchmark_csv,
        crypto_path=crypto_csv,
        experiment_root=experiment_root,
        validated_only=not allow_unvalidated,
    )

    # 2. Analyze performance
    summary_data = analyze_performance(bundle)

    # 3. Export summaries
    summary_json_path = out_dir / "performance_summary.json"
    summary_csv_path = out_dir / "performance_summary.csv"
    export_performance_summary_json(summary_data, summary_json_path)
    export_performance_summary_csv(summary_data, summary_csv_path)

    manifest: Dict[str, Any] = {
        "manifest_version": "1.0",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "output_directory": str(out_dir.resolve()),
        "source_files": {},
        "summary_files": {
            "performance_summary_json": {
                "path": str(summary_json_path.resolve()),
                "sha256": compute_file_sha256(summary_json_path),
                "size_bytes": summary_json_path.stat().st_size,
            },
            "performance_summary_csv": {
                "path": str(summary_csv_path.resolve()),
                "sha256": compute_file_sha256(summary_csv_path),
                "size_bytes": summary_csv_path.stat().st_size,
            },
        },
        "figures": {},
        "skipped_figures": {},
        "warnings": list(summary_data.get("warnings", [])),
    }

    # Record source file hashes
    for src in bundle.source_files:
        if src.is_file():
            manifest["source_files"][src.name] = {
                "path": str(src.resolve()),
                "sha256": compute_file_sha256(src),
                "size_bytes": src.stat().st_size,
            }

    if summary_only:
        manifest_path = out_dir / "performance_figures_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return manifest

    # Helper to record generated figure
    def _record_figure(fig_name: str, p: Path):
        manifest["figures"][fig_name] = {
            "path": str(p.resolve()),
            "format": file_format,
            "sha256": compute_file_sha256(p),
            "size_bytes": p.stat().st_size,
        }

    # 4. Generate GPU Performance Plots (only if GPU data exists)
    if bundle.has_gpu_data:
        # Runtime scaling
        try:
            p = plot_runtime_scaling(summary_data, out_dir / f"runtime_scaling.{file_format}", dpi=dpi, file_format=file_format)
            _record_figure("runtime_scaling", p)
        except Exception as e:
            manifest["skipped_figures"]["runtime_scaling"] = str(e)

        # GPU kernel scaling
        try:
            p = plot_gpu_kernel_scaling(summary_data, out_dir / f"gpu_kernel_scaling.{file_format}", dpi=dpi, file_format=file_format)
            _record_figure("gpu_kernel_scaling", p)
        except Exception as e:
            manifest["skipped_figures"]["gpu_kernel_scaling"] = str(e)

        # Throughput comparison
        try:
            p = plot_throughput_comparison(summary_data, out_dir / f"throughput_comparison.{file_format}", dpi=dpi, file_format=file_format)
            _record_figure("throughput_comparison", p)
        except Exception as e:
            manifest["skipped_figures"]["throughput_comparison"] = str(e)

        # VRAM scaling
        try:
            p = plot_vram_scaling(summary_data, out_dir / f"vram_scaling.{file_format}", dpi=dpi, file_format=file_format)
            _record_figure("vram_scaling", p)
        except Exception as e:
            manifest["skipped_figures"]["vram_scaling"] = str(e)

        # GPU time breakdown
        try:
            p = plot_gpu_time_breakdown(summary_data, out_dir / f"gpu_time_breakdown.{file_format}", dpi=dpi, file_format=file_format)
            _record_figure("gpu_time_breakdown", p)
        except Exception as e:
            manifest["skipped_figures"]["gpu_time_breakdown"] = str(e)

        # Compute progress (optional)
        if compute_progress:
            try:
                p = plot_gpu_compute_progress(summary_data, out_dir / f"gpu_compute_progress.{file_format}", dpi=dpi, file_format=file_format)
                _record_figure("gpu_compute_progress", p)
            except Exception as e:
                manifest["skipped_figures"]["gpu_compute_progress"] = str(e)
    else:
        pending_msg = "GPU RESULTS PENDING: Physical CUDA execution not yet performed on workstation."
        manifest["skipped_figures"]["runtime_scaling"] = pending_msg
        manifest["skipped_figures"]["gpu_kernel_scaling"] = pending_msg
        manifest["skipped_figures"]["throughput_comparison"] = pending_msg
        manifest["skipped_figures"]["vram_scaling"] = pending_msg
        manifest["skipped_figures"]["gpu_time_breakdown"] = pending_msg
        if compute_progress:
            manifest["skipped_figures"]["gpu_compute_progress"] = pending_msg
        print(f"[INFO] {pending_msg} Skipping GPU performance charts.")

    # 5. Generate Cryptographic Performance Plots (if crypto data exists)
    if bundle.has_crypto_data:
        try:
            p = plot_encryption_throughput(summary_data, out_dir / f"encryption_throughput.{file_format}", dpi=dpi, file_format=file_format)
            _record_figure("encryption_throughput", p)
        except Exception as e:
            manifest["skipped_figures"]["encryption_throughput"] = str(e)

        try:
            p = plot_encryption_overhead(summary_data, out_dir / f"encryption_overhead.{file_format}", dpi=dpi, file_format=file_format)
            _record_figure("encryption_overhead", p)
        except Exception as e:
            manifest["skipped_figures"]["encryption_overhead"] = str(e)
    else:
        manifest["skipped_figures"]["encryption_throughput"] = "No cryptographic benchmark data found."
        manifest["skipped_figures"]["encryption_overhead"] = "No cryptographic benchmark data found."

    # Write manifest
    manifest_path = out_dir / "performance_figures_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for performance plotting."""
    parser = argparse.ArgumentParser(
        prog="python -m visualizations.performance_cli",
        description="Research-Grade Performance Visualizations, Scaling Analysis and Telemetry Reporting.",
    )
    parser.add_argument(
        "--benchmark-csv",
        type=str,
        default=None,
        help="Path to benchmark results CSV file or directory.",
    )
    parser.add_argument(
        "--crypto-csv",
        type=str,
        default=None,
        help="Path to encryption_benchmark.csv file.",
    )
    parser.add_argument(
        "--experiment-root",
        type=str,
        default=None,
        help="Root directory of four-tier experiment runs (e.g. results/experiments).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/performance_figures",
        help="Destination directory for output figures and summaries [default: results/performance_figures].",
    )
    parser.add_argument(
        "--format",
        choices=["png", "svg", "pdf"],
        default="png",
        help="Figure output format [default: png].",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Figure DPI resolution [default: 300].",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated models to include (e.g. 'linear,logistic').",
    )
    parser.add_argument(
        "--tiers",
        type=str,
        default=None,
        help="Comma-separated tiers to include (e.g. '10mb,100mb').",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Generate summary CSV and JSON without generating plots.",
    )
    parser.add_argument(
        "--compute-progress",
        action="store_true",
        help="Generate cumulative 60-minute GPU compute progress chart if kernel timings exist.",
    )
    parser.add_argument(
        "--allow-unvalidated",
        action="store_true",
        help="Include completed benchmark runs that lacked numerical concordance validation.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing output files.",
    )

    args = parser.parse_args(argv)

    models_list = [m.strip().lower() for m in args.models.split(",")] if args.models else None
    tiers_list = [t.strip().lower() for t in args.tiers.split(",")] if args.tiers else None

    try:
        manifest = generate_performance_suite(
            output_dir=args.output_dir,
            benchmark_csv=args.benchmark_csv,
            crypto_csv=args.crypto_csv,
            experiment_root=args.experiment_root,
            file_format=args.format,
            dpi=args.dpi,
            models=models_list,
            tiers=tiers_list,
            summary_only=args.summary_only,
            compute_progress=args.compute_progress,
            allow_unvalidated=args.allow_unvalidated,
            overwrite=args.overwrite,
        )

        n_figs = len(manifest.get("figures", {}))
        n_skipped = len(manifest.get("skipped_figures", {}))
        print(f"[SUCCESS] Performance suite completed: {n_figs} figures generated, {n_skipped} skipped/pending.")
        print(f"Summary files and manifest written to: {args.output_dir}")
        return 0
    except Exception as e:
        print(f"[ERROR] Performance visualization suite failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
