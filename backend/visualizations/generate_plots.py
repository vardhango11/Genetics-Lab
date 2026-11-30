"""
visualizations/generate_plots.py - Master CLI for GWAS Statistical Visualizations.

Generates publication-quality Manhattan plots, Q-Q plots with Beta confidence envelopes,
genomic inflation evaluations, and top-association reports from validated CUDA GWAS results.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from visualizations.load_results import load_and_validate_results, GWASResultDataset
from visualizations.manhattan import plot_manhattan
from visualizations.qq_plot import plot_qq
from visualizations.summary import (
    extract_top_associations,
    generate_statistical_summary,
    compare_models,
)


def compute_file_sha256(path: Path) -> str:
    """Computes SHA-256 digest of a generated file for provenance manifest."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def generate_visualization_suite(
    output_dir: Path | str,
    linear_results_path: Optional[Path | str] = None,
    logistic_results_path: Optional[Path | str] = None,
    dataset_dir: Optional[Path | str] = None,
    tier: Optional[str] = None,
    alpha: float = 0.05,
    top_n: int = 20,
    file_format: str = "png",
    confidence_envelope: bool = True,
    annotate_causal: bool = True,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Main orchestration routine for GWAS statistical plots and reporting.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not linear_results_path and not logistic_results_path:
        raise ValueError("At least one results file (--linear-results or --logistic-results) must be specified.")

    # Check for existing outputs if overwrite is False
    if not overwrite:
        existing = [f for f in out_dir.glob(f"*.{file_format}") if f.is_file()]
        if existing:
            raise FileExistsError(
                f"Output directory {out_dir} already contains {len(existing)} figures. "
                "Pass --overwrite to allow replacing existing figures."
            )

    # Load causal variants metadata if available
    causal_df = None
    dataset_id = None
    if dataset_dir:
        ds_p = Path(dataset_dir)
        causal_file = ds_p / "causal_variants.csv"
        if causal_file.is_file() and annotate_causal:
            try:
                causal_df = pd.read_csv(causal_file)
            except Exception as e:
                print(f"[WARNING] Could not parse causal_variants.csv: {e}")

        manifest_file = ds_p / "dataset_manifest.json"
        if manifest_file.is_file():
            try:
                with open(manifest_file, "r") as f:
                    ds_meta = json.load(f)
                    dataset_id = ds_meta.get("dataset_identifier") or ds_meta.get("dataset_id")
            except Exception:
                pass

    linear_dataset: Optional[GWASResultDataset] = None
    logistic_dataset: Optional[GWASResultDataset] = None
    generated_figures: Dict[str, str] = {}
    figure_manifest_entries: List[Dict[str, Any]] = []

    # 1. Process Linear GWAS
    if linear_results_path:
        lin_p = Path(linear_results_path)
        if not lin_p.is_file():
            raise FileNotFoundError(
                f"Linear GWAS results file not found: {lin_p}\n"
                "Real CUDA association results are required to generate figures. Production figures remain PENDING."
            )
        print(f"\n[VISUALIZATION] Loading and validating Linear GWAS results from {lin_p.name}...")
        linear_dataset = load_and_validate_results(lin_p, model="linear")
        print(f"  Valid variants: {linear_dataset.valid_variants:,d} / {linear_dataset.total_variants:,d} (Excluded: {linear_dataset.excluded_variants:,d})")

        # Manhattan plot
        manhattan_lin_path = out_dir / f"manhattan_linear.{file_format}"
        print(f"  Rendering Manhattan plot: {manhattan_lin_path.name}...")
        man_meta = plot_manhattan(
            linear_dataset,
            output_path=manhattan_lin_path,
            causal_variants_df=causal_df,
            alpha=alpha,
            top_n_annotate=5,
            file_format=file_format,
        )
        generated_figures["manhattan_linear"] = str(manhattan_lin_path)
        figure_manifest_entries.append({
            "name": manhattan_lin_path.name,
            "path": str(manhattan_lin_path),
            "type": "manhattan",
            "model": "linear",
            "sha256": compute_file_sha256(manhattan_lin_path),
            "size_bytes": manhattan_lin_path.stat().st_size,
            "metadata": man_meta,
        })

        # Q-Q plot
        qq_lin_path = out_dir / f"qq_linear.{file_format}"
        print(f"  Rendering Q-Q plot: {qq_lin_path.name}...")
        qq_meta = plot_qq(
            linear_dataset,
            output_path=qq_lin_path,
            confidence_envelope=confidence_envelope,
            file_format=file_format,
        )
        generated_figures["qq_linear"] = str(qq_lin_path)
        figure_manifest_entries.append({
            "name": qq_lin_path.name,
            "path": str(qq_lin_path),
            "type": "qq_plot",
            "model": "linear",
            "sha256": compute_file_sha256(qq_lin_path),
            "size_bytes": qq_lin_path.stat().st_size,
            "metadata": qq_meta,
        })

        # Top associations
        top_lin_path = out_dir / "top_associations_linear.csv"
        extract_top_associations(linear_dataset, top_n=top_n, alpha=alpha, output_csv_path=top_lin_path)
        print(f"  Exported top {top_n} associations: {top_lin_path.name}")

    # 2. Process Logistic GWAS
    if logistic_results_path:
        log_p = Path(logistic_results_path)
        if not log_p.is_file():
            raise FileNotFoundError(
                f"Logistic GWAS results file not found: {log_p}\n"
                "Real CUDA association results are required to generate figures. Production figures remain PENDING."
            )
        print(f"\n[VISUALIZATION] Loading and validating Logistic GWAS results from {log_p.name}...")
        logistic_dataset = load_and_validate_results(log_p, model="logistic")
        print(f"  Valid variants: {logistic_dataset.valid_variants:,d} / {logistic_dataset.total_variants:,d} (Excluded: {logistic_dataset.excluded_variants:,d})")

        # Manhattan plot
        manhattan_log_path = out_dir / f"manhattan_logistic.{file_format}"
        print(f"  Rendering Manhattan plot: {manhattan_log_path.name}...")
        man_meta = plot_manhattan(
            logistic_dataset,
            output_path=manhattan_log_path,
            causal_variants_df=causal_df,
            alpha=alpha,
            top_n_annotate=5,
            file_format=file_format,
        )
        generated_figures["manhattan_logistic"] = str(manhattan_log_path)
        figure_manifest_entries.append({
            "name": manhattan_log_path.name,
            "path": str(manhattan_log_path),
            "type": "manhattan",
            "model": "logistic",
            "sha256": compute_file_sha256(manhattan_log_path),
            "size_bytes": manhattan_log_path.stat().st_size,
            "metadata": man_meta,
        })

        # Q-Q plot
        qq_log_path = out_dir / f"qq_logistic.{file_format}"
        print(f"  Rendering Q-Q plot: {qq_log_path.name}...")
        qq_meta = plot_qq(
            logistic_dataset,
            output_path=qq_log_path,
            confidence_envelope=confidence_envelope,
            file_format=file_format,
        )
        generated_figures["qq_logistic"] = str(qq_log_path)
        figure_manifest_entries.append({
            "name": qq_log_path.name,
            "path": str(qq_log_path),
            "type": "qq_plot",
            "model": "logistic",
            "sha256": compute_file_sha256(qq_log_path),
            "size_bytes": qq_log_path.stat().st_size,
            "metadata": qq_meta,
        })

        # Top associations
        top_log_path = out_dir / "top_associations_logistic.csv"
        extract_top_associations(logistic_dataset, top_n=top_n, alpha=alpha, output_csv_path=top_log_path)
        print(f"  Exported top {top_n} associations: {top_log_path.name}")

    # 3. Model Summaries & Cross-Model Comparison
    summary_dict: Dict[str, Any] = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset_id": dataset_id,
        "tier": tier,
        "models": {},
    }

    if linear_dataset:
        summary_dict["models"]["linear"] = generate_statistical_summary(
            linear_dataset, tier=tier, dataset_id=dataset_id, alpha=alpha, figure_paths=generated_figures
        )
    if logistic_dataset:
        summary_dict["models"]["logistic"] = generate_statistical_summary(
            logistic_dataset, tier=tier, dataset_id=dataset_id, alpha=alpha, figure_paths=generated_figures
        )
    if linear_dataset and logistic_dataset:
        print("\n[VISUALIZATION] Performing exploratory cross-model comparison...")
        summary_dict["exploratory_model_comparison"] = compare_models(
            linear_dataset, logistic_dataset, alpha=alpha
        )

    summary_json_path = out_dir / "statistical_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_dict, f, indent=2)
    print(f"\n[VISUALIZATION] Statistical summary saved to: {summary_json_path.name}")

    # 4. Export Figure Manifest
    manifest_dict = {
        "manifest_version": "1.0",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset_id": dataset_id,
        "tier": tier,
        "figures": figure_manifest_entries,
        "summary_file": str(summary_json_path),
    }
    manifest_path = out_dir / "figures_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_dict, f, indent=2)
    print(f"[VISUALIZATION] Figures manifest saved to: {manifest_path.name}\n")

    return {
        "status": "COMPLETED",
        "output_directory": str(out_dir),
        "figures": generated_figures,
        "summary_file": str(summary_json_path),
        "manifest_file": str(manifest_path),
    }


def build_parser() -> argparse.ArgumentParser:
    """Constructs command line argument parser for the visualization engine."""
    parser = argparse.ArgumentParser(
        prog="python -m visualizations.generate_plots",
        description="Publication-Quality GWAS Statistical Visualizations (Manhattan, Q-Q, Inflation).",
    )
    parser.add_argument("--linear-results", type=str, default=None, help="Path to Linear GWAS results CSV")
    parser.add_argument("--logistic-results", type=str, default=None, help="Path to Logistic GWAS results CSV")
    parser.add_argument("--dataset", type=str, default=None, help="Path to raw dataset directory")
    parser.add_argument("--preprocessed", type=str, default=None, help="Path to preprocessed dataset directory")
    parser.add_argument("--output-dir", type=str, default="results/plots", help="Destination directory for figures")
    parser.add_argument("--tier", type=str, default=None, help="Dataset tier label (e.g. '10mb')")
    parser.add_argument("--alpha", type=float, default=0.05, help="Family-wise Bonferroni error rate [default: 0.05]")
    parser.add_argument("--top-n", type=int, default=20, help="Number of top associations to report [default: 20]")
    parser.add_argument("--format", choices=["png", "svg", "pdf"], default="png", help="Figure file format [default: png]")
    parser.add_argument("--no-confidence-envelope", action="store_true", help="Disable Q-Q pointwise 95%% Beta band")
    parser.add_argument("--no-annotate-causal", action="store_true", help="Disable highlighting of planted causal SNPs")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing figure files")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        generate_visualization_suite(
            output_dir=args.output_dir,
            linear_results_path=args.linear_results,
            logistic_results_path=args.logistic_results,
            dataset_dir=args.dataset,
            tier=args.tier,
            alpha=args.alpha,
            top_n=args.top_n,
            file_format=args.format,
            confidence_envelope=not args.no_confidence_envelope,
            annotate_causal=not args.no_annotate_causal,
            overwrite=args.overwrite,
        )
        return 0
    except Exception as e:
        print(f"[ERROR] Visualization generation failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
