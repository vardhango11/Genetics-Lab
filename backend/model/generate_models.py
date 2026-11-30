"""
model/generate_models.py - CLI & Orchestrator for Generating Linear & Logistic GWAS Models.

Usage (from project root):
    python -m model.generate_models --dataset-dir datasets/synthetic_10mb --output-dir model/artifacts
    python -m model.generate_models --dataset-dir datasets/synthetic_10mb --model both
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from model.linear_model import LinearGWASModel
from model.logistic_model import LogisticGWASModel


def _load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_dataset_arrays(
    dataset_dir: Path | str,
    max_variants: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], List[Dict[str, Any]]]:
    """
    Load variant-major float32 genotypes, continuous/binary phenotypes, covariates,
    and variant metadata from a generated dataset directory.
    """
    ds_path = Path(dataset_dir).resolve()
    manifest_path = ds_path / "dataset_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing dataset_manifest.json in {ds_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    num_variants = int(manifest["variant_count"])
    num_samples = int(manifest["sample_count"])

    geno_path = ds_path / "genotypes.bin"
    if not geno_path.exists():
        raise FileNotFoundError(f"Missing genotypes.bin in {ds_path}")

    genotypes = np.fromfile(geno_path, dtype=np.float32).reshape(num_variants, num_samples)

    # Load phenotypes.csv
    pheno_path = ds_path / "phenotypes.csv"
    y_cont: List[float] = []
    y_bin: List[float] = []
    with pheno_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            y_cont.append(float(row["phenotype_continuous"]))
            y_bin.append(float(row["phenotype_binary"]))

    # Load covariates.csv (all columns except sample_id)
    cov_path = ds_path / "covariates.csv"
    covariates: Optional[np.ndarray] = None
    if cov_path.exists():
        cov_rows: List[List[float]] = []
        with cov_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            cov_cols = [c for c in (reader.fieldnames or []) if c != "sample_id"]
            for row in reader:
                cov_rows.append([float(row[c]) for c in cov_cols])
        if cov_rows:
            covariates = np.asarray(cov_rows, dtype=np.float64)

    # Load variants.csv
    var_path = ds_path / "variants.csv"
    variant_metadata: List[Dict[str, Any]] = []
    with var_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            variant_metadata.append(
                {
                    "variant_id": row["variant_id"],
                    "variant_index": idx,
                    "chromosome": row["chromosome"],
                    "position": int(row["position"]),
                }
            )

    if max_variants is not None and max_variants < num_variants:
        genotypes = genotypes[:max_variants]
        variant_metadata = variant_metadata[:max_variants]

    return (
        genotypes,
        np.asarray(y_cont, dtype=np.float64),
        np.asarray(y_bin, dtype=np.float64),
        covariates,
        variant_metadata,
    )


def generate_models(
    dataset_dir: Path | str,
    output_dir: Path | str = "model/artifacts",
    model_choice: str = "both",
    config_path: Path | str = "configs/default.json",
    max_variants: Optional[int] = None,
) -> Dict[str, Dict[str, Path]]:
    """
    Generate and serialize Linear (FWL) and/or Logistic (IRLS) GWAS models.
    """
    cfg = _load_config(Path(config_path))
    stat_cfg = cfg.get("statistical_models", {})
    lin_cfg = stat_cfg.get("linear_gwas", {})
    log_cfg = stat_cfg.get("logistic_gwas", {})
    log_prov = log_cfg.get("provisional_settings", {})

    genotypes, y_cont, y_bin, covariates, variant_meta = load_dataset_arrays(
        dataset_dir=dataset_dir,
        max_variants=max_variants,
    )

    outputs: Dict[str, Dict[str, Path]] = {}

    if model_choice in ("linear", "both"):
        linear_model = LinearGWASModel(
            p_value_threshold=float(lin_cfg.get("p_value_threshold", 5e-8)),
        )
        linear_model.fit(genotypes, y_cont, covariates, variant_meta)
        outputs["linear"] = linear_model.save(output_dir)

    if model_choice in ("logistic", "both"):
        logistic_model = LogisticGWASModel(
            max_iter=int(log_prov.get("max_iterations", 25)),
            tol=float(log_prov.get("convergence_tolerance", 1e-5)),
            p_value_threshold=float(log_cfg.get("p_value_threshold", 5e-8)),
        )
        logistic_model.fit(genotypes, y_bin, covariates, variant_meta)
        outputs["logistic"] = logistic_model.save(output_dir)

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Linear (FWL) and Logistic (IRLS) GWAS models from a dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        required=True,
        help="Path to dataset directory containing genotypes.bin, phenotypes.csv, covariates.csv, variants.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="model/artifacts",
        help="Directory where generated model files (.csv, .npz, .json) will be saved.",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["linear", "logistic", "both"],
        default="both",
        help="Which model(s) to generate (default: both).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.json",
        help="Path to experiment config JSON (default: configs/default.json).",
    )
    parser.add_argument(
        "--max-variants",
        type=int,
        default=None,
        help="Optional cap on number of variants to fit.",
    )

    args = parser.parse_args()
    outputs = generate_models(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        model_choice=args.model,
        config_path=args.config,
        max_variants=args.max_variants,
    )
    for model_name, paths in outputs.items():
        print(f"[{model_name}] Saved model artifacts:")
        for kind, path in paths.items():
            print(f"  - {kind}: {path}")


if __name__ == "__main__":
    main()

