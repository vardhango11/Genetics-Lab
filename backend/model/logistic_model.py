"""
model/logistic_model.py - Covariate-Adjusted Logistic GWAS Model Builder.

Fits per-variant IRLS / Newton-Raphson logistic regression models with Cholesky
linear solves across a genotype matrix (M variants x N samples) adjusted for
nuisance covariates [1_N, C], and serializes the resulting model weights and
odds ratios.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from validation.reference_models import (
    GWASStatusCode,
    LogisticGWASResult,
    fit_logistic_irls,
)


@dataclass
class LogisticVariantRecord:
    """Serialized per-variant logistic GWAS model output."""
    variant_id: str
    variant_index: int
    chromosome: str
    position: int
    sample_count: int
    effect_beta: float
    standard_error: float
    statistic: float
    p_value: float
    odds_ratio: float
    converged: bool
    iterations: int
    status: str


class LogisticGWASModel:
    """
    Builder for the Covariate-Adjusted Logistic GWAS model (IRLS + Cholesky).
    """

    def __init__(
        self,
        max_iter: int = 25,
        tol: float = 1e-5,
        p_value_threshold: float = 5e-8,
    ) -> None:
        self.max_iter = max_iter
        self.tol = tol
        self.p_value_threshold = p_value_threshold
        self.records: List[LogisticVariantRecord] = []
        self.metadata: Dict[str, Any] = {}

    def fit(
        self,
        genotypes: np.ndarray,
        phenotype_binary: np.ndarray,
        covariates: Optional[np.ndarray],
        variant_metadata: List[Dict[str, Any]],
    ) -> "LogisticGWASModel":
        """
        Fit IRLS logistic regression for each variant row in `genotypes` (M x N).
        """
        num_variants, num_samples = genotypes.shape
        if len(variant_metadata) != num_variants:
            raise ValueError(
                f"Variant metadata length ({len(variant_metadata)}) != genotype rows ({num_variants})."
            )

        y = np.asarray(phenotype_binary, dtype=np.float64).reshape(-1)
        cov = np.asarray(covariates, dtype=np.float64) if covariates is not None else None

        records: List[LogisticVariantRecord] = []
        ok_count = 0
        converged_count = 0
        sig_count = 0

        for m in range(num_variants):
            meta = variant_metadata[m]
            g = np.asarray(genotypes[m], dtype=np.float64)
            res: LogisticGWASResult = fit_logistic_irls(
                y=y,
                X_cov=cov,
                g=g,
                max_iter=self.max_iter,
                tol=self.tol,
            )

            if res.status == GWASStatusCode.OK.value:
                ok_count += 1
                if np.isfinite(res.p_value) and res.p_value <= self.p_value_threshold:
                    sig_count += 1
            if res.converged:
                converged_count += 1

            records.append(
                LogisticVariantRecord(
                    variant_id=str(meta.get("variant_id", f"var_{m}")),
                    variant_index=int(meta.get("variant_index", m)),
                    chromosome=str(meta.get("chromosome", "1")),
                    position=int(meta.get("position", 0)),
                    sample_count=num_samples,
                    effect_beta=float(res.beta),
                    standard_error=float(res.standard_error),
                    statistic=float(res.z_stat),
                    p_value=float(res.p_value),
                    odds_ratio=float(res.odds_ratio),
                    converged=bool(res.converged),
                    iterations=int(res.iterations),
                    status=res.status,
                )
            )

        self.records = records
        self.metadata = {
            "model_type": "logistic_gwas_irls",
            "algorithm": "Iteratively Reweighted Least Squares (IRLS / Newton-Raphson) + Cholesky",
            "max_iter": self.max_iter,
            "convergence_tolerance": self.tol,
            "num_variants": num_variants,
            "num_samples": num_samples,
            "num_covariates": int(cov.shape[1]) if cov is not None and cov.ndim == 2 else 0,
            "valid_variants": ok_count,
            "converged_variants": converged_count,
            "significant_variants": sig_count,
            "p_value_threshold": self.p_value_threshold,
        }
        return self

    def save(self, output_dir: Path | str) -> Dict[str, Path]:
        """
        Save fitted logistic model artifacts (CSV weights, NPZ arrays, JSON manifest).
        """
        if not self.records:
            raise RuntimeError("LogisticGWASModel must be fitted before calling save().")

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        csv_path = out_path / "logistic_results.csv"
        npz_path = out_path / "logistic_model.npz"
        json_path = out_path / "logistic_model.json"

        fieldnames = [
            "variant_id",
            "variant_index",
            "chromosome",
            "position",
            "sample_count",
            "effect_beta",
            "standard_error",
            "statistic",
            "p_value",
            "odds_ratio",
            "converged",
            "iterations",
            "status",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in self.records:
                writer.writerow(asdict(rec))

        np.savez_compressed(
            npz_path,
            betas=np.array([r.effect_beta for r in self.records], dtype=np.float64),
            standard_errors=np.array([r.standard_error for r in self.records], dtype=np.float64),
            z_stats=np.array([r.statistic for r in self.records], dtype=np.float64),
            p_values=np.array([r.p_value for r in self.records], dtype=np.float64),
            odds_ratios=np.array([r.odds_ratio for r in self.records], dtype=np.float64),
        )

        with json_path.open("w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)

        return {"csv": csv_path, "npz": npz_path, "json": json_path}

