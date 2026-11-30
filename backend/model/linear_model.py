"""
model/linear_model.py - Covariate-Adjusted Linear GWAS Model Builder.

Fits per-variant Frisch-Waugh-Lovell (FWL) OLS models across a genotype matrix
(M variants x N samples) adjusted for nuisance covariates [1_N, C], and serializes
the resulting model weights and summary statistics.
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
    LinearGWASResult,
    fit_linear_fwl,
)


@dataclass
class LinearVariantRecord:
    """Serialized per-variant linear GWAS model output."""
    variant_id: str
    variant_index: int
    chromosome: str
    position: int
    sample_count: int
    effect_beta: float
    standard_error: float
    statistic: float
    p_value: float
    df: int
    sse: float
    status: str


class LinearGWASModel:
    """
    Builder for the Covariate-Adjusted Linear GWAS model (FWL orthogonal projection).
    """

    def __init__(self, p_value_threshold: float = 5e-8) -> None:
        self.p_value_threshold = p_value_threshold
        self.records: List[LinearVariantRecord] = []
        self.metadata: Dict[str, Any] = {}

    def fit(
        self,
        genotypes: np.ndarray,
        phenotype_continuous: np.ndarray,
        covariates: Optional[np.ndarray],
        variant_metadata: List[Dict[str, Any]],
    ) -> "LinearGWASModel":
        """
        Fit FWL linear regression for each variant row in `genotypes` (M x N).
        """
        num_variants, num_samples = genotypes.shape
        if len(variant_metadata) != num_variants:
            raise ValueError(
                f"Variant metadata length ({len(variant_metadata)}) != genotype rows ({num_variants})."
            )

        y = np.asarray(phenotype_continuous, dtype=np.float64).reshape(-1)
        cov = np.asarray(covariates, dtype=np.float64) if covariates is not None else None

        records: List[LinearVariantRecord] = []
        ok_count = 0
        sig_count = 0

        for m in range(num_variants):
            meta = variant_metadata[m]
            g = np.asarray(genotypes[m], dtype=np.float64)
            res: LinearGWASResult = fit_linear_fwl(y=y, X_cov=cov, g=g)

            if res.status == GWASStatusCode.OK.value:
                ok_count += 1
                if np.isfinite(res.p_value) and res.p_value <= self.p_value_threshold:
                    sig_count += 1

            records.append(
                LinearVariantRecord(
                    variant_id=str(meta.get("variant_id", f"var_{m}")),
                    variant_index=int(meta.get("variant_index", m)),
                    chromosome=str(meta.get("chromosome", "1")),
                    position=int(meta.get("position", 0)),
                    sample_count=num_samples,
                    effect_beta=float(res.beta),
                    standard_error=float(res.standard_error),
                    statistic=float(res.t_stat),
                    p_value=float(res.p_value),
                    df=int(res.df),
                    sse=float(res.sse),
                    status=res.status,
                )
            )

        self.records = records
        self.metadata = {
            "model_type": "linear_gwas_fwl",
            "algorithm": "Frisch-Waugh-Lovell (FWL) orthogonal projection",
            "num_variants": num_variants,
            "num_samples": num_samples,
            "num_covariates": int(cov.shape[1]) if cov is not None and cov.ndim == 2 else 0,
            "valid_variants": ok_count,
            "significant_variants": sig_count,
            "p_value_threshold": self.p_value_threshold,
        }
        return self

    def save(self, output_dir: Path | str) -> Dict[str, Path]:
        """
        Save fitted linear model artifacts (CSV weights, NPZ arrays, JSON manifest).
        """
        if not self.records:
            raise RuntimeError("LinearGWASModel must be fitted before calling save().")

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        csv_path = out_path / "linear_results.csv"
        npz_path = out_path / "linear_model.npz"
        json_path = out_path / "linear_model.json"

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
            "df",
            "sse",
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
            t_stats=np.array([r.statistic for r in self.records], dtype=np.float64),
            p_values=np.array([r.p_value for r in self.records], dtype=np.float64),
        )

        with json_path.open("w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)

        return {"csv": csv_path, "npz": npz_path, "json": json_path}

