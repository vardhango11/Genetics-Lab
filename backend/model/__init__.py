"""
model/ - Linear and Logistic GWAS Model Generation Package.

Provides reproducible Python builders that fit and serialize covariate-adjusted
Linear (FWL) and Logistic (IRLS) GWAS models using the project's statistical
reference implementations in `validation/reference_models.py`.
"""

from model.linear_model import LinearGWASModel
from model.logistic_model import LogisticGWASModel
from model.generate_models import generate_models, load_dataset_arrays

__all__ = [
    "LinearGWASModel",
    "LogisticGWASModel",
    "generate_models",
    "load_dataset_arrays",
]

