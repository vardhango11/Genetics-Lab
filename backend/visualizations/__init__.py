"""
visualizations - Publication-Quality GWAS Statistical and Performance Visualization Engine.

Provides:
  - Manhattan plots with cumulative genomic offsets, Bonferroni & GWAS thresholds, and causal highlights
  - Statistical Q-Q plots with pointwise 95% Beta distribution confidence envelopes and lambda_GC badges
  - Genomic inflation factor (lambda_GC) calculation via SciPy chi2 inverse survival function
  - Result loading, column synonym normalization, schema validation, and p-value underflow preservation
  - Statistical summary reporting and cross-model exploratory comparison
  - Performance benchmark ingestion, validation, and tier grouping (performance_loader)
  - Parametric and non-parametric scaling analysis and four-tier relative scaling (scaling_analysis)
  - Research-grade performance plotting: runtime scaling, GPU kernel scaling, throughput, VRAM, and crypto
"""

from visualizations.load_results import (
    load_and_validate_results,
    normalize_column_names,
    GWASResultDataset,
    DEFAULT_PVALUE_FLOOR,
    MAX_DISPLAY_NEGLOG10_P,
)
from visualizations.genomic_inflation import calculate_genomic_inflation
from visualizations.manhattan import plot_manhattan
from visualizations.qq_plot import plot_qq
from visualizations.summary import (
    extract_top_associations,
    generate_statistical_summary,
    compare_models,
)
from visualizations.performance_loader import (
    PerformanceDataBundle,
    load_performance_data,
    load_benchmark_csv,
    load_crypto_csv,
    load_native_metrics,
)
from visualizations.scaling_analysis import (
    compute_series_statistics,
    analyze_performance,
    export_performance_summary_csv,
    export_performance_summary_json,
)
from visualizations.performance_plots import (
    plot_runtime_scaling,
    plot_gpu_kernel_scaling,
    plot_throughput_comparison,
    plot_vram_scaling,
    plot_gpu_time_breakdown,
    plot_encryption_throughput,
    plot_encryption_overhead,
    plot_privacy_workflow_overhead,
    plot_gpu_compute_progress,
)


def __getattr__(name: str):
    if name == "generate_visualization_suite":
        from visualizations.generate_plots import generate_visualization_suite
        return generate_visualization_suite
    elif name == "generate_performance_suite":
        from visualizations.performance_cli import generate_performance_suite
        return generate_performance_suite
    raise AttributeError(f"module 'visualizations' has no attribute '{name}'")


__all__ = [
    # Statistical Visualizations
    "load_and_validate_results",
    "normalize_column_names",
    "GWASResultDataset",
    "DEFAULT_PVALUE_FLOOR",
    "MAX_DISPLAY_NEGLOG10_P",
    "calculate_genomic_inflation",
    "plot_manhattan",
    "plot_qq",
    "extract_top_associations",
    "generate_statistical_summary",
    "compare_models",
    "generate_visualization_suite",
    # Performance Visualizations
    "PerformanceDataBundle",
    "load_performance_data",
    "load_benchmark_csv",
    "load_crypto_csv",
    "load_native_metrics",
    "compute_series_statistics",
    "analyze_performance",
    "export_performance_summary_csv",
    "export_performance_summary_json",
    "plot_runtime_scaling",
    "plot_gpu_kernel_scaling",
    "plot_throughput_comparison",
    "plot_vram_scaling",
    "plot_gpu_time_breakdown",
    "plot_encryption_throughput",
    "plot_encryption_overhead",
    "plot_privacy_workflow_overhead",
    "plot_gpu_compute_progress",
    "generate_performance_suite",
]
