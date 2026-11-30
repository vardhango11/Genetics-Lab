#ifndef GWAS_LINEAR_GWAS_CUH
#define GWAS_LINEAR_GWAS_CUH

/**
 * linear_gwas.cuh - Interface and Configuration for CUDA Covariate-Adjusted Linear GWAS.
 *
 * Implements the Frisch-Waugh-Lovell (FWL) orthogonal projection pipeline on NVIDIA GPUs:
 *   1. Intercept column creation & nuisance design matrix Z = [1, C] on GPU.
 *   2. QR decomposition of Z = Q R via cuSOLVER Dn with double-precision working buffers.
 *   3. Phenotype pre-residualization y_r = y - Q(Q^T y) and S_yy = y_r^T y_r on GPU.
 *   4. Streaming genotype chunk projection g_{m,r} = g_m - Q(Q^T g_m) on GPU.
 *   5. FP64 parallel reductions for S_gg, S_gy, mean(g), Var(g).
 *   6. OLS effect estimation beta = S_gy / S_gg, SSE = S_yy - beta * S_gy.
 *   7. Exact Student's t test statistic t = beta / SE and two-sided p-value on GPU.
 */

#include <string>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <memory>

#include "common/cuda_utils.cuh"
#include "common/device_buffer.cuh"
#include "common/gpu_context.cuh"
#include "common/binary_io.hpp"
#include "common/chunk_planner.hpp"
#include "common/statistics.cuh"

namespace gwas {

// Canonical integer status codes matching STATISTICAL_SPECIFICATION.md
constexpr int STATUS_OK = 0;
constexpr int STATUS_CONSTANT_GENOTYPE = 1;
constexpr int STATUS_COLLINEAR_GENOTYPE = 2;
constexpr int STATUS_RANK_DEFICIENT = 3;
constexpr int STATUS_INSUFFICIENT_SAMPLES = 4;
constexpr int STATUS_NUMERIC_ERROR = 5;
constexpr int STATUS_INVALID_INPUT = 6;
constexpr int STATUS_QC_REJECTED = 7;

inline const char* status_code_to_string(int code) {
    switch (code) {
        case STATUS_OK:                    return "OK";
        case STATUS_CONSTANT_GENOTYPE:     return "CONSTANT_GENOTYPE";
        case STATUS_COLLINEAR_GENOTYPE:    return "COLLINEAR_GENOTYPE";
        case STATUS_RANK_DEFICIENT:        return "RANK_DEFICIENT";
        case STATUS_INSUFFICIENT_SAMPLES:  return "INSUFFICIENT_SAMPLES";
        case STATUS_NUMERIC_ERROR:         return "NUMERIC_ERROR";
        case STATUS_INVALID_INPUT:         return "INVALID_INPUT";
        case STATUS_QC_REJECTED:           return "QC_REJECTED";
        default:                           return "NUMERIC_ERROR";
    }
}

/**
 * Configuration for the Linear GWAS execution engine.
 */
struct LinearGWASConfig {
    std::string dataset_dir;          // Path to raw dataset directory (genotypes.bin, variants.csv)
    std::string preprocessed_dir;     // Path to preprocessed dataset (covariates, phenotype, indices)
    std::string output_path = "results/linear_results.csv"; // Path to serialize result CSV
    std::string metrics_json_path;    // Optional path to serialize performance metrics JSON
    size_t chunk_size = 512;          // Target variants per streaming chunk (0 = auto-plan)
    int device_id = 0;                // Target CUDA device index
    size_t max_variants = 0;          // Max variants to process (0 = all retained variants)
    double rank_tol = 1e-10;          // cuSOLVER R diagonal rank deficiency tolerance
    double collinear_tol = 1e-6;     // S_gg / (N * Var(g)) collinearity tolerance
    double min_genotype_var = 1e-12;  // Minimum genotype variance for non-monomorphic SNPs
    double sse_tol = 1e-8;            // Tolerance for negative SSE detection (SSE < -sse_tol * Syy)
};

/**
 * Structured per-variant GWAS result record matching output schema in STATISTICAL_SPECIFICATION.md.
 */
struct VariantLinearResult {
    std::string variant_id;
    int64_t variant_index = 0;
    int chromosome = 1;
    int64_t position = 0;
    int sample_count = 0;
    double effect_beta = std::numeric_limits<double>::quiet_NaN();
    double standard_error = std::numeric_limits<double>::quiet_NaN();
    double statistic = std::numeric_limits<double>::quiet_NaN();
    double p_value = std::numeric_limits<double>::quiet_NaN();
    std::string status = "OK";
};

/**
 * Lightweight variant metadata record extracted from variants.csv.
 */
struct VariantMeta {
    std::string id;
    int chromosome = 1;
    int64_t position = 0;
};

/**
 * High-performance CUDA Frisch-Waugh-Lovell Linear GWAS Solver.
 */
class LinearGWASSolver {
public:
    explicit LinearGWASSolver(const LinearGWASConfig& config);
    ~LinearGWASSolver();

    // Disable copy semantics
    LinearGWASSolver(const LinearGWASSolver&) = delete;
    LinearGWASSolver& operator=(const LinearGWASSolver&) = delete;

    /**
     * Initializes hardware context, validates dataset contracts, and loads metadata.
     */
    bool initialize();

    /**
     * Executes the complete GPU-based FWL linear regression GWAS across all chunks.
     */
    bool run();

    /**
     * Returns the structured result records.
     */
    const std::vector<VariantLinearResult>& get_results() const { return results_; }

    /**
     * Atomically serializes results to CSV using temporary file rename.
     */
    bool write_results(const std::string& out_csv_path) const;
    bool write_results() const { return write_results(config_.output_path); }

    /**
     * Serializes performance and telemetry metrics to JSON.
     */
    bool write_metrics_json(const std::string& out_json_path) const;
    bool write_metrics_json() const { return write_metrics_json(config_.metrics_json_path); }

    // Telemetry getters
    size_t get_total_variants() const { return total_variants_; }
    size_t get_processed_variants() const { return results_.size(); }
    size_t get_ok_variants() const { return ok_variants_count_; }
    size_t get_sample_count() const { return sample_count_; }
    size_t get_covariate_count() const { return covariate_count_; }
    double get_precomputation_time_ms() const { return precomputation_time_ms_; }
    double get_streaming_time_ms() const { return streaming_time_ms_; }

    double get_initialization_wall_ms() const { return initialization_wall_ms_; }
    double get_file_read_wall_ms() const { return file_read_wall_ms_; }
    float get_h2d_gpu_ms() const { return h2d_gpu_ms_; }
    float get_regression_kernel_gpu_ms() const { return regression_kernel_gpu_ms_; }
    float get_d2h_gpu_ms() const { return d2h_gpu_ms_; }
    double get_serialization_wall_ms() const { return serialization_wall_ms_; }
    double get_total_wall_ms() const { return total_wall_ms_; }
    const std::string& get_gpu_name() const { return gpu_name_; }
    const std::string& get_compute_capability() const { return compute_capability_; }

private:
    LinearGWASConfig config_;
    size_t sample_count_ = 0;
    size_t covariate_count_ = 0;
    size_t total_variants_ = 0;
    size_t planned_chunk_size_ = 512;
    size_t ok_variants_count_ = 0;
    size_t metadata_original_variants_ = 0;
    size_t number_of_chunks_ = 0;

    double precomputation_time_ms_ = 0.0;
    double streaming_time_ms_ = 0.0;
    double initialization_wall_ms_ = 0.0;
    double file_read_wall_ms_ = 0.0;
    float h2d_gpu_ms_ = -1.0f; // -1 indicates unmeasured
    float regression_kernel_gpu_ms_ = -1.0f;
    float d2h_gpu_ms_ = -1.0f;
    mutable double serialization_wall_ms_ = 0.0;
    double total_wall_ms_ = 0.0;
    std::string gpu_name_ = "Unknown GPU";
    std::string compute_capability_ = "Unknown";

    std::vector<int64_t> selected_indices_;
    std::vector<VariantMeta> variant_metadata_;
    std::vector<VariantLinearResult> results_;

    // Helper loaders
    bool load_metadata();
    bool parse_variants_csv(const std::string& path);
};

} // namespace gwas

#endif // GWAS_LINEAR_GWAS_CUH
