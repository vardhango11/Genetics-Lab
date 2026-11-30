#ifndef GWAS_LOGISTIC_GWAS_CUH
#define GWAS_LOGISTIC_GWAS_CUH

/**
 * logistic_gwas.cuh - Interface and Configuration for CUDA Covariate-Adjusted Logistic GWAS.
 *
 * Implements per-SNP Iteratively Reweighted Least Squares (IRLS / Newton-Raphson) on NVIDIA GPUs:
 *   Model: logit(P(y_i = 1)) = alpha + C_i gamma + g_im beta_m = X_mi theta_m
 *   - Autonomous per-SNP iterative optimization inside CUDA thread blocks
 *   - In-shared-memory Cholesky linear solves (I delta = U where I = X^T W X)
 *   - Standard error extraction via triangular solve without matrix inversion (SE = 1 / L_{PP})
 *   - Wald z-statistic and two-sided p-value via complementary error function (erfc)
 *   - Numerically stable sigmoid and softplus log-likelihood evaluations
 *   - Robust separation, non-convergence, and rank-deficiency detection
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
#ifndef STATUS_OK_DEFINED
#define STATUS_OK_DEFINED
constexpr int STATUS_OK = 0;
constexpr int STATUS_CONSTANT_GENOTYPE = 1;
constexpr int STATUS_COLLINEAR_GENOTYPE = 2;
constexpr int STATUS_RANK_DEFICIENT = 3;
constexpr int STATUS_INSUFFICIENT_SAMPLES = 4;
constexpr int STATUS_NUMERIC_ERROR = 5;
constexpr int STATUS_INVALID_INPUT = 6;
constexpr int STATUS_QC_REJECTED = 7;
constexpr int STATUS_SEPARATION = 8;
constexpr int STATUS_NON_CONVERGENCE = 9;
#endif

inline const char* logistic_status_code_to_string(int code) {
    switch (code) {
        case STATUS_OK:                    return "OK";
        case STATUS_CONSTANT_GENOTYPE:     return "CONSTANT_GENOTYPE";
        case STATUS_COLLINEAR_GENOTYPE:    return "COLLINEAR_GENOTYPE";
        case STATUS_RANK_DEFICIENT:        return "RANK_DEFICIENT";
        case STATUS_INSUFFICIENT_SAMPLES:  return "INSUFFICIENT_SAMPLES";
        case STATUS_NUMERIC_ERROR:         return "NUMERIC_ERROR";
        case STATUS_INVALID_INPUT:         return "INVALID_INPUT";
        case STATUS_QC_REJECTED:           return "QC_REJECTED";
        case STATUS_SEPARATION:            return "SEPARATION";
        case STATUS_NON_CONVERGENCE:       return "NON_CONVERGENCE";
        default:                           return "NUMERIC_ERROR";
    }
}

/**
 * Configuration for the Logistic GWAS execution engine.
 */
struct LogisticGWASConfig {
    std::string dataset_dir;          // Path to raw dataset directory (genotypes.bin, variants.csv)
    std::string preprocessed_dir;     // Path to preprocessed dataset (covariates, phenotype, indices)
    std::string output_path = "results/logistic_results.csv"; // Path to serialize result CSV
    std::string metrics_json_path;    // Optional path to serialize performance metrics JSON
    size_t chunk_size = 512;          // Target variants per streaming chunk (0 = auto-plan)
    int device_id = 0;                // Target CUDA device index
    size_t max_variants = 0;          // Max variants to process (0 = all retained variants)
    int max_iterations = 25;          // Maximum IRLS iterations (T_max)
    double tolerance = 1e-6;          // Parameter convergence tolerance (epsilon_step)
    double loglik_tolerance = 1e-7;   // Log-likelihood convergence tolerance (epsilon_ll)
    double score_tolerance = 1e-4;    // Score convergence tolerance (epsilon_score)
    double extreme_param_thresh = 15.0; // Divergence threshold indicating complete separation
    double extreme_se_thresh = 50.0;  // Standard error explosion threshold indicating separation
    double min_genotype_var = 1e-12;  // Minimum genotype variance for non-monomorphic SNPs
    double collinear_tol = 1e-9;      // SVD/Cholesky singularity tolerance
};

/**
 * Structured per-variant GWAS result record matching output schema in STATISTICAL_SPECIFICATION.md.
 */
struct VariantLogisticResult {
    std::string variant_id;
    int64_t variant_index = 0;
    int chromosome = 1;
    int64_t position = 0;
    int sample_count = 0;
    double effect_beta = std::numeric_limits<double>::quiet_NaN();
    double standard_error = std::numeric_limits<double>::quiet_NaN();
    double statistic = std::numeric_limits<double>::quiet_NaN(); // Wald z-statistic
    double p_value = std::numeric_limits<double>::quiet_NaN();
    double odds_ratio = std::numeric_limits<double>::quiet_NaN();
    bool converged = false;
    int iterations = 0;
    std::string status = "OK";
};

/**
 * Lightweight variant metadata record.
 */
#ifndef VARIANT_META_DEFINED
#define VARIANT_META_DEFINED
struct VariantMetadataRecord {
    std::string id;
    int chromosome = 1;
    int64_t position = 0;
};
#endif

/**
 * High-performance CUDA Newton-Raphson / IRLS Logistic GWAS Solver.
 */
class LogisticGWASSolver {
public:
    explicit LogisticGWASSolver(const LogisticGWASConfig& config);
    ~LogisticGWASSolver();

    // Disable copy semantics
    LogisticGWASSolver(const LogisticGWASSolver&) = delete;
    LogisticGWASSolver& operator=(const LogisticGWASSolver&) = delete;

    /**
     * Initializes hardware context, validates dataset contracts, and loads metadata.
     */
    bool initialize();

    /**
     * Executes the complete GPU-based IRLS logistic regression GWAS across all chunks.
     */
    bool run();

    /**
     * Returns the structured result records.
     */
    const std::vector<VariantLogisticResult>& get_results() const { return results_; }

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
    size_t get_separated_variants() const { return separated_variants_count_; }
    size_t get_nonconverged_variants() const { return nonconverged_variants_count_; }
    size_t get_sample_count() const { return sample_count_; }
    size_t get_covariate_count() const { return covariate_count_; }
    double get_execution_time_ms() const { return execution_time_ms_; }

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
    LogisticGWASConfig config_;
    size_t sample_count_ = 0;
    size_t covariate_count_ = 0;
    size_t total_variants_ = 0;
    size_t planned_chunk_size_ = 512;
    size_t ok_variants_count_ = 0;
    size_t separated_variants_count_ = 0;
    size_t nonconverged_variants_count_ = 0;
    size_t metadata_original_variants_ = 0;
    size_t number_of_chunks_ = 0;

    double execution_time_ms_ = 0.0;
    double initialization_wall_ms_ = 0.0;
    double file_read_wall_ms_ = 0.0;
    float h2d_gpu_ms_ = -1.0f;
    float regression_kernel_gpu_ms_ = -1.0f;
    float d2h_gpu_ms_ = -1.0f;
    mutable double serialization_wall_ms_ = 0.0;
    double total_wall_ms_ = 0.0;
    double case_fraction_ = 0.5;
    std::string gpu_name_ = "Unknown GPU";
    std::string compute_capability_ = "Unknown";

    std::vector<int64_t> selected_indices_;
    std::vector<VariantMetadataRecord> variant_metadata_;
    std::vector<VariantLogisticResult> results_;

    // Helper loaders
    bool load_metadata();
    bool parse_variants_csv(const std::string& path);
};

} // namespace gwas

#endif // GWAS_LOGISTIC_GWAS_CUH
