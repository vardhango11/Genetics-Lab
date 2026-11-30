#include "logistic_gwas.cuh"

#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include "common/timing.cuh"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#include "common/reductions.cuh"
#endif

namespace gwas {

#if defined(__CUDACC__)

// Maximum number of model parameters (P = K + 2) supported in block shared memory
constexpr int MAX_LOGISTIC_PARAMS = 16;

/**
 * In-shared-memory Cholesky decomposition of symmetric positive definite P x P matrix A:
 * A = L * L^T where L is lower triangular.
 * Returns true if decomposition succeeds; false if A is singular or not positive definite.
 */
CUDA_DEVICE_INLINE bool cholesky_decompose_device(
    const double* __restrict__ A,
    int P,
    double* __restrict__ L
) {
    for (int j = 0; j < P; ++j) {
        for (int k = 0; k <= j; ++k) {
            double s = A[j * P + k];
            for (int l = 0; l < k; ++l) {
                s -= L[j * P + l] * L[k * P + l];
            }
            if (j == k) {
                if (s <= 1e-12 || !isfinite_device(s)) {
                    return false; // Singular or ill-conditioned
                }
                L[j * P + j] = std::sqrt(s);
            } else {
                L[j * P + k] = s / L[k * P + k];
            }
        }
    }
    return true;
}

/**
 * Solves the linear system L * L^T * delta = U via forward and backward substitution.
 */
CUDA_DEVICE_INLINE void cholesky_solve_device(
    const double* __restrict__ L,
    const double* __restrict__ U,
    int P,
    double* __restrict__ delta
) {
    double v[MAX_LOGISTIC_PARAMS];

    // Forward substitution: L * v = U
    for (int j = 0; j < P; ++j) {
        double s = U[j];
        for (int l = 0; l < j; ++l) {
            s -= L[j * P + l] * v[l];
        }
        v[j] = s / L[j * P + j];
    }

    // Backward substitution: L^T * delta = v
    for (int j = P - 1; j >= 0; --j) {
        double s = v[j];
        for (int l = j + 1; l < P; ++l) {
            s -= L[l * P + j] * delta[l];
        }
        delta[j] = s / L[j * P + j];
    }
}

/**
 * Kernel: Per-SNP Iteratively Reweighted Least Squares (IRLS / Newton-Raphson) Logistic GWAS.
 *
 * Each thread block processes one variant m in the streamed chunk.
 * All 256 threads in the block cooperatively:
 *   1. Screen for constant/monomorphic genotypes.
 *   2. Iterate up to max_iterations:
 *      a. Compute linear predictors eta_i = x_i^T theta.
 *      b. Evaluate stable sigmoid probabilities pi_i and weights W_i = pi_i * (1 - pi_i).
 *      c. Cooperatively reduce gradient vector U and Fisher information matrix I = X^T W X.
 *      d. Thread 0 solves I * delta = U via Cholesky decomposition L * L^T in shared memory.
 *      e. Test for parameter explosion (separation), step convergence (tol), or nonconvergence.
 *   3. Extract genotype standard error via SE = 1 / L_{P-1, P-1}.
 *   4. Compute Wald z-statistic, exact two-sided Wald p-value via erfc, and odds ratio.
 */
__global__ void logistic_gwas_chunk_kernel(
    const float* __restrict__ d_chunk_genotypes,
    const float* __restrict__ d_covariates,
    const float* __restrict__ d_y_binary,
    int N,
    int K,
    int chunk_variants,
    double init_alpha,
    int max_iterations,
    double tolerance,
    double loglik_tolerance,
    double score_tolerance,
    double extreme_param_thresh,
    double extreme_se_thresh,
    double min_genotype_var,
    double* __restrict__ d_betas,
    double* __restrict__ d_ses,
    double* __restrict__ d_z_stats,
    double* __restrict__ d_p_values,
    double* __restrict__ d_odds_ratios,
    int* __restrict__ d_converged,
    int* __restrict__ d_iterations,
    int* __restrict__ d_status_codes
) {
    int m = blockIdx.x; // Variant index in current chunk
    if (m >= chunk_variants) return;

    int P = K + 2; // Parameters: intercept (0), K covariates (1..K), genotype (K+1)
    const float* g_m = d_chunk_genotypes + static_cast<size_t>(m) * N;

    __shared__ double s_theta[MAX_LOGISTIC_PARAMS];
    __shared__ double s_cand_theta[MAX_LOGISTIC_PARAMS];
    __shared__ double s_delta[MAX_LOGISTIC_PARAMS];
    __shared__ double s_U[MAX_LOGISTIC_PARAMS];
    __shared__ double s_I[MAX_LOGISTIC_PARAMS * MAX_LOGISTIC_PARAMS];
    __shared__ double s_L[MAX_LOGISTIC_PARAMS * MAX_LOGISTIC_PARAMS];
    __shared__ double s_scratch[32]; // for warp shuffle reductions
    __shared__ double s_current_ll;
    __shared__ double s_cand_ll;
    __shared__ double s_step_scale;
    __shared__ int s_step_accepted;
    __shared__ int s_status;
    __shared__ int s_done;
    __shared__ int s_iters;
    __shared__ int s_converged_flag;

    // Initialization on thread 0
    if (threadIdx.x == 0) {
        s_status = STATUS_OK;
        s_done = 0;
        s_iters = 0;
        s_converged_flag = 0;
        s_current_ll = 0.0;
        s_cand_ll = 0.0;
        s_step_scale = 1.0;
        s_step_accepted = 0;

        // Initial parameter estimates: logit(p_bar) for intercept, 0.0 for covariates & SNP
        s_theta[0] = init_alpha;
        for (int j = 1; j < P; ++j) {
            s_theta[j] = 0.0;
        }
    }
    __syncthreads();

    // Step 1: Pre-screen genotype for monomorphic / zero variance
    double acc_g = 0.0;
    double acc_g_sq = 0.0;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        double g_val = static_cast<double>(g_m[i]);
        acc_g += g_val;
        acc_g_sq += g_val * g_val;
    }
    double g_sum = block_reduce_sum(acc_g, s_scratch);
    __syncthreads();
    double g_sq = block_reduce_sum(acc_g_sq, s_scratch);
    __syncthreads();

    if (threadIdx.x == 0) {
        double dN = static_cast<double>(N);
        double g_var = (g_sq - (g_sum * g_sum) / dN) / (dN - 1.0);
        if (g_var < min_genotype_var || std::isnan(g_var)) {
            s_status = STATUS_CONSTANT_GENOTYPE;
            s_done = 1;
        }
    }
    __syncthreads();

    if (s_done) {
        if (threadIdx.x == 0) {
            d_betas[m] = CUDART_NAN;
            d_ses[m] = CUDART_NAN;
            d_z_stats[m] = CUDART_NAN;
            d_p_values[m] = CUDART_NAN;
            d_odds_ratios[m] = CUDART_NAN;
            d_converged[m] = 0;
            d_iterations[m] = 0;
            d_status_codes[m] = s_status;
        }
        return;
    }

    // Evaluate initial log-likelihood at starting parameters
    double thread_init_ll = 0.0;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        double eta = s_theta[0];
        double y = static_cast<double>(d_y_binary[i]);
        thread_init_ll += y * eta - gwas_stats::safe_softplus(eta);
    }
    double init_ll = block_reduce_sum(thread_init_ll, s_scratch);
    if (threadIdx.x == 0) {
        s_current_ll = init_ll;
    }
    __syncthreads();

    // Step 2: IRLS / Newton-Raphson Optimization Loop with Backtracking Step Acceptance
    for (int iter = 0; iter < max_iterations; ++iter) {
        // Thread-local accumulators for Score vector (U) and Fisher matrix (I)
        double thread_U[MAX_LOGISTIC_PARAMS] = {0.0};
        double thread_I[MAX_LOGISTIC_PARAMS * MAX_LOGISTIC_PARAMS] = {0.0};

        for (int i = threadIdx.x; i < N; i += blockDim.x) {
            // Form design row x_i = [1, C_{i,1}..C_{i,K}, g_{m,i}]
            double x_row[MAX_LOGISTIC_PARAMS];
            x_row[0] = 1.0;
            for (int k = 0; k < K; ++k) {
                x_row[k + 1] = static_cast<double>(d_covariates[i * K + k]);
            }
            x_row[K + 1] = static_cast<double>(g_m[i]);

            // Linear predictor: eta_i = x_i^T * theta
            double eta = 0.0;
            for (int j = 0; j < P; ++j) {
                eta += x_row[j] * s_theta[j];
            }

            // Stable probability and weight
            double pi = gwas_stats::safe_sigmoid(eta);
            double w = pi * (1.0 - pi);
            double r = static_cast<double>(d_y_binary[i]) - pi;

            // Score vector contribution: U = X^T * (y - pi)
            for (int j = 0; j < P; ++j) {
                thread_U[j] += x_row[j] * r;
            }

            // Fisher information contribution: I = X^T * W * X
            for (int j = 0; j < P; ++j) {
                double xj_w = x_row[j] * w;
                for (int k = j; k < P; ++k) {
                    thread_I[j * P + k] += xj_w * x_row[k];
                }
            }
        }

        // Parallel block reductions for U vector
        for (int j = 0; j < P; ++j) {
            double sum_U = block_reduce_sum(thread_U[j], s_scratch);
            if (threadIdx.x == 0) {
                s_U[j] = sum_U;
            }
            __syncthreads();
        }

        // Parallel block reductions for upper triangle of Fisher matrix I
        for (int j = 0; j < P; ++j) {
            for (int k = j; k < P; ++k) {
                double sum_I = block_reduce_sum(thread_I[j * P + k], s_scratch);
                if (threadIdx.x == 0) {
                    s_I[j * P + k] = sum_I;
                    s_I[k * P + j] = sum_I; // Symmetric copy
                }
                __syncthreads();
            }
        }

        // Thread 0 performs Cholesky factorization and Newton direction solve
        if (threadIdx.x == 0) {
            bool pos_def = cholesky_decompose_device(s_I, P, s_L);
            if (!pos_def) {
                s_status = (iter == 0) ? STATUS_RANK_DEFICIENT : STATUS_NUMERIC_ERROR;
                s_done = 1;
            } else {
                cholesky_solve_device(s_L, s_U, P, s_delta);

                bool delta_finite = true;
                for (int j = 0; j < P; ++j) {
                    if (!isfinite_device(s_delta[j])) {
                        delta_finite = false;
                        break;
                    }
                }
                if (!delta_finite) {
                    s_status = STATUS_NUMERIC_ERROR;
                    s_done = 1;
                } else {
                    s_step_scale = 1.0;
                    s_step_accepted = 0;
                }
            }
        }
        __syncthreads();

        if (s_done) {
            break;
        }

        // Bounded backtracking step-halving on GPU (up to 4 attempts: 1.0, 0.5, 0.25, 0.125)
        for (int backtrack = 0; backtrack < 4; ++backtrack) {
            if (threadIdx.x == 0) {
                for (int j = 0; j < P; ++j) {
                    s_cand_theta[j] = s_theta[j] + s_step_scale * s_delta[j];
                }
            }
            __syncthreads();

            double thread_cand_ll = 0.0;
            bool thread_cand_finite = true;
            for (int i = threadIdx.x; i < N; i += blockDim.x) {
                double eta = s_cand_theta[0];
                for (int k = 0; k < K; ++k) {
                    eta += static_cast<double>(d_covariates[i * K + k]) * s_cand_theta[k + 1];
                }
                eta += static_cast<double>(g_m[i]) * s_cand_theta[K + 1];

                if (!isfinite_device(eta)) {
                    thread_cand_finite = false;
                }
                double y = static_cast<double>(d_y_binary[i]);
                thread_cand_ll += y * eta - gwas_stats::safe_softplus(eta);
            }
            double cand_ll = block_reduce_sum(thread_cand_ll, s_scratch);
            __syncthreads();

            if (threadIdx.x == 0) {
                // Accept candidate step if it improves likelihood or stays within small numerical tolerance
                if (thread_cand_finite && isfinite_device(cand_ll) && (cand_ll >= s_current_ll - 1e-8)) {
                    s_cand_ll = cand_ll;
                    s_step_accepted = 1;
                } else {
                    s_step_scale *= 0.5; // Halve step size
                }
            }
            __syncthreads();

            if (s_step_accepted) {
                break;
            }
        }

        // Update parameters and check convergence on Thread 0
        if (threadIdx.x == 0) {
            if (!s_step_accepted) {
                // Step halving exhausted without improving log-likelihood
                double max_score = 0.0;
                for (int j = 0; j < P; ++j) {
                    if (std::fabs(s_U[j]) > max_score) max_score = std::fabs(s_U[j]);
                }
                if (max_score < score_tolerance) {
                    s_converged_flag = 1;
                    s_done = 1;
                } else {
                    s_status = STATUS_NON_CONVERGENCE;
                    s_done = 1;
                }
            } else {
                double delta_ll = s_cand_ll - s_current_ll;
                s_current_ll = s_cand_ll;

                double max_param = 0.0;
                double max_step = 0.0;
                for (int j = 0; j < P; ++j) {
                    s_theta[j] = s_cand_theta[j];
                    double p_abs = std::fabs(s_theta[j]);
                    if (p_abs > max_param) max_param = p_abs;
                    double step_abs = std::fabs(s_step_scale * s_delta[j]);
                    if (step_abs > max_step) max_step = step_abs;
                }
                s_iters = iter + 1;

                if (max_param > extreme_param_thresh) {
                    s_status = STATUS_SEPARATION;
                    s_done = 1;
                } else if (max_step < tolerance && std::fabs(delta_ll) < loglik_tolerance) {
                    s_converged_flag = 1;
                    s_done = 1;
                }
            }
        }
        __syncthreads();

        if (s_done) {
            break;
        }
    }

    // Step 3: Recompute Fisher Information Matrix at the FINAL accepted parameters s_theta on GPU
    if (s_converged_flag && s_status == STATUS_OK) {
        double thread_final_I[MAX_LOGISTIC_PARAMS * MAX_LOGISTIC_PARAMS] = {0.0};
        for (int i = threadIdx.x; i < N; i += blockDim.x) {
            double x_row[MAX_LOGISTIC_PARAMS];
            x_row[0] = 1.0;
            for (int k = 0; k < K; ++k) {
                x_row[k + 1] = static_cast<double>(d_covariates[i * K + k]);
            }
            x_row[K + 1] = static_cast<double>(g_m[i]);

            double eta = 0.0;
            for (int j = 0; j < P; ++j) {
                eta += x_row[j] * s_theta[j];
            }
            double pi = gwas_stats::safe_sigmoid(eta);
            double w = pi * (1.0 - pi);

            for (int j = 0; j < P; ++j) {
                double xj_w = x_row[j] * w;
                for (int k = j; k < P; ++k) {
                    thread_final_I[j * P + k] += xj_w * x_row[k];
                }
            }
        }

        // Parallel block reduction for upper triangle of final Fisher matrix
        for (int j = 0; j < P; ++j) {
            for (int k = j; k < P; ++k) {
                double sum_I = block_reduce_sum(thread_final_I[j * P + k], s_scratch);
                if (threadIdx.x == 0) {
                    s_I[j * P + k] = sum_I;
                    s_I[k * P + j] = sum_I; // Symmetric copy
                }
                __syncthreads();
            }
        }

        // Thread 0 performs final Cholesky factorization L_final * L_final^T = I_final
        if (threadIdx.x == 0) {
            bool pos_def = cholesky_decompose_device(s_I, P, s_L);
            if (!pos_def) {
                s_status = STATUS_NUMERIC_ERROR;
                s_converged_flag = 0;
            }
        }
        __syncthreads();
    }

    // Step 4: Statistical Inference & Result Serialization on Thread 0
    if (threadIdx.x == 0) {
        if (s_status == STATUS_OK && !s_converged_flag) {
            s_status = STATUS_NON_CONVERGENCE;
        }

        if (s_status == STATUS_OK && s_converged_flag) {
            // Standard error of genotype coefficient: SE(beta) = sqrt( (I_final^-1)_{P-1, P-1} ) = 1 / L_{P-1, P-1}
            double diag_L = s_L[(P - 1) * P + (P - 1)];
            if (diag_L <= 1e-12 || !isfinite_device(diag_L)) {
                s_status = STATUS_NUMERIC_ERROR;
            } else {
                double se = 1.0 / diag_L;

                if (se > extreme_se_thresh) {
                    s_status = STATUS_SEPARATION;
                } else if (!isfinite_device(se) || se <= 0.0) {
                    s_status = STATUS_NUMERIC_ERROR;
                } else {
                    double beta = s_theta[P - 1];
                    if (!isfinite_device(beta)) {
                        s_status = STATUS_NUMERIC_ERROR;
                    } else {
                        double z_stat = beta / se;
                        double p_val = gwas_stats::normal_wald_pvalue(z_stat);

                        double odds_ratio = CUDART_NAN;
                        if (std::fabs(beta) <= 50.0) {
                            odds_ratio = std::exp(beta);
                        } else if (beta > 50.0) {
                            odds_ratio = std::numeric_limits<double>::infinity();
                        } else {
                            odds_ratio = 0.0;
                        }

                        if (!isfinite_device(z_stat) || !isfinite_device(p_val) || p_val < 0.0 || p_val > 1.0 || (!std::isnan(odds_ratio) && odds_ratio < 0.0)) {
                            s_status = STATUS_NUMERIC_ERROR;
                        } else {
                            d_betas[m] = beta;
                            d_ses[m] = se;
                            d_z_stats[m] = z_stat;
                            d_p_values[m] = p_val;
                            d_odds_ratios[m] = odds_ratio;
                            d_converged[m] = 1;
                            d_iterations[m] = s_iters;
                            d_status_codes[m] = STATUS_OK;
                            return;
                        }
                    }
                }
            }
        }

        // Fallback for non-OK / failed / non-converged variants: emit NaN inference statistics
        d_betas[m] = CUDART_NAN;
        d_ses[m] = CUDART_NAN;
        d_z_stats[m] = CUDART_NAN;
        d_p_values[m] = CUDART_NAN;
        d_odds_ratios[m] = CUDART_NAN;
        d_converged[m] = 0;
        d_iterations[m] = s_iters;
        d_status_codes[m] = s_status;
    }
}

#endif // __CUDACC__

// =============================================================================
// LogisticGWASSolver Implementation
// =============================================================================

LogisticGWASSolver::LogisticGWASSolver(const LogisticGWASConfig& config)
    : config_(config) {}

LogisticGWASSolver::~LogisticGWASSolver() = default;

bool LogisticGWASSolver::load_metadata() {
    // 1. Read selected variant indices (from preprocessing)
    std::string indices_path = config_.preprocessed_dir + "/selected_variant_indices.npy";
    if (!gwas_io::read_selected_variant_indices(indices_path, selected_indices_)) {
        std::cerr << "[LOGISTIC GWAS ERROR] Failed to load selected variant indices from " << indices_path << std::endl;
        return false;
    }

    if (config_.max_variants > 0 && selected_indices_.size() > config_.max_variants) {
        selected_indices_.resize(config_.max_variants);
    }
    total_variants_ = selected_indices_.size();

    // 2. Parse variants.csv to map variant indices to IDs and genomic coordinates
    std::string variants_csv_path = config_.dataset_dir + "/variants.csv";
    if (!parse_variants_csv(variants_csv_path)) {
        std::cerr << "[LOGISTIC GWAS ERROR] Failed to parse variants CSV from " << variants_csv_path << std::endl;
        return false;
    }

    // Validate that selected variant indices are within bounds
    for (size_t i = 0; i < selected_indices_.size(); ++i) {
        int64_t v_idx = selected_indices_[i];
        if (v_idx < 0 || static_cast<size_t>(v_idx) >= variant_metadata_.size()) {
            std::cerr << "[LOGISTIC GWAS ERROR] Selected variant index out of bounds at entry " 
                      << i << ": index " << v_idx 
                      << " >= variants.csv count (" << variant_metadata_.size() << ")" << std::endl;
            return false;
        }
    }

    // 3. Validate dataset and preprocessing manifests and staged binary files
    gwas_io::DatasetMetadataSummary meta;
    std::string err_msg;
    if (!gwas_io::validate_manifest_and_staged_data(config_.dataset_dir, config_.preprocessed_dir, true, meta, err_msg)) {
        std::cerr << "[LOGISTIC GWAS ERROR] Metadata validation failed: " << err_msg << std::endl;
        return false;
    }
    sample_count_ = meta.sample_count;
    covariate_count_ = meta.covariate_count;
    metadata_original_variants_ = meta.original_variant_count;

    if (config_.max_variants == 0 && meta.retained_variant_count != static_cast<int64_t>(selected_indices_.size())) {
        std::cerr << "[LOGISTIC GWAS ERROR] Selected variant count (" << selected_indices_.size()
                  << ") differs from manifest retained_variant_count (" << meta.retained_variant_count << ")" << std::endl;
        return false;
    }

    std::cout << "[LOGISTIC GWAS] Loaded metadata:\n"
              << "  Samples (N):     " << sample_count_ << "\n"
              << "  Covariates (K):  " << covariate_count_ << "\n"
              << "  Retained SNPs:   " << total_variants_ << std::endl;
    return true;
}

bool LogisticGWASSolver::parse_variants_csv(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "[LOGISTIC GWAS ERROR] Cannot open variants.csv: " << path << std::endl;
        return false;
    }

    std::string line;
    // Read header line: variant_id,chromosome,position,ref,alt,maf_target
    if (!std::getline(file, line)) return false;

    variant_metadata_.clear();
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string token;
        VariantMetadataRecord meta;

        // 1: variant_id
        if (std::getline(ss, token, ',')) meta.id = token;
        // 2: chromosome
        if (std::getline(ss, token, ',')) meta.chromosome = std::stoi(token);
        // 3: position
        if (std::getline(ss, token, ',')) meta.position = std::stoll(token);

        variant_metadata_.push_back(meta);
    }
    return !variant_metadata_.empty();
}

bool LogisticGWASSolver::initialize() {
    auto start_init = std::chrono::high_resolution_clock::now();
    if (!load_metadata()) {
        return false;
    }

    if (sample_count_ <= covariate_count_ + 2) {
        std::cerr << "[LOGISTIC GWAS ERROR] Insufficient samples: N=" << sample_count_ 
                  << " <= K+2=" << (covariate_count_ + 2) << std::endl;
        return false;
    }

    initialization_wall_ms_ = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - start_init
    ).count();

    return true;
}

bool LogisticGWASSolver::run() {
#if !defined(__CUDACC__)
    std::cerr << "[LOGISTIC GWAS ERROR] Cannot execute GPU GWAS: nvcc compiler not available on this host.\n"
              << "  Execution deferred to lab workstation with NVIDIA GPU." << std::endl;
    return false;
#else
    auto start_total = std::chrono::high_resolution_clock::now();

    // 1. Initialize GPU context
    GpuContext gpu_context;
    if (!gpu_context.initialize(config_.device_id)) {
        std::cerr << "[LOGISTIC GWAS ERROR] Failed to initialize CUDA GPU context on device " 
                  << config_.device_id << std::endl;
        return false;
    }

    gpu_name_ = gpu_context.get_device_info().name;
    compute_capability_ = std::to_string(gpu_context.get_device_info().major) + "." + 
                          std::to_string(gpu_context.get_device_info().minor);

    int N = static_cast<int>(sample_count_);
    int K = static_cast<int>(covariate_count_);
    int P = K + 2; // Intercept + K covariates + 1 genotype

    if (P > MAX_LOGISTIC_PARAMS) {
        std::cerr << "[LOGISTIC GWAS ERROR] Parameters (P=" << P 
                  << ") exceed MAX_LOGISTIC_PARAMS (" << MAX_LOGISTIC_PARAMS << ")." << std::endl;
        return false;
    }

    // 2. Read staged covariates and binary phenotype
    auto start_read = std::chrono::high_resolution_clock::now();
    std::string cov_path = config_.preprocessed_dir + "/analysis_covariates.bin";
    std::string pheno_path = config_.preprocessed_dir + "/analysis_phenotype_binary.bin";

    std::vector<float> h_covariates;
    if (!gwas_io::read_covariates(cov_path, N, K, h_covariates)) {
        return false;
    }

    std::vector<float> h_phenotype;
    if (!gwas_io::read_phenotype(pheno_path, N, h_phenotype)) {
        return false;
    }
    file_read_wall_ms_ += std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - start_read
    ).count();

    // Validate binary phenotype: classes in {0, 1} and both present
    double case_count = 0.0;
    for (int i = 0; i < N; ++i) {
        float val = h_phenotype[i];
        if (val != 0.0f && val != 1.0f) {
            std::cerr << "[LOGISTIC GWAS ERROR] Non-binary phenotype value at index " << i << ": " << val << std::endl;
            return false;
        }
        case_count += val;
    }

    if (case_count == 0.0 || case_count == static_cast<double>(N)) {
        std::cerr << "[LOGISTIC GWAS ERROR] Single-class phenotype detected (all 0s or all 1s)." << std::endl;
        return false;
    }

    case_fraction_ = case_count / static_cast<double>(N);
    double init_alpha = std::log(case_fraction_ / (1.0 - case_fraction_));

    std::cout << "[LOGISTIC GWAS] Baseline binary trait: N=" << N 
              << ", Cases=" << static_cast<size_t>(case_count) 
              << " (" << std::fixed << std::setprecision(1) << (case_fraction_ * 100.0) 
              << "%), init_alpha=" << std::setprecision(4) << init_alpha << std::endl;

    h2d_gpu_ms_ = 0.0f;
    regression_kernel_gpu_ms_ = 0.0f;
    d2h_gpu_ms_ = 0.0f;

    // 3. Allocate device memory for covariates and phenotype
    DeviceBuffer<float> d_covariates(N * K);
    DeviceBuffer<float> d_y_binary(N);

    GpuTimer init_h2d_timer;
    init_h2d_timer.start();
    d_covariates.copy_from_host(h_covariates.data(), h_covariates.size());
    d_y_binary.copy_from_host(h_phenotype.data(), h_phenotype.size());
    init_h2d_timer.stop();
    h2d_gpu_ms_ += init_h2d_timer.elapsed_ms();

    // 4. Chunk Planning
    size_t chunk_size = config_.chunk_size;
    if (chunk_size == 0) {
        size_t free_vram = gpu_context.get_free_vram();
        ChunkPlan plan = ChunkPlanner::plan(total_variants_, N, K, free_vram, GWASModelType::LOGISTIC);
        chunk_size = plan.chunk_variants;
    }
    planned_chunk_size_ = chunk_size;

    size_t total_chunks = div_up(total_variants_, chunk_size);
    number_of_chunks_ = total_chunks;
    std::cout << "[LOGISTIC GWAS] Streaming scan: " << total_variants_ 
              << " variants in " << total_chunks << " chunks (chunk_size=" << chunk_size << ")..." << std::endl;

    // 5. Allocate chunk streaming device buffers
    DeviceBuffer<float> d_chunk_genotypes(chunk_size * N);
    DeviceBuffer<double> d_betas(chunk_size);
    DeviceBuffer<double> d_ses(chunk_size);
    DeviceBuffer<double> d_z_stats(chunk_size);
    DeviceBuffer<double> d_p_values(chunk_size);
    DeviceBuffer<double> d_odds_ratios(chunk_size);
    DeviceBuffer<int> d_converged(chunk_size);
    DeviceBuffer<int> d_iterations(chunk_size);
    DeviceBuffer<int> d_status_codes(chunk_size);

    std::vector<float> h_chunk_genotypes;
    std::vector<double> h_betas(chunk_size);
    std::vector<double> h_ses(chunk_size);
    std::vector<double> h_z_stats(chunk_size);
    std::vector<double> h_p_values(chunk_size);
    std::vector<double> h_odds_ratios(chunk_size);
    std::vector<int> h_converged(chunk_size);
    std::vector<int> h_iterations(chunk_size);
    std::vector<int> h_status_codes(chunk_size);

    results_.clear();
    results_.reserve(total_variants_);
    ok_variants_count_ = 0;
    separated_variants_count_ = 0;
    nonconverged_variants_count_ = 0;

    auto start_stream = std::chrono::high_resolution_clock::now();
    std::string genotypes_bin_path = config_.dataset_dir + "/genotypes.bin";
    size_t full_dataset_variants = variant_metadata_.size();

    // 6. Streaming loop over variant chunks
    for (size_t chunk_idx = 0; chunk_idx < total_chunks; ++chunk_idx) {
        size_t chunk_start = chunk_idx * chunk_size;
        size_t current_chunk_variants = std::min(chunk_size, total_variants_ - chunk_start);

        // Read genotype chunk directly from genotypes.bin
        auto start_chunk_read = std::chrono::high_resolution_clock::now();
        if (!gwas_io::read_genotype_chunk(
            genotypes_bin_path,
            selected_indices_,
            chunk_start,
            current_chunk_variants,
            N,
            full_dataset_variants,
            h_chunk_genotypes
        )) {
            std::cerr << "[LOGISTIC GWAS ERROR] Failed to read genotype chunk " << chunk_idx << std::endl;
            return false;
        }

        // Staging mean-imputation for any isolated missing values (NaN)
        for (size_t m_local = 0; m_local < current_chunk_variants; ++m_local) {
            float* v_ptr = h_chunk_genotypes.data() + m_local * N;
            double sum_valid = 0.0;
            size_t valid_count = 0;
            size_t missing_count = 0;

            for (int i = 0; i < N; ++i) {
                float val = v_ptr[i];
                if (std::isnan(val)) {
                    missing_count++;
                } else {
                    sum_valid += val;
                    valid_count++;
                }
            }

            if (missing_count > 0 && valid_count > 0) {
                float mean_val = static_cast<float>(sum_valid / valid_count);
                for (int i = 0; i < N; ++i) {
                    if (std::isnan(v_ptr[i])) {
                        v_ptr[i] = mean_val;
                    }
                }
            }
        }
        file_read_wall_ms_ += std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - start_chunk_read
        ).count();

        // Host to Device transfer
        GpuTimer chunk_h2d_timer;
        chunk_h2d_timer.start();
        d_chunk_genotypes.copy_from_host(h_chunk_genotypes.data(), current_chunk_variants * N);
        chunk_h2d_timer.stop();
        h2d_gpu_ms_ += chunk_h2d_timer.elapsed_ms();

        // Launch per-SNP IRLS Newton-Raphson kernel
        GpuTimer chunk_kernel_timer;
        chunk_kernel_timer.start();
        logistic_gwas_chunk_kernel<<<static_cast<int>(current_chunk_variants), 256>>>(
            d_chunk_genotypes.data(),
            d_covariates.data(),
            d_y_binary.data(),
            N,
            K,
            static_cast<int>(current_chunk_variants),
            init_alpha,
            config_.max_iterations,
            config_.tolerance,
            config_.loglik_tolerance,
            config_.score_tolerance,
            config_.extreme_param_thresh,
            config_.extreme_se_thresh,
            config_.min_genotype_var,
            d_betas.data(),
            d_ses.data(),
            d_z_stats.data(),
            d_p_values.data(),
            d_odds_ratios.data(),
            d_converged.data(),
            d_iterations.data(),
            d_status_codes.data()
        );
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaDeviceSynchronize());
        chunk_kernel_timer.stop();
        regression_kernel_gpu_ms_ += chunk_kernel_timer.elapsed_ms();

        // Device to Host transfer
        GpuTimer chunk_d2h_timer;
        chunk_d2h_timer.start();
        d_betas.copy_to_host(h_betas.data(), current_chunk_variants);
        d_ses.copy_to_host(h_ses.data(), current_chunk_variants);
        d_z_stats.copy_to_host(h_z_stats.data(), current_chunk_variants);
        d_p_values.copy_to_host(h_p_values.data(), current_chunk_variants);
        d_odds_ratios.copy_to_host(h_odds_ratios.data(), current_chunk_variants);
        d_converged.copy_to_host(h_converged.data(), current_chunk_variants);
        d_iterations.copy_to_host(h_iterations.data(), current_chunk_variants);
        d_status_codes.copy_to_host(h_status_codes.data(), current_chunk_variants);
        CUDA_CHECK(cudaDeviceSynchronize());
        chunk_d2h_timer.stop();
        d2h_gpu_ms_ += chunk_d2h_timer.elapsed_ms();

        // Record results in deterministic original order
        for (size_t m_local = 0; m_local < current_chunk_variants; ++m_local) {
            int64_t v_idx = selected_indices_[chunk_start + m_local];
            VariantLogisticResult res;
            res.variant_index = v_idx;

            if (static_cast<size_t>(v_idx) < variant_metadata_.size()) {
                res.variant_id = variant_metadata_[v_idx].id;
                res.chromosome = variant_metadata_[v_idx].chromosome;
                res.position = variant_metadata_[v_idx].position;
            } else {
                res.variant_id = "var_" + std::to_string(v_idx);
                res.chromosome = 1;
                res.position = 0;
            }

            res.sample_count = N;
            res.converged = (h_converged[m_local] != 0);
            res.iterations = h_iterations[m_local];
            res.status = logistic_status_code_to_string(h_status_codes[m_local]);

            if (h_status_codes[m_local] == STATUS_OK && res.converged) {
                res.effect_beta = h_betas[m_local];
                res.standard_error = h_ses[m_local];
                res.statistic = h_z_stats[m_local];
                res.p_value = h_p_values[m_local];
                res.odds_ratio = h_odds_ratios[m_local];
                ok_variants_count_++;
            } else {
                res.effect_beta = std::numeric_limits<double>::quiet_NaN();
                res.standard_error = std::numeric_limits<double>::quiet_NaN();
                res.statistic = std::numeric_limits<double>::quiet_NaN();
                res.p_value = std::numeric_limits<double>::quiet_NaN();
                res.odds_ratio = std::numeric_limits<double>::quiet_NaN();

                if (h_status_codes[m_local] == STATUS_SEPARATION) {
                    separated_variants_count_++;
                } else if (h_status_codes[m_local] == STATUS_NON_CONVERGENCE) {
                    nonconverged_variants_count_++;
                }
            }

            results_.push_back(res);
        }
    }

    auto end_stream = std::chrono::high_resolution_clock::now();
    execution_time_ms_ = std::chrono::duration<double, std::milli>(end_stream - start_stream).count();
    total_wall_ms_ = std::chrono::duration<double, std::milli>(end_stream - start_total).count();

    std::cout << "[LOGISTIC GWAS] Processing complete in " << execution_time_ms_ << " ms ("
              << ok_variants_count_ << " / " << total_variants_ << " OK variants, "
              << separated_variants_count_ << " separated, "
              << nonconverged_variants_count_ << " non-converged)." << std::endl;

    return true;
#endif
}

bool LogisticGWASSolver::write_results(const std::string& out_csv_path) const {
    if (results_.empty()) {
        std::cerr << "[LOGISTIC GWAS ERROR] No results to write." << std::endl;
        return false;
    }

    auto start_ser = std::chrono::high_resolution_clock::now();

    std::string tmp_path = out_csv_path + ".tmp";
    std::ofstream out(tmp_path);
    if (!out.is_open()) {
        std::cerr << "[LOGISTIC GWAS ERROR] Cannot open output file for writing: " << tmp_path << std::endl;
        return false;
    }

    // Header matching STATISTICAL_SPECIFICATION.md Section 7.1
    out << "variant_id,variant_index,chromosome,position,sample_count,"
        << "effect_beta,standard_error,statistic,p_value,odds_ratio,converged,iterations,status\n";

    out << std::setprecision(10) << std::scientific;

    for (const auto& res : results_) {
        out << res.variant_id << ","
            << res.variant_index << ","
            << res.chromosome << ","
            << res.position << ","
            << res.sample_count << ",";

        if (std::isnan(res.effect_beta)) {
            out << "NaN,";
        } else {
            out << res.effect_beta << ",";
        }

        if (std::isnan(res.standard_error)) {
            out << "NaN,";
        } else {
            out << res.standard_error << ",";
        }

        if (std::isnan(res.statistic)) {
            out << "NaN,";
        } else {
            out << res.statistic << ",";
        }

        if (std::isnan(res.p_value)) {
            out << "NaN,";
        } else {
            out << res.p_value << ",";
        }

        if (std::isnan(res.odds_ratio)) {
            out << "NaN,";
        } else {
            out << res.odds_ratio << ",";
        }

        out << (res.converged ? "true" : "false") << ","
            << res.iterations << ","
            << res.status << "\n";
    }

    out.flush();
    out.close();

    if (std::rename(tmp_path.c_str(), out_csv_path.c_str()) != 0) {
        std::cerr << "[LOGISTIC GWAS ERROR] Failed to atomically rename " 
                  << tmp_path << " to " << out_csv_path << std::endl;
        return false;
    }

    const_cast<LogisticGWASSolver*>(this)->serialization_wall_ms_ = 
        std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - start_ser).count();

    std::cout << "[LOGISTIC GWAS] Successfully serialized " << results_.size() 
              << " variant records to: " << out_csv_path 
              << " (serialization time: " << serialization_wall_ms_ << " ms)" << std::endl;
    return true;
}

bool LogisticGWASSolver::write_metrics_json(const std::string& out_json_path) const {
    if (out_json_path.empty()) return true;

    std::string tmp_path = out_json_path + ".tmp";
    std::ofstream out(tmp_path);
    if (!out.is_open()) {
        std::cerr << "[LOGISTIC GWAS ERROR] Cannot open metrics file for writing: " << tmp_path << std::endl;
        return false;
    }

    std::map<std::string, int> status_counts;
    for (const auto& res : results_) {
        status_counts[res.status]++;
    }

    size_t orig_count = (metadata_original_variants_ > 0 ? metadata_original_variants_ : variant_metadata_.size());
    size_t analyzed_count = results_.size();
    uint64_t genotype_bytes = static_cast<uint64_t>(analyzed_count) * sample_count_ * sizeof(float);

    out << "{\n";
    out << "  \"schema_version\": \"1.0\",\n";
    out << "  \"model\": \"logistic\",\n";
    out << "  \"device_index\": " << config_.device_id << ",\n";
    out << "  \"gpu_name\": \"" << gpu_name_ << "\",\n";
    out << "  \"compute_capability\": \"" << compute_capability_ << "\",\n";
    out << "  \"sample_count\": " << sample_count_ << ",\n";
    out << "  \"covariate_count\": " << covariate_count_ << ",\n";
    out << "  \"original_variant_count\": " << orig_count << ",\n";
    out << "  \"analyzed_variant_count\": " << analyzed_count << ",\n";
    out << "  \"genotype_bytes_analyzed\": " << genotype_bytes << ",\n";
    out << "  \"chunk_size\": " << planned_chunk_size_ << ",\n";
    out << "  \"number_of_chunks\": " << number_of_chunks_ << ",\n";
    out << std::fixed << std::setprecision(3);
    out << "  \"initialization_wall_ms\": " << initialization_wall_ms_ << ",\n";
    out << "  \"file_read_wall_ms\": " << file_read_wall_ms_ << ",\n";

    if (h2d_gpu_ms_ >= 0.0f) out << "  \"h2d_gpu_ms\": " << h2d_gpu_ms_ << ",\n";
    else out << "  \"h2d_gpu_ms\": null,\n";

    out << "  \"precomputation_gpu_ms\": null,\n"; // Logistic regression performs no separate QR pre-residualization

    if (regression_kernel_gpu_ms_ >= 0.0f) out << "  \"regression_kernel_gpu_ms\": " << regression_kernel_gpu_ms_ << ",\n";
    else out << "  \"regression_kernel_gpu_ms\": null,\n";

    if (d2h_gpu_ms_ >= 0.0f) out << "  \"d2h_gpu_ms\": " << d2h_gpu_ms_ << ",\n";
    else out << "  \"d2h_gpu_ms\": null,\n";

    out << "  \"serialization_wall_ms\": " << serialization_wall_ms_ << ",\n";
    out << "  \"total_wall_ms\": " << total_wall_ms_ << ",\n";
    out << "  \"successful_variants\": " << ok_variants_count_ << ",\n";
    out << "  \"failed_variants\": " << (analyzed_count >= ok_variants_count_ ? (analyzed_count - ok_variants_count_) : 0) << ",\n";
    out << "  \"status_counts\": {\n";
    size_t s_idx = 0;
    for (const auto& kv : status_counts) {
        out << "    \"" << kv.first << "\": " << kv.second;
        if (++s_idx < status_counts.size()) out << ",";
        out << "\n";
    }
    out << "  },\n";
    out << "  \"measurement_method\": \"cuda_events_and_chrono\"\n";
    out << "}\n";

    out.flush();
    out.close();

    if (std::rename(tmp_path.c_str(), out_json_path.c_str()) != 0) {
        std::cerr << "[LOGISTIC GWAS ERROR] Failed to atomically rename metrics JSON "
                  << tmp_path << " to " << out_json_path << std::endl;
        return false;
    }
    std::cout << "[LOGISTIC GWAS] Successfully serialized metrics JSON to: " << out_json_path << std::endl;
    return true;
}

} // namespace gwas
