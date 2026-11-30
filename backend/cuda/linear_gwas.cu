#include "linear_gwas.cuh"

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
#include <cusolverDn.h>
#include "common/reductions.cuh"
#endif

namespace gwas {

#if defined(__CUDACC__)

// Maximum number of covariates supported in block shared memory
constexpr int MAX_COVARIATES_SHARED = 32;

/**
 * Kernel A: Constructs the double-precision nuisance design matrix Z = [1, C] on the GPU.
 * Stored in column-major layout for cuSOLVER compatibility.
 * Dimensions: N rows x P columns (where P = K + 1).
 */
__global__ void construct_nuisance_matrix_kernel(
    const float* __restrict__ d_C,
    double* __restrict__ d_Z,
    int N,
    int K
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        // Column 0: Intercept (1.0)
        d_Z[i] = 1.0;

        // Columns 1 to K: Covariates
        for (int k = 0; k < K; ++k) {
            // d_C is row-major (i * K + k), d_Z is column-major (i + (k + 1) * N)
            d_Z[i + (k + 1) * N] = static_cast<double>(d_C[i * K + k]);
        }
    }
}

/**
 * Kernel C: Phenotype Pre-Residualization on GPU.
 * Computes:
 *   a = Q^T y  (size P)
 *   y_r = y - Q a  (size N)
 *   S_yy = y_r^T y_r
 */
__global__ void phenotype_residualize_kernel(
    const double* __restrict__ d_Q,
    const float* __restrict__ d_y,
    double* __restrict__ d_y_r,
    double* __restrict__ d_Syy,
    int N,
    int P
) {
    __shared__ double s_a[MAX_COVARIATES_SHARED];
    __shared__ double s_scratch[32]; // for warp reductions

    // Phase 1: Compute a = Q^T y
    for (int j = 0; j < P; ++j) {
        double thread_acc = 0.0;
        for (int i = threadIdx.x; i < N; i += blockDim.x) {
            thread_acc += d_Q[i + j * N] * static_cast<double>(d_y[i]);
        }
        double total_aj = block_reduce_sum(thread_acc, s_scratch);
        if (threadIdx.x == 0) {
            s_a[j] = total_aj;
        }
        __syncthreads();
    }

    // Phase 2: Compute y_r = y - Q a and accumulate S_yy
    double thread_syy = 0.0;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        double proj = 0.0;
        for (int j = 0; j < P; ++j) {
            proj += d_Q[i + j * N] * s_a[j];
        }
        double yr = static_cast<double>(d_y[i]) - proj;
        d_y_r[i] = yr;
        thread_syy += yr * yr;
    }

    double total_syy = block_reduce_sum(thread_syy, s_scratch);
    if (threadIdx.x == 0) {
        *d_Syy = total_syy;
    }
}

/**
 * Kernel D-H: Per-SNP Frisch-Waugh-Lovell Association Kernel.
 *
 * Each thread block processes one variant m in the streamed chunk.
 * All 256 threads in the block cooperatively:
 *   1. Compute projection coordinates b_m = Q^T g_m.
 *   2. Compute residualized vector g_{m,r} = g_m - Q b_m on the fly in registers.
 *   3. Reduce S_gg, S_gy, mean(g), Var(g) with float64 accumulators.
 *   4. Check constant/collinear degeneracies.
 *   5. Compute effect beta = S_gy / S_gg, SSE = S_yy - beta * S_gy, df = N - K - 2.
 *   6. Compute standard error, Student's t statistic, and exact two-sided p-value.
 */
__global__ void linear_gwas_chunk_kernel(
    const float* __restrict__ d_chunk_genotypes,
    const double* __restrict__ d_Q,
    const double* __restrict__ d_y_r,
    double Syy,
    int N,
    int P,
    int chunk_variants,
    double collinear_tol,
    double min_genotype_var,
    double sse_tol,
    double* __restrict__ d_betas,
    double* __restrict__ d_ses,
    double* __restrict__ d_t_stats,
    double* __restrict__ d_p_values,
    int* __restrict__ d_status_codes
) {
    int m = blockIdx.x; // Variant index in current chunk
    if (m >= chunk_variants) return;

    const float* g_m = d_chunk_genotypes + static_cast<size_t>(m) * N;

    __shared__ double s_b[MAX_COVARIATES_SHARED];
    __shared__ double s_scratch[32];

    // Step 1: Compute b_m = Q^T g_m (P coordinates)
    for (int j = 0; j < P; ++j) {
        double acc_j = 0.0;
        for (int i = threadIdx.x; i < N; i += blockDim.x) {
            acc_j += d_Q[i + j * N] * static_cast<double>(g_m[i]);
        }
        double sum_j = block_reduce_sum(acc_j, s_scratch);
        if (threadIdx.x == 0) {
            s_b[j] = sum_j;
        }
        __syncthreads();
    }

    // Step 2: Compute residualized dot products and genotype summary statistics
    double acc_Sgg = 0.0;
    double acc_Sgy = 0.0;
    double acc_g_sum = 0.0;
    double acc_g_sq = 0.0;

    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        double g_raw = static_cast<double>(g_m[i]);
        double proj = 0.0;
        for (int j = 0; j < P; ++j) {
            proj += d_Q[i + j * N] * s_b[j];
        }
        double g_r = g_raw - proj;
        double yr = d_y_r[i];

        acc_Sgg += g_r * g_r;
        acc_Sgy += g_r * yr;
        acc_g_sum += g_raw;
        acc_g_sq += g_raw * g_raw;
    }

    // Parallel block reductions
    double Sgg = block_reduce_sum(acc_Sgg, s_scratch);
    __syncthreads();
    double Sgy = block_reduce_sum(acc_Sgy, s_scratch);
    __syncthreads();
    double g_sum = block_reduce_sum(acc_g_sum, s_scratch);
    __syncthreads();
    double g_sq = block_reduce_sum(acc_g_sq, s_scratch);

    // Step 3: Statistical inference on thread 0
    if (threadIdx.x == 0) {
        double dN = static_cast<double>(N);
        double g_var = (g_sq - (g_sum * g_sum) / dN) / (dN - 1.0);

        // Degeneracy Check 1: Monomorphic / Constant Genotype
        if (g_var < min_genotype_var || std::isnan(g_var)) {
            d_status_codes[m] = STATUS_CONSTANT_GENOTYPE;
            d_betas[m] = CUDART_NAN;
            d_ses[m] = CUDART_NAN;
            d_t_stats[m] = CUDART_NAN;
            d_p_values[m] = CUDART_NAN;
            return;
        }

        // Degeneracy Check 2: Collinear with Covariates (S_gg / (N * Var(g)) < tol)
        if (Sgg / (dN * g_var) < collinear_tol) {
            d_status_codes[m] = STATUS_COLLINEAR_GENOTYPE;
            d_betas[m] = CUDART_NAN;
            d_ses[m] = CUDART_NAN;
            d_t_stats[m] = CUDART_NAN;
            d_p_values[m] = CUDART_NAN;
            return;
        }

        // Numerical Safeguard: Ensure Sgg, Sgy, Syy are positive and finite before division
        if (Sgg <= 1e-12 || !isfinite_device(Sgg) || !isfinite_device(Sgy) || !isfinite_device(Syy)) {
            d_status_codes[m] = STATUS_NUMERIC_ERROR;
            d_betas[m] = CUDART_NAN;
            d_ses[m] = CUDART_NAN;
            d_t_stats[m] = CUDART_NAN;
            d_p_values[m] = CUDART_NAN;
            return;
        }

        // Regression coefficient
        double beta = Sgy / Sgg;
        if (!isfinite_device(beta)) {
            d_status_codes[m] = STATUS_NUMERIC_ERROR;
            d_betas[m] = CUDART_NAN;
            d_ses[m] = CUDART_NAN;
            d_t_stats[m] = CUDART_NAN;
            d_p_values[m] = CUDART_NAN;
            return;
        }

        // Residual Sum of Squares (SSE)
        double SSE = Syy - beta * Sgy;

        // Numerical Safeguard
        if (SSE < -sse_tol * Syy || !isfinite_device(SSE)) {
            // Significant negative residual variance indicates numerical breakdown
            d_status_codes[m] = STATUS_NUMERIC_ERROR;
            d_betas[m] = CUDART_NAN;
            d_ses[m] = CUDART_NAN;
            d_t_stats[m] = CUDART_NAN;
            d_p_values[m] = CUDART_NAN;
            return;
        }

        if (SSE < 0.0) {
            SSE = 0.0;
        }

        // Degrees of freedom: df = N - K - 2 = N - P - 1 (since P = K + 1)
        double df = dN - static_cast<double>(P) - 1.0;
        if (df <= 0.0 || !isfinite_device(df)) {
            d_status_codes[m] = STATUS_INSUFFICIENT_SAMPLES;
            d_betas[m] = CUDART_NAN;
            d_ses[m] = CUDART_NAN;
            d_t_stats[m] = CUDART_NAN;
            d_p_values[m] = CUDART_NAN;
            return;
        }

        double sigma2 = SSE / df;
        double se = std::sqrt(sigma2 / Sgg);
        if (!isfinite_device(se) || se <= 0.0) {
            d_status_codes[m] = STATUS_NUMERIC_ERROR;
            d_betas[m] = CUDART_NAN;
            d_ses[m] = CUDART_NAN;
            d_t_stats[m] = CUDART_NAN;
            d_p_values[m] = CUDART_NAN;
            return;
        }

        double t_stat = beta / se;
        if (!isfinite_device(t_stat)) {
            d_status_codes[m] = STATUS_NUMERIC_ERROR;
            d_betas[m] = CUDART_NAN;
            d_ses[m] = CUDART_NAN;
            d_t_stats[m] = CUDART_NAN;
            d_p_values[m] = CUDART_NAN;
            return;
        }

        double p_val = gwas_stats::student_t_pvalue(t_stat, df);
        if (!isfinite_device(p_val) || p_val < 0.0 || p_val > 1.0) {
            d_status_codes[m] = STATUS_NUMERIC_ERROR;
            d_betas[m] = CUDART_NAN;
            d_ses[m] = CUDART_NAN;
            d_t_stats[m] = CUDART_NAN;
            d_p_values[m] = CUDART_NAN;
            return;
        }

        d_status_codes[m] = STATUS_OK;
        d_betas[m] = beta;
        d_ses[m] = se;
        d_t_stats[m] = t_stat;
        d_p_values[m] = p_val;
    }
}

#endif // __CUDACC__

// =============================================================================
// LinearGWASSolver Implementation
// =============================================================================

LinearGWASSolver::LinearGWASSolver(const LinearGWASConfig& config)
    : config_(config) {}

LinearGWASSolver::~LinearGWASSolver() = default;

bool LinearGWASSolver::load_metadata() {
    // 1. Read selected variant indices (from preprocessing)
    std::string indices_path = config_.preprocessed_dir + "/selected_variant_indices.npy";
    if (!gwas_io::read_selected_variant_indices(indices_path, selected_indices_)) {
        std::cerr << "[LINEAR GWAS ERROR] Failed to load selected variant indices from " << indices_path << std::endl;
        return false;
    }

    if (config_.max_variants > 0 && selected_indices_.size() > config_.max_variants) {
        selected_indices_.resize(config_.max_variants);
    }
    total_variants_ = selected_indices_.size();

    // 2. Parse variants.csv to map variant indices to IDs and genomic coordinates
    std::string variants_csv_path = config_.dataset_dir + "/variants.csv";
    if (!parse_variants_csv(variants_csv_path)) {
        std::cerr << "[LINEAR GWAS ERROR] Failed to parse variants CSV from " << variants_csv_path << std::endl;
        return false;
    }

    // Validate that selected variant indices are strictly within [0, variant_metadata_.size() - 1]
    for (size_t i = 0; i < selected_indices_.size(); ++i) {
        int64_t v_idx = selected_indices_[i];
        if (v_idx < 0 || static_cast<size_t>(v_idx) >= variant_metadata_.size()) {
            std::cerr << "[LINEAR GWAS ERROR] Selected variant index out of bounds at entry " 
                      << i << ": index " << v_idx 
                      << " >= variants.csv count (" << variant_metadata_.size() << ")" << std::endl;
            return false;
        }
    }

    // 3. Validate dataset and preprocessing manifests and staged binary files
    gwas_io::DatasetMetadataSummary meta;
    std::string err_msg;
    if (!gwas_io::validate_manifest_and_staged_data(config_.dataset_dir, config_.preprocessed_dir, false, meta, err_msg)) {
        std::cerr << "[LINEAR GWAS ERROR] Metadata validation failed: " << err_msg << std::endl;
        return false;
    }
    sample_count_ = meta.sample_count;
    covariate_count_ = meta.covariate_count;
    metadata_original_variants_ = meta.original_variant_count;

    if (config_.max_variants == 0 && meta.retained_variant_count != static_cast<int64_t>(selected_indices_.size())) {
        std::cerr << "[LINEAR GWAS ERROR] Selected variant count (" << selected_indices_.size()
                  << ") differs from manifest retained_variant_count (" << meta.retained_variant_count << ")" << std::endl;
        return false;
    }

    std::cout << "[LINEAR GWAS] Loaded metadata:\n"
              << "  Samples (N):     " << sample_count_ << "\n"
              << "  Covariates (K):  " << covariate_count_ << "\n"
              << "  Retained SNPs:   " << total_variants_ << std::endl;
    return true;
}

bool LinearGWASSolver::parse_variants_csv(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "[LINEAR GWAS ERROR] Cannot open variants.csv: " << path << std::endl;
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
        VariantMeta meta;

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

bool LinearGWASSolver::initialize() {
    auto start_init = std::chrono::high_resolution_clock::now();
    if (!load_metadata()) {
        return false;
    }

    // Residual degrees of freedom check
    if (sample_count_ <= covariate_count_ + 2) {
        std::cerr << "[LINEAR GWAS ERROR] Insufficient samples: N=" << sample_count_ 
                  << " <= K+2=" << (covariate_count_ + 2) << std::endl;
        return false;
    }

    initialization_wall_ms_ = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - start_init
    ).count();

    return true;
}

bool LinearGWASSolver::run() {
#if !defined(__CUDACC__)
    std::cerr << "[LINEAR GWAS ERROR] Cannot execute GPU GWAS: nvcc compiler not available on this host.\n"
              << "  Execution deferred to lab workstation with NVIDIA GPU." << std::endl;
    return false;
#else
    auto start_total = std::chrono::high_resolution_clock::now();

    // 1. Initialize GPU context
    GpuContext gpu_context;
    if (!gpu_context.initialize(config_.device_id)) {
        std::cerr << "[LINEAR GWAS ERROR] Failed to initialize CUDA GPU context on device " 
                  << config_.device_id << std::endl;
        return false;
    }

    gpu_name_ = gpu_context.get_device_info().name;
    compute_capability_ = std::to_string(gpu_context.get_device_info().major) + "." + 
                          std::to_string(gpu_context.get_device_info().minor);

    int N = static_cast<int>(sample_count_);
    int K = static_cast<int>(covariate_count_);
    int P = K + 1; // Intercept + K covariates

    // Check against shared memory covariate limit
    if (P > MAX_COVARIATES_SHARED) {
        std::cerr << "[LINEAR GWAS ERROR] Number of parameters (P=" << P 
                  << ") exceeds kernel shared memory limit (" << MAX_COVARIATES_SHARED << ")." << std::endl;
        return false;
    }

    // 2. Read staged covariates and phenotype from host binary files
    auto start_read = std::chrono::high_resolution_clock::now();
    std::string cov_path = config_.preprocessed_dir + "/analysis_covariates.bin";
    std::string pheno_path = config_.preprocessed_dir + "/analysis_phenotype_continuous.bin";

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

    h2d_gpu_ms_ = 0.0f;
    regression_kernel_gpu_ms_ = 0.0f;
    d2h_gpu_ms_ = 0.0f;

    // 3. Allocate device memory for nuisance matrix and precomputation
    DeviceBuffer<float> d_covariates(N * K);
    DeviceBuffer<double> d_Z(static_cast<size_t>(N) * P); // Column-major [1, C]
    DeviceBuffer<float> d_y(N);
    DeviceBuffer<double> d_y_r(N);
    DeviceBuffer<double> d_Syy(1);

    GpuTimer init_h2d_timer;
    init_h2d_timer.start();
    d_covariates.copy_from_host(h_covariates.data(), h_covariates.size());
    d_y.copy_from_host(h_phenotype.data(), h_phenotype.size());
    init_h2d_timer.stop();
    h2d_gpu_ms_ += init_h2d_timer.elapsed_ms();

    GpuTimer precomp_timer;
    precomp_timer.start();
    auto start_precomp = std::chrono::high_resolution_clock::now();

    // Step A: Construct Nuisance Matrix Z = [1, C] on GPU
    int block_dim_cov = 256;
    int grid_dim_cov = div_up(N, block_dim_cov);
    construct_nuisance_matrix_kernel<<<grid_dim_cov, block_dim_cov>>>(
        d_covariates.data(),
        d_Z.data(),
        N,
        K
    );
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    // Step B: GPU QR Decomposition via cuSOLVER Dn
    cusolverDnHandle_t cusolver_handle = nullptr;
    CUSOLVER_CHECK(cusolverDnCreate(&cusolver_handle));

    DeviceBuffer<double> d_tau(P);
    DeviceBuffer<int> d_info(1);

    int lwork_geqrf = 0;
    CUSOLVER_CHECK(cusolverDnDgeqrf_bufferSize(
        cusolver_handle,
        N,
        P,
        d_Z.data(),
        N,
        &lwork_geqrf
    ));

    int lwork_orgqr = 0;
    CUSOLVER_CHECK(cusolverDnDorgqr_bufferSize(
        cusolver_handle,
        N,
        P,
        P,
        d_Z.data(),
        N,
        d_tau.data(),
        &lwork_orgqr
    ));

    int lwork = std::max(lwork_geqrf, lwork_orgqr);
    DeviceBuffer<double> d_work(lwork);

    // Factorize Z = Q R
    CUSOLVER_CHECK(cusolverDnDgeqrf(
        cusolver_handle,
        N,
        P,
        d_Z.data(),
        N,
        d_tau.data(),
        d_work.data(),
        lwork,
        d_info.data()
    ));
    CUDA_CHECK(cudaDeviceSynchronize());

    int h_info = 0;
    d_info.copy_to_host(&h_info, 1);
    if (h_info != 0) {
        std::cerr << "[LINEAR GWAS ERROR] cuSOLVER Dgeqrf failed with info = " << h_info << std::endl;
        cusolverDnDestroy(cusolver_handle);
        return false;
    }

    // Rank deficiency check on R diagonal
    std::vector<double> h_Z_diag(P);
    for (int j = 0; j < P; ++j) {
        // In column-major N x P, R(j, j) is at index j + j * N
        double r_jj = 0.0;
        CUDA_CHECK(cudaMemcpy(&r_jj, d_Z.data() + (j + j * N), sizeof(double), cudaMemcpyDeviceToHost));
        if (std::fabs(r_jj) <= config_.rank_tol) {
            std::cerr << "[LINEAR GWAS ERROR] Rank deficient nuisance matrix: |R(" 
                      << j << "," << j << ")| = " << std::fabs(r_jj) 
                      << " <= tol (" << config_.rank_tol << ")" << std::endl;
            cusolverDnDestroy(cusolver_handle);
            return false;
        }
    }

    // Generate explicit orthonormal Q in d_Z
    CUSOLVER_CHECK(cusolverDnDorgqr(
        cusolver_handle,
        N,
        P,
        P,
        d_Z.data(),
        N,
        d_tau.data(),
        d_work.data(),
        lwork,
        d_info.data()
    ));
    CUDA_CHECK(cudaDeviceSynchronize());

    int h_orgqr_info = 0;
    d_info.copy_to_host(&h_orgqr_info, 1);
    if (h_orgqr_info != 0) {
        std::cerr << "[LINEAR GWAS ERROR] cuSOLVER Dorgqr failed with info = " << h_orgqr_info << std::endl;
        cusolverDnDestroy(cusolver_handle);
        return false;
    }
    cusolverDnDestroy(cusolver_handle);

    // Step C: Phenotype Pre-Residualization on GPU
    phenotype_residualize_kernel<<<1, 256>>>(
        d_Z.data(), // d_Z now contains orthonormal Q
        d_y.data(),
        d_y_r.data(),
        d_Syy.data(),
        N,
        P
    );
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    double h_Syy = 0.0;
    d_Syy.copy_to_host(&h_Syy, 1);
    if (h_Syy <= 0.0 || std::isnan(h_Syy)) {
        std::cerr << "[LINEAR GWAS ERROR] Invalid residual phenotype sum of squares Syy = " 
                  << h_Syy << std::endl;
        return false;
    }

    precomp_timer.stop();
    precomputation_time_ms_ = precomp_timer.elapsed_ms();
    auto end_precomp = std::chrono::high_resolution_clock::now();
    std::cout << "[LINEAR GWAS] GPU QR decomposition and phenotype residualization complete in "
              << precomputation_time_ms_ << " ms. (Syy = " << h_Syy << ")" << std::endl;

    // 4. Chunk Planning
    size_t chunk_size = config_.chunk_size;
    if (chunk_size == 0) {
        size_t free_vram = gpu_context.get_free_vram();
        ChunkPlan plan = ChunkPlanner::plan(total_variants_, N, K, free_vram, GWASModelType::LINEAR);
        chunk_size = plan.chunk_variants;
    }
    planned_chunk_size_ = chunk_size;

    size_t total_chunks = div_up(total_variants_, chunk_size);
    number_of_chunks_ = total_chunks;
    std::cout << "[LINEAR GWAS] Streaming scan: " << total_variants_ 
              << " variants in " << total_chunks << " chunks (chunk_size=" << chunk_size << ")..." << std::endl;

    // 5. Allocate chunk streaming buffers
    DeviceBuffer<float> d_chunk_genotypes(chunk_size * N);
    DeviceBuffer<double> d_betas(chunk_size);
    DeviceBuffer<double> d_ses(chunk_size);
    DeviceBuffer<double> d_t_stats(chunk_size);
    DeviceBuffer<double> d_p_values(chunk_size);
    DeviceBuffer<int> d_status_codes(chunk_size);

    std::vector<float> h_chunk_genotypes;
    std::vector<double> h_betas(chunk_size);
    std::vector<double> h_ses(chunk_size);
    std::vector<double> h_t_stats(chunk_size);
    std::vector<double> h_p_values(chunk_size);
    std::vector<int> h_status_codes(chunk_size);

    results_.clear();
    results_.reserve(total_variants_);
    ok_variants_count_ = 0;

    auto start_stream = std::chrono::high_resolution_clock::now();

    // 6. Streaming loop over variant chunks
    std::string genotypes_bin_path = config_.dataset_dir + "/genotypes.bin";
    size_t full_dataset_variants = variant_metadata_.size();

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
            std::cerr << "[LINEAR GWAS ERROR] Failed to read genotype chunk " << chunk_idx << std::endl;
            return false;
        }

        // Staging mean-imputation for any isolated missing values (NaN)
        for (size_t m = 0; m < current_chunk_variants; ++m) {
            float* v_ptr = h_chunk_genotypes.data() + m * N;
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

        // Launch per-SNP FWL kernel
        GpuTimer chunk_kernel_timer;
        chunk_kernel_timer.start();
        linear_gwas_chunk_kernel<<<static_cast<int>(current_chunk_variants), 256>>>(
            d_chunk_genotypes.data(),
            d_Z.data(),
            d_y_r.data(),
            h_Syy,
            N,
            P,
            static_cast<int>(current_chunk_variants),
            config_.collinear_tol,
            config_.min_genotype_var,
            config_.sse_tol,
            d_betas.data(),
            d_ses.data(),
            d_t_stats.data(),
            d_p_values.data(),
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
        d_t_stats.copy_to_host(h_t_stats.data(), current_chunk_variants);
        d_p_values.copy_to_host(h_p_values.data(), current_chunk_variants);
        d_status_codes.copy_to_host(h_status_codes.data(), current_chunk_variants);
        CUDA_CHECK(cudaDeviceSynchronize());
        chunk_d2h_timer.stop();
        d2h_gpu_ms_ += chunk_d2h_timer.elapsed_ms();

        // Record results in deterministic original order
        for (size_t m = 0; m < current_chunk_variants; ++m) {
            int64_t v_idx = selected_indices_[chunk_start + m];
            VariantLinearResult res;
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
            res.status = status_code_to_string(h_status_codes[m]);

            if (h_status_codes[m] == STATUS_OK) {
                res.effect_beta = h_betas[m];
                res.standard_error = h_ses[m];
                res.statistic = h_t_stats[m];
                res.p_value = h_p_values[m];
                ok_variants_count_++;
            } else {
                res.effect_beta = std::numeric_limits<double>::quiet_NaN();
                res.standard_error = std::numeric_limits<double>::quiet_NaN();
                res.statistic = std::numeric_limits<double>::quiet_NaN();
                res.p_value = std::numeric_limits<double>::quiet_NaN();
            }

            results_.push_back(res);
        }
    }

    auto end_stream = std::chrono::high_resolution_clock::now();
    streaming_time_ms_ = std::chrono::duration<double, std::milli>(end_stream - start_stream).count();
    total_wall_ms_ = std::chrono::duration<double, std::milli>(end_stream - start_total).count();

    std::cout << "[LINEAR GWAS] Processing complete in " << streaming_time_ms_ << " ms ("
              << ok_variants_count_ << " / " << total_variants_ << " OK variants)." << std::endl;

    return true;
#endif
}

bool LinearGWASSolver::write_results(const std::string& out_csv_path) const {
    if (results_.empty()) {
        std::cerr << "[LINEAR GWAS ERROR] No results to write." << std::endl;
        return false;
    }

    auto start_ser = std::chrono::high_resolution_clock::now();

    // Write to a temporary file first, then atomically rename
    std::string tmp_path = out_csv_path + ".tmp";
    std::ofstream out(tmp_path);
    if (!out.is_open()) {
        std::cerr << "[LINEAR GWAS ERROR] Cannot open output file for writing: " << tmp_path << std::endl;
        return false;
    }

    // Header exactly matching STATISTICAL_SPECIFICATION.md
    out << "variant_id,variant_index,chromosome,position,sample_count,"
        << "effect_beta,standard_error,statistic,p_value,status\n";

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

        out << res.status << "\n";
    }

    out.flush();
    out.close();

    // Atomic rename
    if (std::rename(tmp_path.c_str(), out_csv_path.c_str()) != 0) {
        std::cerr << "[LINEAR GWAS ERROR] Failed to atomically rename " 
                  << tmp_path << " to " << out_csv_path << std::endl;
        return false;
    }

    const_cast<LinearGWASSolver*>(this)->serialization_wall_ms_ = 
        std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - start_ser).count();

    std::cout << "[LINEAR GWAS] Successfully serialized " << results_.size() 
              << " variant records to: " << out_csv_path 
              << " (serialization time: " << serialization_wall_ms_ << " ms)" << std::endl;
    return true;
}

bool LinearGWASSolver::write_metrics_json(const std::string& out_json_path) const {
    if (out_json_path.empty()) return true;

    std::string tmp_path = out_json_path + ".tmp";
    std::ofstream out(tmp_path);
    if (!out.is_open()) {
        std::cerr << "[LINEAR GWAS ERROR] Cannot open metrics file for writing: " << tmp_path << std::endl;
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
    out << "  \"model\": \"linear\",\n";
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

    if (precomputation_time_ms_ >= 0.0) out << "  \"precomputation_gpu_ms\": " << precomputation_time_ms_ << ",\n";
    else out << "  \"precomputation_gpu_ms\": null,\n";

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
        std::cerr << "[LINEAR GWAS ERROR] Failed to atomically rename metrics JSON "
                  << tmp_path << " to " << out_json_path << std::endl;
        return false;
    }
    std::cout << "[LINEAR GWAS] Successfully serialized metrics JSON to: " << out_json_path << std::endl;
    return true;
}

} // namespace gwas
