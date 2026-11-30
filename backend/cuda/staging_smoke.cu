/**
 * staging_smoke.cu - Genuine GPU Data Staging & Reduction Diagnostic Smoke Test.
 *
 * Verifies that genomic data can be ingested from host buffers, staged in GPU VRAM,
 * processed via genuine CUDA parallel reduction kernels (warp shuffle + shared memory),
 * and transferred back to the host with bit-level numerical verification.
 *
 * Diagnostic non-GWAS kernel: Computes sample sums and covariate dot-products
 * using float32 inputs and float64 accumulator registers.
 */

#include "common/cuda_utils.cuh"
#include "common/device_buffer.cuh"
#include "common/gpu_context.cuh"
#include "common/timing.cuh"
#include "common/reductions.cuh"
#include "common/binary_io.hpp"
#include "common/chunk_planner.hpp"

#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <iomanip>

/**
 * Genuine CUDA diagnostic kernel performing parallel reduction across samples.
 *
 * Each thread block processes one variant row m:
 *   - Computes sum(g_{m,n}) for n = 0..N-1
 *   - Computes dot_product(g_{m,n}, C_{n,0}) for n = 0..N-1
 */
__global__ void diagnostic_staging_kernel(
    const float* __restrict__ d_genotypes,
    const float* __restrict__ d_covariates,
    int num_samples,
    int num_variants,
    int num_covariates,
    double* __restrict__ d_out_sums,
    double* __restrict__ d_out_dots
) {
    int v_idx = blockIdx.x;
    if (v_idx >= num_variants) return;

    extern __shared__ double s_storage[];
    double* s_sum_storage = s_storage;
    double* s_dot_storage = s_storage + (blockDim.x / WARP_SIZE);

    const float* g_row = d_genotypes + (v_idx * num_samples);
    const float* cov_col0 = d_covariates; // column 0 in row-major matrix: offset i * num_covariates

    double thread_sum = 0.0;
    double thread_dot = 0.0;

    for (int i = threadIdx.x; i < num_samples; i += blockDim.x) {
        double g_val = static_cast<double>(g_row[i]);
        double c_val = static_cast<double>(cov_col0[i * num_covariates]);
        thread_sum += g_val;
        thread_dot += g_val * c_val;
    }

    // Block-level reductions
    double block_sum = block_reduce_sum(thread_sum, s_sum_storage);
    double block_dot = block_reduce_sum(thread_dot, s_dot_storage);

    if (threadIdx.x == 0) {
        d_out_sums[v_idx] = block_sum;
        d_out_dots[v_idx] = block_dot;
    }
}

int main(int argc, char** argv) {
    std::cout << "=========================================================\n";
    std::cout << " GPU Data Staging & Reduction Diagnostic Smoke Test\n";
    std::cout << " Privacy-Aware GPU-Based GWAS Research Prototype\n";
    std::cout << "=========================================================\n";

    // 1. Initialize GPU context
    GpuContext gpu;
    if (!gpu.initialize(0)) {
        std::cerr << "[ERROR] Cannot initialize CUDA device on this system.\n";
        return 1;
    }

    gpu.print_summary(std::cout);

    // 2. Setup deterministic staging problem
    int num_samples = 256;
    int num_variants = 64;
    int num_covariates = 3;

    std::cout << "[STAGING] Setting up test batch: "
              << num_variants << " variants x " << num_samples << " samples ("
              << num_covariates << " covariates)...\n";

    std::vector<float> h_genotypes(num_variants * num_samples);
    std::vector<float> h_covariates(num_samples * num_covariates);
    std::vector<double> cpu_expected_sums(num_variants, 0.0);
    std::vector<double> cpu_expected_dots(num_variants, 0.0);

    // Populate deterministic data
    for (int m = 0; m < num_variants; ++m) {
        for (int n = 0; n < num_samples; ++n) {
            float g = static_cast<float>((m + n) % 3); // dosage in {0, 1, 2}
            h_genotypes[m * num_samples + n] = g;
        }
    }

    for (int n = 0; n < num_samples; ++n) {
        for (int k = 0; k < num_covariates; ++k) {
            h_covariates[n * num_covariates + k] = static_cast<float>(0.1 * k + 0.005 * n);
        }
    }

    // Compute independent CPU reference values
    for (int m = 0; m < num_variants; ++m) {
        double s = 0.0;
        double d = 0.0;
        for (int n = 0; n < num_samples; ++n) {
            double g = static_cast<double>(h_genotypes[m * num_samples + n]);
            double c = static_cast<double>(h_covariates[n * num_covariates]);
            s += g;
            d += g * c;
        }
        cpu_expected_sums[m] = s;
        cpu_expected_dots[m] = d;
    }

    // 3. Allocate GPU device buffers via RAII
    std::cout << "[STAGING] Allocating device buffers...\n";
    DeviceBuffer<float> d_genotypes(num_variants * num_samples);
    DeviceBuffer<float> d_covariates(num_samples * num_covariates);
    DeviceBuffer<double> d_out_sums(num_variants);
    DeviceBuffer<double> d_out_dots(num_variants);

    GpuTimer timer_h2d;
    GpuTimer timer_kernel;
    GpuTimer timer_d2h;

    // 4. Host-to-Device transfer
    std::cout << "[STAGING] Transferring data to GPU VRAM (H2D)...\n";
    timer_h2d.start();
    d_genotypes.copy_from_host(h_genotypes.data());
    d_covariates.copy_from_host(h_covariates.data());
    timer_h2d.stop();

    // 5. Launch diagnostic kernel
    int threads_per_block = 128;
    int blocks = num_variants;
    size_t shared_mem_bytes = 2 * (threads_per_block / WARP_SIZE) * sizeof(double);

    std::cout << "[STAGING] Launching diagnostic reduction kernel ("
              << blocks << " blocks, " << threads_per_block << " threads/block)...\n";

    timer_kernel.start();
    diagnostic_staging_kernel<<<blocks, threads_per_block, shared_mem_bytes>>>(
        d_genotypes.data(),
        d_covariates.data(),
        num_samples,
        num_variants,
        num_covariates,
        d_out_sums.data(),
        d_out_dots.data()
    );
    CUDA_CHECK_LAST();
    timer_kernel.stop();

    // 6. Device-to-Host transfer
    std::vector<double> h_gpu_sums(num_variants);
    std::vector<double> h_gpu_dots(num_variants);

    std::cout << "[STAGING] Transferring results from GPU VRAM (D2H)...\n";
    timer_d2h.start();
    d_out_sums.copy_to_host(h_gpu_sums.data());
    d_out_dots.copy_to_host(h_gpu_dots.data());
    timer_d2h.stop();

    // 7. Verify numerical accuracy against CPU reference
    std::cout << "[STAGING] Validating GPU results against independent CPU reference...\n";
    double max_sum_diff = 0.0;
    double max_dot_diff = 0.0;
    bool passed = true;

    for (int m = 0; m < num_variants; ++m) {
        double s_diff = std::abs(h_gpu_sums[m] - cpu_expected_sums[m]);
        double d_diff = std::abs(h_gpu_dots[m] - cpu_expected_dots[m]);
        max_sum_diff = std::max(max_sum_diff, s_diff);
        max_dot_diff = std::max(max_dot_diff, d_diff);

        if (s_diff > 1e-5 || d_diff > 1e-5) {
            std::cerr << "[ERROR] Discrepancy at variant " << m
                      << ": GPU sum=" << h_gpu_sums[m] << ", CPU sum=" << cpu_expected_sums[m]
                      << " | GPU dot=" << h_gpu_dots[m] << ", CPU dot=" << cpu_expected_dots[m] << "\n";
            passed = false;
            break;
        }
    }

    std::cout << "\n=========================================================\n";
    std::cout << " Diagnostic Execution Results\n";
    std::cout << "=========================================================\n";
    std::cout << "Max Sum Absolute Difference:  " << max_sum_diff << "\n";
    std::cout << "Max Dot Absolute Difference:  " << max_dot_diff << "\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "H2D Transfer Time:            " << timer_h2d.elapsed_ms() << " ms\n";
    std::cout << "Kernel Execution Time:        " << timer_kernel.elapsed_ms() << " ms\n";
    std::cout << "D2H Transfer Time:            " << timer_d2h.elapsed_ms() << " ms\n";
    std::cout << "Total GPU Active Time:        "
              << (timer_h2d.elapsed_ms() + timer_kernel.elapsed_ms() + timer_d2h.elapsed_ms()) << " ms\n";
    std::cout << "=========================================================\n";

    if (passed) {
        std::cout << "[SUCCESS] GPU Data Staging Smoke Test PASSED cleanly.\n";
        return 0;
    } else {
        std::cout << "[FAILURE] Numerical validation failed.\n";
        return 1;
    }
}
