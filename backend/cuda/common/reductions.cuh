#pragma once

/**
 * reductions.cuh - GPU Parallel Reduction Primitives & Numerically Stable Accumulators.
 *
 * Implements high-throughput warp shuffle reductions (__shfl_down_sync)
 * and block-level shared memory reductions for dot products (S_gg, S_gy, S_yy)
 * and matrix products, using float32 inputs with float64 accumulation registers.
 */

#include "cuda_utils.cuh"

/**
 * Warp-level parallel reduction for double precision.
 * Sums values across all 32 threads in a warp using register shuffles.
 */
CUDA_DEVICE_INLINE double warp_reduce_sum(double val) {
#if defined(__CUDACC__)
    unsigned int mask = 0xffffffff;
    val += __shfl_down_sync(mask, val, 16);
    val += __shfl_down_sync(mask, val, 8);
    val += __shfl_down_sync(mask, val, 4);
    val += __shfl_down_sync(mask, val, 2);
    val += __shfl_down_sync(mask, val, 1);
#endif
    return val;
}

/**
 * Warp-level parallel reduction for single precision.
 */
CUDA_DEVICE_INLINE float warp_reduce_sum(float val) {
#if defined(__CUDACC__)
    unsigned int mask = 0xffffffff;
    val += __shfl_down_sync(mask, val, 16);
    val += __shfl_down_sync(mask, val, 8);
    val += __shfl_down_sync(mask, val, 4);
    val += __shfl_down_sync(mask, val, 2);
    val += __shfl_down_sync(mask, val, 1);
#endif
    return val;
}

/**
 * Block-level parallel reduction for double precision.
 * Combines warp-level shuffle reductions with shared memory across warps.
 *
 * @param val Thread's initial partial sum
 * @param shared_storage Shared memory array of size at least (blockDim.x / 32) doubles
 * @return Total block sum (valid on thread 0 only)
 */
CUDA_DEVICE_INLINE double block_reduce_sum(double val, double* shared_storage) {
#if defined(__CUDACC__)
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    // 1. Warp-level reduction
    val = warp_reduce_sum(val);

    // 2. Write warp sum to shared memory (lane 0 only)
    if (lane == 0) {
        shared_storage[wid] = val;
    }
    __syncthreads();

    // 3. First warp reads from shared memory and reduces
    int num_warps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
    val = (threadIdx.x < num_warps) ? shared_storage[lane] : 0.0;

    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
#endif
    return val;
}

/**
 * Device-side dot product reduction helper:
 * Computes S_xy = sum(x[i] * y[i]) for sample vectors of length N
 * with float32 inputs and float64 accumulator.
 */
CUDA_DEVICE_INLINE double compute_thread_dot_product(
    const float* __restrict__ x,
    const float* __restrict__ y,
    int n_samples
) {
    double thread_acc = 0.0;
#if defined(__CUDACC__)
    for (int i = threadIdx.x; i < n_samples; i += blockDim.x) {
        double xi = static_cast<double>(x[i]);
        double yi = static_cast<double>(y[i]);
        thread_acc += xi * yi;
    }
#else
    for (int i = 0; i < n_samples; ++i) {
        thread_acc += static_cast<double>(x[i]) * static_cast<double>(y[i]);
    }
#endif
    return thread_acc;
}

/**
 * Device-side sum-of-squares reduction helper:
 * Computes S_xx = sum(x[i]^2) for sample vectors of length N
 * with float32 inputs and float64 accumulator.
 */
CUDA_DEVICE_INLINE double compute_thread_sum_squares(
    const float* __restrict__ x,
    int n_samples
) {
    double thread_acc = 0.0;
#if defined(__CUDACC__)
    for (int i = threadIdx.x; i < n_samples; i += blockDim.x) {
        double xi = static_cast<double>(x[i]);
        thread_acc += xi * xi;
    }
#else
    for (int i = 0; i < n_samples; ++i) {
        double xi = static_cast<double>(x[i]);
        thread_acc += xi * xi;
    }
#endif
    return thread_acc;
}
