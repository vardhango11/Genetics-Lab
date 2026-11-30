#pragma once

/**
 * cuda_utils.cuh - Common CUDA Utilities, Error Checking, and Device Macros.
 *
 * Provides robust error checking for CUDA runtime, cuBLAS, cuSOLVER,
 * kernel launch verification, and inline device helper functions.
 */

#include <cstddef>
#include <cstdint>

#if __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#include <math_constants.h>
#else
// Minimal definitions for host-only C++17 compilation & syntax checking on non-CUDA hosts
typedef int cudaError_t;
constexpr int cudaSuccess = 0;
inline const char* cudaGetErrorString(cudaError_t) { return "CUDA runtime unavailable on host"; }
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
struct cudaDeviceProp {
    char name[256] = "Non-CUDA Host Environment";
    int major = 0;
    int minor = 0;
    size_t totalGlobalMem = 0;
    int multiProcessorCount = 0;
    int warpSize = 32;
    int maxThreadsPerBlock = 1024;
    size_t sharedMemPerBlock = 0;
    int memoryClockRate = 0;
    int memoryBusWidth = 0;
    int ECCEnabled = 0;
};
inline cudaError_t cudaGetLastError() { return 0; }
inline cudaError_t cudaDeviceSynchronize() { return 0; }
inline cudaError_t cudaGetDeviceCount(int* count) { if (count) *count = 0; return 0; }
inline cudaError_t cudaSetDevice(int) { return 0; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int) { return 0; }
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) { if (free_b) *free_b = 0; if (total_b) *total_b = 0; return 0; }
inline cudaError_t cudaMalloc(void**, size_t) { return 0; }
inline cudaError_t cudaMallocHost(void**, size_t) { return 0; }
inline cudaError_t cudaFree(void*) { return 0; }
inline cudaError_t cudaFreeHost(void*) { return 0; }
inline cudaError_t cudaEventCreate(cudaEvent_t*) { return 0; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return 0; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr) { return 0; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return 0; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { if (ms) *ms = 0.0f; return 0; }
inline cudaError_t cudaMemcpy(void*, const void*, size_t, int) { return 0; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t) { return 0; }
inline cudaError_t cudaMemset(void*, int, size_t) { return 0; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return 0; }
constexpr int cudaMemcpyHostToDevice = 1;
constexpr int cudaMemcpyDeviceToHost = 2;
constexpr int cudaMemcpyDeviceToDevice = 3;
#endif

#ifndef CUDART_NAN
#define CUDART_NAN (0.0 / 0.0)
#endif
#ifndef CUDART_NAN_F
#define CUDART_NAN_F (0.0f / 0.0f)
#endif

#if __has_include(<cusolverDn.h>)
#include <cusolverDn.h>
#else
typedef int cusolverStatus_t;
constexpr int CUSOLVER_STATUS_SUCCESS = 0;
typedef void* cusolverDnHandle_t;
inline cusolverStatus_t cusolverDnCreate(cusolverDnHandle_t*) { return 0; }
inline cusolverStatus_t cusolverDnDestroy(cusolverDnHandle_t) { return 0; }
#endif

#if __has_include(<cublas_v2.h>)
#include <cublas_v2.h>
#else
typedef int cublasStatus_t;
constexpr int CUBLAS_STATUS_SUCCESS = 0;
typedef void* cublasHandle_t;
inline cublasStatus_t cublasCreate_v2(cublasHandle_t*) { return 0; }
inline cublasStatus_t cublasDestroy_v2(cublasHandle_t) { return 0; }
#endif

#include <iostream>
#include <cstdlib>
#include <string>
#include <sstream>
#include <iomanip>
#include <cmath>

#if defined(__CUDACC__)
#define CUDA_HOST_DEVICE __host__ __device__
#define CUDA_DEVICE_INLINE __device__ __forceinline__
#else
#define CUDA_HOST_DEVICE
#define CUDA_DEVICE_INLINE inline
#endif

// Constants
constexpr int WARP_SIZE = 32;

/**
 * Standard CUDA Runtime error checking macro.
 * Evaluates the cudaError_t expression and prints detailed diagnostics upon failure.
 */
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            std::cerr << "[CUDA RUNTIME ERROR] " << __FILE__ << ":"            \
                      << __LINE__ << " in " << #call                          \
                      << " failed with code " << static_cast<int>(err)        \
                      << " (" << cudaGetErrorString(err) << ")" << std::endl; \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

/**
 * Macro to check for asynchronous kernel launch errors.
 */
#define CUDA_CHECK_LAST()                                                     \
    do {                                                                      \
        cudaError_t err = cudaGetLastError();                                 \
        if (err != cudaSuccess) {                                             \
            std::cerr << "[CUDA KERNEL LAUNCH ERROR] " << __FILE__ << ":"     \
                      << __LINE__ << ": " << cudaGetErrorString(err)          \
                      << " (code " << static_cast<int>(err) << ")"            \
                      << std::endl;                                           \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

/**
 * Macro to check for kernel execution errors via explicit device synchronization.
 */
#define CUDA_CHECK_SYNC()                                                     \
    do {                                                                      \
        cudaError_t err = cudaDeviceSynchronize();                            \
        if (err != cudaSuccess) {                                             \
            std::cerr << "[CUDA SYNC ERROR] " << __FILE__ << ":"              \
                      << __LINE__ << ": " << cudaGetErrorString(err)          \
                      << " (code " << static_cast<int>(err) << ")"            \
                      << std::endl;                                           \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

/**
 * Macro to check cuSOLVER status codes.
 */
#define CUSOLVER_CHECK(call)                                                  \
    do {                                                                      \
        cusolverStatus_t status = (call);                                     \
        if (status != CUSOLVER_STATUS_SUCCESS) {                              \
            std::cerr << "[CUSOLVER ERROR] " << __FILE__ << ":"               \
                      << __LINE__ << " in " << #call                          \
                      << " failed with status code "                          \
                      << static_cast<int>(status) << std::endl;               \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

/**
 * Macro to check cuBLAS status codes.
 */
#define CUBLAS_CHECK(call)                                                    \
    do {                                                                      \
        cublasStatus_t status = (call);                                       \
        if (status != CUBLAS_STATUS_SUCCESS) {                                \
            std::cerr << "[CUBLAS ERROR] " << __FILE__ << ":"                 \
                      << __LINE__ << " in " << #call                          \
                      << " failed with status code "                          \
                      << static_cast<int>(status) << std::endl;               \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

/**
 * Integer division rounding up: ceil(a / b)
 */
template <typename T>
CUDA_HOST_DEVICE constexpr T div_up(T a, T b) {
    return (a + b - 1) / b;
}

/**
 * Formats a byte quantity into human-readable string (B, KB, MB, GB).
 */
inline std::string format_bytes(size_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (bytes >= (1024ULL * 1024ULL * 1024ULL)) {
        oss << (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0)) << " GB";
    } else if (bytes >= (1024ULL * 1024ULL)) {
        oss << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MB";
    } else if (bytes >= 1024ULL) {
        oss << (static_cast<double>(bytes) / 1024.0) << " KB";
    } else {
        oss << bytes << " B";
    }
    return oss.str();
}

/**
 * Device-side finite check for float.
 */
CUDA_DEVICE_INLINE bool isfinite_device(float x) {
#if defined(__CUDACC__)
    return !isnan(x) && !isinf(x);
#else
    return std::isfinite(x);
#endif
}

/**
 * Device-side finite check for double.
 */
CUDA_DEVICE_INLINE bool isfinite_device(double x) {
#if defined(__CUDACC__)
    return !isnan(x) && !isinf(x);
#else
    return std::isfinite(x);
#endif
}
