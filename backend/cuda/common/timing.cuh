#pragma once

/**
 * timing.cuh - CUDA Event-Based Diagnostic & Profiling Timers.
 *
 * Implements high-resolution CUDA event timers measuring:
 *   - Host-to-Device (H2D) PCIe transfer time
 *   - GPU Device kernel execution time
 *   - Device-to-Host (D2H) PCIe transfer time
 *
 * Distinguishes device-side elapsed time (via cudaEventElapsedTime) from
 * host wall-clock time (via std::chrono::high_resolution_clock).
 */

#include "cuda_utils.cuh"
#include <chrono>
#include <string>
#include <iostream>
#include <iomanip>

class GpuTimer {
public:
    GpuTimer() : start_(nullptr), stop_(nullptr), recorded_start_(false), recorded_stop_(false) {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }

    ~GpuTimer() {
        if (start_ != nullptr) cudaEventDestroy(start_);
        if (stop_ != nullptr) cudaEventDestroy(stop_);
    }

    // Move-only
    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    GpuTimer(GpuTimer&& other) noexcept
        : start_(other.start_), stop_(other.stop_),
          recorded_start_(other.recorded_start_), recorded_stop_(other.recorded_stop_) {
        other.start_ = nullptr;
        other.stop_ = nullptr;
        other.recorded_start_ = false;
        other.recorded_stop_ = false;
    }

    GpuTimer& operator=(GpuTimer&& other) noexcept {
        if (this != &other) {
            if (start_ != nullptr) cudaEventDestroy(start_);
            if (stop_ != nullptr) cudaEventDestroy(stop_);
            start_ = other.start_;
            stop_ = other.stop_;
            recorded_start_ = other.recorded_start_;
            recorded_stop_ = other.recorded_stop_;
            other.start_ = nullptr;
            other.stop_ = nullptr;
            other.recorded_start_ = false;
            other.recorded_stop_ = false;
        }
        return *this;
    }

    void start(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(start_, stream));
        recorded_start_ = true;
        recorded_stop_ = false;
    }

    void stop(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(stop_, stream));
        recorded_stop_ = true;
    }

    /**
     * Synchronizes on the stop event and returns the elapsed time in milliseconds.
     */
    float elapsed_ms() const {
        if (!recorded_start_ || !recorded_stop_) {
            return 0.0f;
        }
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }

    float elapsed_seconds() const {
        return elapsed_ms() / 1000.0f;
    }

private:
    cudaEvent_t start_;
    cudaEvent_t stop_;
    bool recorded_start_;
    bool recorded_stop_;
};

/**
 * Multi-phase breakdown timer for GPU pipeline execution.
 */
struct GpuPipelineTimings {
    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;
    double host_wall_ms = 0.0f;

    float total_gpu_ms() const {
        return h2d_ms + kernel_ms + d2h_ms;
    }

    void print_summary(const std::string& label = "GPU Execution") const {
        std::cout << "--- " << label << " Timings ---\n"
                  << std::fixed << std::setprecision(3)
                  << "  Host-to-Device (H2D):  " << h2d_ms << " ms\n"
                  << "  Kernel Execution:      " << kernel_ms << " ms\n"
                  << "  Device-to-Host (D2H):  " << d2h_ms << " ms\n"
                  << "  Total GPU Active Time: " << total_gpu_ms() << " ms\n"
                  << "  Host Wall-Clock Time:  " << host_wall_ms << " ms\n"
                  << "----------------------------------------\n";
    }
};

/**
 * Host high-resolution wall clock timer.
 */
class HostWallTimer {
public:
    HostWallTimer() : start_time_(std::chrono::high_resolution_clock::now()) {}

    void restart() {
        start_time_ = std::chrono::high_resolution_clock::now();
    }

    double elapsed_ms() const {
        auto now = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> diff = now - start_time_;
        return diff.count();
    }

    double elapsed_seconds() const {
        return elapsed_ms() / 1000.0;
    }

private:
    std::chrono::time_point<std::chrono::high_resolution_clock> start_time_;
};
