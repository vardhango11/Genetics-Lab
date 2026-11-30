#pragma once

/**
 * gpu_context.cuh - GPU Hardware Discovery, Context Initialization & Memory Query.
 *
 * Provides safe device selection, runtime VRAM polling, and hardware capability
 * diagnostics for the target NVIDIA RTX 2000 Ada Generation (sm_89).
 */

#include "cuda_utils.cuh"
#include <string>
#include <vector>
#include <iostream>

struct GpuDeviceInfo {
    int device_id = -1;
    std::string name = "Unknown";
    int major = 0;
    int minor = 0;
    size_t total_memory_bytes = 0;
    size_t free_memory_bytes = 0;
    int sm_count = 0;
    int warp_size = 32;
    int max_threads_per_block = 1024;
    size_t shared_mem_per_block = 0;
    int memory_clock_khz = 0;
    int memory_bus_width_bits = 0;
    bool ecc_enabled = false;
    bool is_compliant_sm89 = false;
};

class GpuContext {
public:
    GpuContext();
    ~GpuContext() = default;

    // Disallow copy
    GpuContext(const GpuContext&) = delete;
    GpuContext& operator=(const GpuContext&) = delete;

    // Allow move
    GpuContext(GpuContext&&) noexcept = default;
    GpuContext& operator=(GpuContext&&) noexcept = default;

    /**
     * Initializes the GPU context on the specified device.
     * Returns true if a compatible CUDA device was found and selected.
     */
    bool initialize(int target_device_id = 0);

    /**
     * Queries currently available (free) and total VRAM in bytes.
     */
    bool query_memory(size_t& free_bytes, size_t& total_bytes) const;

    size_t get_free_vram() const;
    size_t get_total_vram() const;

    int get_device_count() const { return device_count_; }
    int get_active_device_id() const { return active_device_id_; }
    const GpuDeviceInfo& get_device_info() const { return active_device_info_; }
    bool is_initialized() const { return initialized_; }

    /**
     * Prints a formatted diagnostic summary table to the given output stream.
     */
    void print_summary(std::ostream& os = std::cout) const;

    /**
     * Synchronizes the active device.
     */
    void synchronize() const;

private:
    bool initialized_;
    int device_count_;
    int active_device_id_;
    GpuDeviceInfo active_device_info_;
};
