/**
 * gpu_context.cu - Implementation of GPU Discovery & Context Management.
 */

#include "gpu_context.cuh"
#include <iomanip>

GpuContext::GpuContext()
    : initialized_(false), device_count_(0), active_device_id_(-1) {}

bool GpuContext::initialize(int target_device_id) {
    cudaError_t err = cudaGetDeviceCount(&device_count_);
    if (err != cudaSuccess || device_count_ <= 0) {
        std::cerr << "[GPU CONTEXT] No CUDA-capable device detected or driver unavailable: "
                  << cudaGetErrorString(err) << std::endl;
        initialized_ = false;
        device_count_ = 0;
        active_device_id_ = -1;
        return false;
    }

    if (target_device_id < 0 || target_device_id >= device_count_) {
        std::cerr << "[GPU CONTEXT] Invalid device ID " << target_device_id
                  << " requested. System has " << device_count_ << " device(s)." << std::endl;
        return false;
    }

    active_device_id_ = target_device_id;
    err = cudaSetDevice(active_device_id_);
    if (err != cudaSuccess) {
        std::cerr << "[GPU CONTEXT] Failed to set active CUDA device " << active_device_id_
                  << ": " << cudaGetErrorString(err) << std::endl;
        return false;
    }

    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, active_device_id_);
    if (err != cudaSuccess) {
        std::cerr << "[GPU CONTEXT] Failed to get device properties for device "
                  << active_device_id_ << ": " << cudaGetErrorString(err) << std::endl;
        return false;
    }

    active_device_info_.device_id = active_device_id_;
    active_device_info_.name = prop.name;
    active_device_info_.major = prop.major;
    active_device_info_.minor = prop.minor;
    active_device_info_.total_memory_bytes = prop.totalGlobalMem;
    active_device_info_.sm_count = prop.multiProcessorCount;
    active_device_info_.warp_size = prop.warpSize;
    active_device_info_.max_threads_per_block = prop.maxThreadsPerBlock;
    active_device_info_.shared_mem_per_block = prop.sharedMemPerBlock;
    active_device_info_.memory_clock_khz = prop.memoryClockRate;
    active_device_info_.memory_bus_width_bits = prop.memoryBusWidth;
    active_device_info_.ecc_enabled = (prop.ECCEnabled != 0);

    // sm_89 compatibility check (Ada Lovelace Compute Capability 8.9)
    active_device_info_.is_compliant_sm89 = (prop.major > 8 || (prop.major == 8 && prop.minor >= 9));

    // Poll current memory
    query_memory(active_device_info_.free_memory_bytes, active_device_info_.total_memory_bytes);

    initialized_ = true;
    return true;
}

bool GpuContext::query_memory(size_t& free_bytes, size_t& total_bytes) const {
    if (active_device_id_ < 0) return false;
    cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (err != cudaSuccess) {
        std::cerr << "[GPU CONTEXT] cudaMemGetInfo failed: " << cudaGetErrorString(err) << std::endl;
        return false;
    }
    return true;
}

size_t GpuContext::get_free_vram() const {
    size_t free_b = 0, total_b = 0;
    if (query_memory(free_b, total_b)) {
        return free_b;
    }
    return 0;
}

size_t GpuContext::get_total_vram() const {
    return active_device_info_.total_memory_bytes;
}

void GpuContext::synchronize() const {
    CUDA_CHECK_SYNC();
}

void GpuContext::print_summary(std::ostream& os) const {
    os << "=========================================================\n";
    os << " NVIDIA GPU Context & Hardware Discovery Summary\n";
    os << "=========================================================\n";
    if (!initialized_) {
        os << "[STATUS] GPU Context: NOT INITIALIZED (No device active)\n";
        os << "=========================================================\n";
        return;
    }

    size_t free_b = 0, total_b = 0;
    query_memory(free_b, total_b);

    os << "Active Device ID:        " << active_device_id_ << " of " << device_count_ << "\n";
    os << "GPU Model:               " << active_device_info_.name << "\n";
    os << "Compute Capability:      " << active_device_info_.major << "." << active_device_info_.minor << "\n";
    os << "sm_89 Compliant:         " << (active_device_info_.is_compliant_sm89 ? "[YES]" : "[NO - Warning: < 8.9]") << "\n";
    os << "Streaming Multiprocessors:" << active_device_info_.sm_count << "\n";
    os << "Total VRAM:              " << format_bytes(total_b) << "\n";
    os << "Current Free VRAM:       " << format_bytes(free_b) << " (" 
       << std::fixed << std::setprecision(1) << (100.0 * free_b / total_b) << "% free)\n";
    os << "Shared Mem per Block:    " << (active_device_info_.shared_mem_per_block / 1024.0) << " KB\n";
    os << "ECC Memory Enabled:      " << (active_device_info_.ecc_enabled ? "Yes" : "No") << "\n";
    os << "=========================================================\n";
}
