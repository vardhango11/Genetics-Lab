/**
 * device_check.cu
 *
 * Minimal CUDA Diagnostic Utility for Privacy-Aware GPU-Based GWAS Prototype.
 * Environment diagnostic - verifies GPU device availability, compute capability,
 * total VRAM, and compatibility with the target NVIDIA RTX 2000 Ada Generation (sm_89).
 */

#include "common/cuda_utils.cuh"
#include "common/gpu_context.cuh"
#include <iostream>
#include <iomanip>

int main() {
    std::cout << "=========================================================\n";
    std::cout << " CUDA Hardware & Environment Diagnostic Utility\n";
    std::cout << " Privacy-Aware GPU-Based GWAS Research Prototype\n";
    std::cout << "=========================================================\n";

    GpuContext gpu;
    bool success = gpu.initialize(0);

    if (!success) {
        std::cerr << "[WARNING] No CUDA-capable GPU devices found or initialized.\n";
        return 2;
    }

    gpu.print_summary(std::cout);

    const GpuDeviceInfo& info = gpu.get_device_info();
    if (info.is_compliant_sm89) {
        std::cout << "[STATUS] Target GPU hardware verification passed (sm_89 compliant).\n";
        return 0;
    } else {
        std::cout << "[STATUS] Completed device query. Target sm_89 hardware not detected on default device.\n";
        return 0;
    }
}
