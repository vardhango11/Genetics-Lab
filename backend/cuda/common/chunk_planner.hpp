#pragma once

/**
 * chunk_planner.hpp - Memory-Aware GPU Variant Chunk Planning Engine.
 *
 * Dynamically computes safe variant chunk sizes (B_var) based on:
 *   - Runtime available VRAM (queried from cudaMemGetInfo)
 *   - Sample count (N) and non-genetic covariate count (K)
 *   - Configurable safety headroom reserve (default: 20%)
 *   - Fixed device allocations (covariates, Q/R factors, phenotypes)
 *   - Per-variant dynamic working buffers and result arrays
 *
 * Avoids hardcoding sample sizes or unverified static memory limits.
 */

#include "cuda_utils.cuh"
#include <cstddef>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <string>

enum class GWASModelType {
    LINEAR,
    LOGISTIC
};

struct ChunkPlan {
    size_t chunk_variants = 0;
    size_t total_variants = 0;
    size_t num_chunks = 0;
    size_t sample_count = 0;
    size_t covariate_count = 0;

    size_t available_vram_bytes = 0;
    size_t safety_reserve_bytes = 0;
    size_t fixed_memory_bytes = 0;
    size_t dynamic_memory_per_chunk_bytes = 0;
    size_t peak_device_usage_bytes = 0;

    void print_summary(std::ostream& os = std::cout) const {
        os << "=========================================================\n";
        os << " GPU Chunk Memory Planning Summary\n";
        os << "=========================================================\n";
        os << "Sample Count (N):            " << sample_count << "\n";
        os << "Covariate Count (K):         " << covariate_count << "\n";
        os << "Total Retained Variants:     " << total_variants << "\n";
        os << "Planned Chunk Size (B_var):  " << chunk_variants << " variants/chunk\n";
        os << "Total Execution Chunks:      " << num_chunks << "\n";
        os << "Available GPU VRAM:          " << format_bytes(available_vram_bytes) << "\n";
        os << "Safety Reserve (Headroom):   " << format_bytes(safety_reserve_bytes) << "\n";
        os << "Fixed Dataset VRAM:          " << format_bytes(fixed_memory_bytes) << "\n";
        os << "Working Chunk VRAM:          " << format_bytes(dynamic_memory_per_chunk_bytes) << "\n";
        os << "Estimated Peak VRAM:         " << format_bytes(peak_device_usage_bytes) << " ("
           << std::fixed << std::setprecision(1)
           << (100.0 * peak_device_usage_bytes / std::max(available_vram_bytes, 1UL)) << "% of VRAM)\n";
        os << "=========================================================\n";
    }
};

class ChunkPlanner {
public:
    static ChunkPlan plan(
        size_t total_variants,
        size_t num_samples,
        size_t num_covariates,
        size_t available_vram_bytes,
        GWASModelType model_type = GWASModelType::LINEAR,
        float headroom_fraction = 0.20f,
        size_t max_chunk_size = 5000
    ) {
        ChunkPlan plan;
        plan.total_variants = total_variants;
        plan.sample_count = num_samples;
        plan.covariate_count = num_covariates;
        plan.available_vram_bytes = available_vram_bytes;

        // 1. Safety reserve headroom
        headroom_fraction = std::clamp(headroom_fraction, 0.05f, 0.50f);
        plan.safety_reserve_bytes = static_cast<size_t>(available_vram_bytes * headroom_fraction);
        size_t allocatable_vram = (available_vram_bytes > plan.safety_reserve_bytes)
                                      ? (available_vram_bytes - plan.safety_reserve_bytes)
                                      : 0;

        // 2. Fixed allocations on device (independent of chunk size)
        // Covariates matrix C: N * K * sizeof(float)
        size_t cov_bytes = num_samples * num_covariates * sizeof(float);
        // Nuisance design Z and orthonormal Q: 2 * N * (K + 1) * sizeof(float)
        size_t nuisance_bytes = 2 * num_samples * (num_covariates + 1) * sizeof(float);
        // Phenotype and residualized phenotype: 2 * N * sizeof(float)
        size_t pheno_bytes = 2 * num_samples * sizeof(float);

        plan.fixed_memory_bytes = cov_bytes + nuisance_bytes + pheno_bytes;

        if (allocatable_vram <= plan.fixed_memory_bytes) {
            std::cerr << "[WARNING] Available GPU VRAM after headroom ("
                      << format_bytes(allocatable_vram) << ") is less than fixed buffers ("
                      << format_bytes(plan.fixed_memory_bytes) << ")." << std::endl;
            plan.chunk_variants = 1;
            plan.num_chunks = total_variants;
            plan.dynamic_memory_per_chunk_bytes = num_samples * sizeof(float);
            plan.peak_device_usage_bytes = plan.fixed_memory_bytes + plan.dynamic_memory_per_chunk_bytes;
            return plan;
        }

        size_t vram_for_chunks = allocatable_vram - plan.fixed_memory_bytes;

        // 3. Per-variant dynamic memory footprint inside a chunk of size B:
        // - Raw genotype buffer: N * sizeof(float)
        // - Residualized genotype buffer: N * sizeof(float)
        // - Projection coordinates: (K + 1) * sizeof(float)
        // - Output result buffers:
        //   Linear: beta, se, t_stat, p_val (4 * 4 = 16 bytes), status (4 bytes) = 20 bytes
        //   Logistic: add odds_ratio (4), converged (1), iterations (4) = 29 bytes
        size_t bytes_per_variant = 0;
        if (model_type == GWASModelType::LINEAR) {
            bytes_per_variant = (2 * num_samples * sizeof(float)) +
                                ((num_covariates + 1) * sizeof(float)) + 20;
        } else {
            // Logistic: genotype buffer + linear predictor buffer + working weights + results
            bytes_per_variant = (num_samples * sizeof(float)) +
                                (num_samples * sizeof(float)) +
                                (num_samples * sizeof(float)) + 32;
        }

        // 4. Compute optimal B_var
        size_t computed_chunk_size = vram_for_chunks / std::max(bytes_per_variant, 1UL);
        computed_chunk_size = std::max(static_cast<size_t>(1), computed_chunk_size);
        computed_chunk_size = std::min(max_chunk_size, computed_chunk_size);

        if (total_variants > 0) {
            computed_chunk_size = std::min(computed_chunk_size, total_variants);
        }

        plan.chunk_variants = computed_chunk_size;
        plan.dynamic_memory_per_chunk_bytes = computed_chunk_size * bytes_per_variant;
        plan.peak_device_usage_bytes = plan.fixed_memory_bytes + plan.dynamic_memory_per_chunk_bytes;
        plan.num_chunks = (total_variants > 0)
                              ? ((total_variants + plan.chunk_variants - 1) / plan.chunk_variants)
                              : 0;

        return plan;
    }
};
