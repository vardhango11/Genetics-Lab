/**
 * test_common_host.cpp - Host-Side C++ Unit Tests for Common CUDA Staging Modules.
 *
 * Verifies C++17 binary I/O, chunk planning algorithms, and integer overflow checks
 * directly on the host CPU without requiring a GPU or nvcc.
 */

#include "common/cuda_utils.cuh"
#include "common/binary_io.hpp"
#include "common/chunk_planner.hpp"

#include <iostream>
#include <cassert>
#include <vector>
#include <cmath>

void test_multiplication_overflow() {
    std::cout << "[TEST] Running test_multiplication_overflow...\n";
    size_t result = 0;
    // Normal case
    assert(!gwas_io::check_multiplication_overflow(100, 200, &result));
    assert(result == 20000);

    // Overflow cases
    assert(gwas_io::check_multiplication_overflow(SIZE_MAX / 2 + 1, 3, &result));
    assert(gwas_io::check_multiplication_overflow(SIZE_MAX, 2, &result));
    std::cout << "  -> PASSED\n";
}

void test_chunk_planner() {
    std::cout << "[TEST] Running test_chunk_planner...\n";
    // Target lab workstation: 16 GB VRAM, N=2048, K=3
    size_t vram_16gb = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    ChunkPlan plan = ChunkPlanner::plan(
        1221,       // total variants
        2048,       // samples
        3,          // covariates
        vram_16gb,
        GWASModelType::LINEAR,
        0.20f,      // 20% headroom
        5000        // max chunk
    );

    assert(plan.chunk_variants > 0);
    assert(plan.chunk_variants <= 5000);
    assert(plan.sample_count == 2048);
    assert(plan.covariate_count == 3);
    assert(plan.num_chunks > 0);
    assert(plan.peak_device_usage_bytes <= vram_16gb);

    // Edge case: severely constrained VRAM (e.g. 5 MB)
    size_t vram_tiny = 5ULL * 1024ULL * 1024ULL;
    ChunkPlan plan_tiny = ChunkPlanner::plan(100, 2048, 3, vram_tiny);
    assert(plan_tiny.chunk_variants >= 1);

    std::cout << "  -> PASSED\n";
}

void test_binary_io_staged_dataset() {
    std::cout << "[TEST] Running test_binary_io_staged_dataset...\n";
    std::string cov_path = "datasets/synthetic_10mb_preprocessed/analysis_covariates.bin";
    std::string pheno_path = "datasets/synthetic_10mb_preprocessed/analysis_phenotype_continuous.bin";
    std::string indices_path = "datasets/synthetic_10mb_preprocessed/selected_variant_indices.npy";

    std::vector<float> covariates;
    bool ok_cov = gwas_io::read_covariates(cov_path, 2048, 3, covariates);
    assert(ok_cov);
    assert(covariates.size() == 2048 * 3);

    std::vector<float> phenotype;
    bool ok_pheno = gwas_io::read_phenotype(pheno_path, 2048, phenotype);
    assert(ok_pheno);
    assert(phenotype.size() == 2048);

    std::vector<int64_t> indices;
    bool ok_idx = gwas_io::read_selected_variant_indices(indices_path, indices);
    assert(ok_idx);
    assert(indices.size() == 1221);
    assert(indices[0] == 0);
    assert(indices[1220] == 1220);

    // Test streaming first chunk of 64 variants directly from genotypes.bin
    std::string gen_path = "datasets/synthetic_10mb/genotypes.bin";
    std::vector<float> chunk_genotypes;
    bool ok_gen = gwas_io::read_genotype_chunk(
        gen_path,
        indices,
        0,      // chunk start
        64,     // chunk size
        2048,   // samples
        1221,   // total variants
        chunk_genotypes
    );
    assert(ok_gen);
    assert(chunk_genotypes.size() == 64 * 2048);

    // Verify values are in {0, 1, 2}
    for (size_t i = 0; i < 100; ++i) {
        float val = chunk_genotypes[i];
        assert(val == 0.0f || val == 1.0f || val == 2.0f);
    }

    std::cout << "  -> PASSED\n";
}

int main() {
    std::cout << "=========================================================\n";
    std::cout << " Host-Side C++ Unit Tests (No CUDA / No nvcc required)\n";
    std::cout << "=========================================================\n";
    test_multiplication_overflow();
    test_chunk_planner();
    test_binary_io_staged_dataset();
    std::cout << "=========================================================\n";
    std::cout << "[SUCCESS] All C++ host-side tests passed cleanly.\n";
    std::cout << "=========================================================\n";
    return 0;
}
