/**
 * test_logistic_host.cpp - Host-Side C++ Unit Tests for Logistic GWAS Mathematics & Data Staging.
 *
 * Verifies the numerical accuracy of device-compatible statistics (Wald test p-value,
 * safe sigmoid, safe softplus), Cholesky linear solving, metadata loaders, and staging
 * directly on the host CPU with g++ without requiring an NVIDIA GPU or nvcc.
 */

#include "common/statistics.cuh"
#include "common/cuda_utils.cuh"
#include "common/binary_io.hpp"
#include "logistic_gwas.cuh"

#include <iostream>
#include <cassert>
#include <cmath>
#include <vector>
#include <limits>

void test_wald_pvalue_distribution() {
    std::cout << "[TEST] Running test_wald_pvalue_distribution...\n";

    // 1. Boundary conditions
    assert(gwas_stats::normal_wald_pvalue(0.0) == 1.0);
    assert(std::isnan(gwas_stats::normal_wald_pvalue(std::numeric_limits<double>::quiet_NaN())));

    // 2. Two-sided symmetry
    double p_pos = gwas_stats::normal_wald_pvalue(1.95996398454);
    double p_neg = gwas_stats::normal_wald_pvalue(-1.95996398454);
    assert(std::fabs(p_pos - p_neg) < 1e-15);
    assert(std::fabs(p_pos - 0.05) < 1e-4);

    // 3. Genome-wide significant test statistic (z = 5.45)
    double p_gwas_sig = gwas_stats::normal_wald_pvalue(5.45);
    // SciPy reference 2 * norm.sf(5.45) = 5.03698201e-8
    assert(std::fabs(p_gwas_sig - 5.036982010892e-8) < 1e-12);

    // 4. Extreme tails (no underflow exception)
    double p_extreme = gwas_stats::normal_wald_pvalue(30.0);
    assert(p_extreme < 1e-50);
    assert(p_extreme >= 0.0);

    std::cout << "  -> PASSED: Wald normal p-value matches SciPy reference to < 1e-12.\n";
}

void test_stable_sigmoid_and_softplus() {
    std::cout << "[TEST] Running test_stable_sigmoid_and_softplus...\n";

    // Sigmoid zero and symmetry
    assert(std::fabs(gwas_stats::safe_sigmoid(0.0) - 0.5) < 1e-15);
    double s_pos = gwas_stats::safe_sigmoid(2.5);
    double s_neg = gwas_stats::safe_sigmoid(-2.5);
    assert(std::fabs((s_pos + s_neg) - 1.0) < 1e-15);

    // Extreme values verification (+/- 100, +/- 1000) without arbitrary clamping
    assert(gwas_stats::safe_sigmoid(100.0) == 1.0);
    assert(gwas_stats::safe_sigmoid(-100.0) >= 0.0 && gwas_stats::safe_sigmoid(-100.0) < 1e-40);
    assert(gwas_stats::safe_sigmoid(1000.0) == 1.0);
    assert(gwas_stats::safe_sigmoid(-1000.0) == 0.0);
    assert(std::isfinite(gwas_stats::safe_sigmoid(1000.0)));
    assert(std::isfinite(gwas_stats::safe_sigmoid(-1000.0)));

    // Softplus zero
    // softplus(0) = log(1 + 1) = log(2) = 0.6931471805599453
    assert(std::fabs(gwas_stats::safe_softplus(0.0) - std::log(2.0)) < 1e-14);

    // Softplus asymptotic linearity for large positive values
    assert(std::fabs(gwas_stats::safe_softplus(50.0) - 50.0) < 1e-14);
    assert(std::fabs(gwas_stats::safe_softplus(100.0) - 100.0) < 1e-14);
    assert(std::fabs(gwas_stats::safe_softplus(1000.0) - 1000.0) < 1e-14);
    assert(std::isfinite(gwas_stats::safe_softplus(1000.0)));

    // Softplus decay for large negative values
    assert(gwas_stats::safe_softplus(-50.0) < 1e-20);
    assert(gwas_stats::safe_softplus(-50.0) >= 0.0);
    assert(gwas_stats::safe_softplus(-100.0) >= 0.0 && gwas_stats::safe_softplus(-100.0) < 1e-40);
    assert(gwas_stats::safe_softplus(-1000.0) >= 0.0 && gwas_stats::safe_softplus(-1000.0) < 1e-100);
    assert(std::isfinite(gwas_stats::safe_softplus(-1000.0)));

    std::cout << "  -> PASSED: Numerically stable sigmoid & softplus functions verified.\n";
}

void test_cholesky_solver_host() {
    std::cout << "[TEST] Running test_cholesky_solver_host...\n";

    // Test solving a 5x5 Fisher information system
    constexpr int P = 5;
    double I_mat[P * P] = {
        10.0, 1.0, 0.5, 0.2, 0.1,
        1.0,  8.0, 1.2, 0.4, 0.3,
        0.5,  1.2, 6.0, 0.8, 0.2,
        0.2,  0.4, 0.8, 5.0, 0.5,
        0.1,  0.3, 0.2, 0.5, 4.0
    };

    double L[P * P] = {0.0};
    for (int j = 0; j < P; ++j) {
        for (int k = 0; k <= j; ++k) {
            double s = I_mat[j * P + k];
            for (int l = 0; l < k; ++l) {
                s -= L[j * P + l] * L[k * P + l];
            }
            if (j == k) {
                assert(s > 0.0);
                L[j * P + j] = std::sqrt(s);
            } else {
                L[j * P + k] = s / L[k * P + k];
            }
        }
    }

    // Verify L * L^T matches I_mat
    for (int j = 0; j < P; ++j) {
        for (int k = 0; k < P; ++k) {
            double recon = 0.0;
            for (int l = 0; l < P; ++l) {
                recon += L[j * P + l] * L[k * P + l];
            }
            assert(std::fabs(recon - I_mat[j * P + k]) < 1e-12);
        }
    }

    // Forward and backward solve for U
    double U[P] = {1.5, -0.8, 0.4, 2.1, -1.2};
    double v[P] = {0.0};
    for (int j = 0; j < P; ++j) {
        double s = U[j];
        for (int l = 0; l < j; ++l) {
            s -= L[j * P + l] * v[l];
        }
        v[j] = s / L[j * P + j];
    }

    double delta[P] = {0.0};
    for (int j = P - 1; j >= 0; --j) {
        double s = v[j];
        for (int l = j + 1; l < P; ++l) {
            s -= L[l * P + j] * delta[l];
        }
        delta[j] = s / L[j * P + j];
    }

    // Check that I * delta = U
    for (int j = 0; j < P; ++j) {
        double prod = 0.0;
        for (int k = 0; k < P; ++k) {
            prod += I_mat[j * P + k] * delta[k];
        }
        assert(std::fabs(prod - U[j]) < 1e-12);
    }

    // Standard error formula: SE = 1 / L_{P-1, P-1}
    double se_shortcut = 1.0 / L[(P - 1) * P + (P - 1)];
    assert(se_shortcut > 0.0 && std::isfinite(se_shortcut));

    // Verify identity against general triangular-solve reference:
    // Solve L * v_unit = e_{P-1} where e_{P-1} = [0, ..., 0, 1]^T
    // Solve L^T * u_inv = v_unit
    // Then u_inv[P-1] is the (P-1, P-1) diagonal entry of I^-1
    double e_unit[P] = {0.0, 0.0, 0.0, 0.0, 1.0};
    double v_unit[P] = {0.0};
    for (int j = 0; j < P; ++j) {
        double s = e_unit[j];
        for (int l = 0; l < j; ++l) {
            s -= L[j * P + l] * v_unit[l];
        }
        v_unit[j] = s / L[j * P + j];
    }
    double u_inv[P] = {0.0};
    for (int j = P - 1; j >= 0; --j) {
        double s = v_unit[j];
        for (int l = j + 1; l < P; ++l) {
            s -= L[l * P + j] * u_inv[l];
        }
        u_inv[j] = s / L[j * P + j];
    }
    double se_triangular_solve = std::sqrt(u_inv[P - 1]);
    assert(std::fabs(se_shortcut - se_triangular_solve) < 1e-14);

    std::cout << "  -> PASSED: In-memory Cholesky decomposition, triangular solve & SE identity verified to < 1e-14.\n";
}

void test_logistic_status_strings() {
    std::cout << "[TEST] Running test_logistic_status_strings...\n";

    assert(std::string(gwas::logistic_status_code_to_string(gwas::STATUS_OK)) == "OK");
    assert(std::string(gwas::logistic_status_code_to_string(gwas::STATUS_CONSTANT_GENOTYPE)) == "CONSTANT_GENOTYPE");
    assert(std::string(gwas::logistic_status_code_to_string(gwas::STATUS_COLLINEAR_GENOTYPE)) == "COLLINEAR_GENOTYPE");
    assert(std::string(gwas::logistic_status_code_to_string(gwas::STATUS_RANK_DEFICIENT)) == "RANK_DEFICIENT");
    assert(std::string(gwas::logistic_status_code_to_string(gwas::STATUS_INSUFFICIENT_SAMPLES)) == "INSUFFICIENT_SAMPLES");
    assert(std::string(gwas::logistic_status_code_to_string(gwas::STATUS_NUMERIC_ERROR)) == "NUMERIC_ERROR");
    assert(std::string(gwas::logistic_status_code_to_string(gwas::STATUS_INVALID_INPUT)) == "INVALID_INPUT");
    assert(std::string(gwas::logistic_status_code_to_string(gwas::STATUS_SEPARATION)) == "SEPARATION");
    assert(std::string(gwas::logistic_status_code_to_string(gwas::STATUS_NON_CONVERGENCE)) == "NON_CONVERGENCE");

    std::cout << "  -> PASSED: All canonical logistic status codes verified.\n";
}

void test_logistic_metadata_loading() {
    std::cout << "[TEST] Running test_logistic_metadata_loading...\n";

    gwas_io::DatasetMetadataSummary meta;
    std::string err_msg;
    bool ok = gwas_io::validate_manifest_and_staged_data(
        "datasets/synthetic_10mb",
        "datasets/synthetic_10mb_preprocessed",
        true, // logistic
        meta,
        err_msg
    );
    assert(ok);
    assert(meta.sample_count == 2048);
    assert(meta.covariate_count == 3);
    assert(meta.original_variant_count == 1221);
    assert(meta.retained_variant_count == 1221);

    std::cout << "  -> PASSED: Logistic metadata correctly loaded (N=2048, K=3, M=1221).\n";
}

int main() {
    std::cout << "=========================================================\n";
    std::cout << "Running Host C++ Unit Tests for Logistic GWAS (Debian 13)\n";
    std::cout << "=========================================================\n";

    test_wald_pvalue_distribution();
    test_stable_sigmoid_and_softplus();
    test_cholesky_solver_host();
    test_logistic_status_strings();
    test_logistic_metadata_loading();

#ifdef __CUDACC__
    // Verify logistic metrics JSON serialization (nvcc target)
    gwas::LogisticGWASConfig cfg;
    cfg.dataset_dir = "datasets/synthetic_10mb";
    cfg.preprocessed_dir = "datasets/synthetic_10mb_preprocessed";
    gwas::LogisticGWASSolver solver(cfg);
    assert(solver.initialize());
    std::string test_json = "/tmp/test_logistic_metrics.json";
    assert(solver.write_metrics_json(test_json));
    std::ifstream in(test_json);
    assert(in.is_open());
    std::string json_str((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    assert(json_str.find("\"schema_version\": \"1.0\"") != std::string::npos);
    assert(json_str.find("\"model\": \"logistic\"") != std::string::npos);
    assert(json_str.find("\"sample_count\": 2048") != std::string::npos);
    assert(json_str.find("\"covariate_count\": 3") != std::string::npos);
    assert(json_str.find("\"precomputation_gpu_ms\": null") != std::string::npos);
    assert(json_str.find("\"measurement_method\": \"cuda_events_and_chrono\"") != std::string::npos);
    in.close();
    std::remove(test_json.c_str());
    std::cout << "[TEST] Logistic GWAS metrics JSON serialization verified.\n";
#endif

    std::cout << "=========================================================\n";
    std::cout << "ALL HOST C++ LOGISTIC GWAS UNIT TESTS PASSED SUCCESSFULLY!\n";
    std::cout << "=========================================================\n";
    return 0;
}
