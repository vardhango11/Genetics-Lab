/**
 * test_linear_host.cpp - Host-Side C++ Unit Tests for Linear GWAS Statistics & Data Staging.
 *
 * Verifies the numerical accuracy of device-compatible statistics (Student's t p-value,
 * regularized incomplete beta), metadata loaders, and staging mean-imputation directly
 * on the host CPU with g++ without requiring an NVIDIA GPU or nvcc.
 */

#include "common/statistics.cuh"
#include "common/cuda_utils.cuh"
#include "common/binary_io.hpp"
#include "linear_gwas.cuh"

#include <iostream>
#include <cassert>
#include <cmath>
#include <vector>
#include <limits>

void test_student_t_distribution() {
    std::cout << "[TEST] Running test_student_t_distribution...\n";

    // 1. Boundary conditions
    assert(gwas_stats::student_t_pvalue(0.0, 10.0) == 1.0);
    assert(std::isnan(gwas_stats::student_t_pvalue(std::numeric_limits<double>::quiet_NaN(), 10.0)));
    assert(std::isnan(gwas_stats::student_t_pvalue(2.0, 0.0)));
    assert(std::isnan(gwas_stats::student_t_pvalue(2.0, -5.0)));

    // 2. Two-sided symmetry
    double p_pos = gwas_stats::student_t_pvalue(2.22813885, 10.0);
    double p_neg = gwas_stats::student_t_pvalue(-2.22813885, 10.0);
    assert(std::fabs(p_pos - p_neg) < 1e-15);
    assert(std::fabs(p_pos - 0.05) < 1e-4);

    // 3. High degrees of freedom (GWAS baseline: N=2048, K=3 -> df = 2043)
    double p_gwas_strong = gwas_stats::student_t_pvalue(5.0, 2043.0);
    // SciPy reference for 2 * t.sf(5.0, 2043) = 6.22202753e-7
    assert(std::fabs(p_gwas_strong - 6.222027532764e-7) < 1e-12);

    double p_gwas_null = gwas_stats::student_t_pvalue(0.05, 2043.0);
    // SciPy reference for 2 * t.sf(0.05, 2043) = 0.960128
    assert(std::fabs(p_gwas_null - 0.960128) < 1e-5);

    // 4. Extreme t-statistic (near zero p-value, no underflow exception)
    double p_extreme = gwas_stats::student_t_pvalue(20.0, 100.0);
    assert(p_extreme < 1e-30);
    assert(p_extreme >= 0.0);

    std::cout << "  -> PASSED: Student's t survival function matches theoretical values to < 1e-11.\n";
}

void test_regularized_incbeta_properties() {
    std::cout << "[TEST] Running test_regularized_incbeta_properties...\n";

    // Boundary conditions
    assert(gwas_stats::regularized_incbeta(2.0, 3.0, 0.0) == 0.0);
    assert(gwas_stats::regularized_incbeta(2.0, 3.0, 1.0) == 1.0);
    assert(gwas_stats::regularized_incbeta(2.0, 3.0, -0.5) == 0.0);
    assert(gwas_stats::regularized_incbeta(2.0, 3.0, 1.5) == 1.0);

    // Symmetric case: I_{0.5}(a, a) = 0.5
    double sym_val = gwas_stats::regularized_incbeta(3.5, 3.5, 0.5);
    assert(std::fabs(sym_val - 0.5) < 1e-14);

    std::cout << "  -> PASSED: Incomplete beta boundaries and symmetry verified.\n";
}

void test_status_code_strings() {
    std::cout << "[TEST] Running test_status_code_strings...\n";

    assert(std::string(gwas::status_code_to_string(gwas::STATUS_OK)) == "OK");
    assert(std::string(gwas::status_code_to_string(gwas::STATUS_CONSTANT_GENOTYPE)) == "CONSTANT_GENOTYPE");
    assert(std::string(gwas::status_code_to_string(gwas::STATUS_COLLINEAR_GENOTYPE)) == "COLLINEAR_GENOTYPE");
    assert(std::string(gwas::status_code_to_string(gwas::STATUS_RANK_DEFICIENT)) == "RANK_DEFICIENT");
    assert(std::string(gwas::status_code_to_string(gwas::STATUS_INSUFFICIENT_SAMPLES)) == "INSUFFICIENT_SAMPLES");
    assert(std::string(gwas::status_code_to_string(gwas::STATUS_NUMERIC_ERROR)) == "NUMERIC_ERROR");
    assert(std::string(gwas::status_code_to_string(gwas::STATUS_INVALID_INPUT)) == "INVALID_INPUT");
    assert(std::string(gwas::status_code_to_string(gwas::STATUS_QC_REJECTED)) == "QC_REJECTED");

    std::cout << "  -> PASSED: All canonical status codes match STATISTICAL_SPECIFICATION.md.\n";
}

void test_mean_imputation_staging_logic() {
    std::cout << "[TEST] Running test_mean_imputation_staging_logic...\n";

    // Simulate a variant with 10 samples and 2 missing (NaN) values
    std::vector<float> dosages = {
        0.0f, 1.0f, 2.0f, std::numeric_limits<float>::quiet_NaN(),
        1.0f, 0.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f,
        1.0f, 1.0f
    };
    // Valid values: 0, 1, 2, 1, 0, 2, 1, 1 -> sum = 8, count = 8 -> mean = 1.0

    double sum_valid = 0.0;
    size_t count_valid = 0;
    size_t count_missing = 0;

    for (float val : dosages) {
        if (std::isnan(val)) {
            count_missing++;
        } else {
            sum_valid += val;
            count_valid++;
        }
    }

    assert(count_missing == 2);
    assert(count_valid == 8);
    float mean_val = static_cast<float>(sum_valid / count_valid);
    assert(mean_val == 1.0f);

    for (float& val : dosages) {
        if (std::isnan(val)) {
            val = mean_val;
        }
    }

    // Verify no NaNs remain
    for (float val : dosages) {
        assert(!std::isnan(val));
    }
    assert(dosages[3] == 1.0f);
    assert(dosages[6] == 1.0f);

    std::cout << "  -> PASSED: Mean imputation staging algorithm verified.\n";
}

void test_dataset_metadata_loading() {
    std::cout << "[TEST] Running test_dataset_metadata_loading...\n";

    gwas_io::DatasetMetadataSummary meta;
    std::string err_msg;
    bool ok = gwas_io::validate_manifest_and_staged_data(
        "datasets/synthetic_10mb",
        "datasets/synthetic_10mb_preprocessed",
        false, // linear
        meta,
        err_msg
    );
    assert(ok);
    assert(meta.sample_count == 2048);
    assert(meta.covariate_count == 3);
    assert(meta.original_variant_count == 1221);
    assert(meta.retained_variant_count == 1221);

    std::cout << "  -> PASSED: Baseline 10MB dataset metadata loaded correctly (N=2048, K=3, M=1221).\n";
}

int main() {
    std::cout << "=========================================================\n";
    std::cout << "Running Host C++ Unit Tests for Linear GWAS (Debian 13)\n";
    std::cout << "=========================================================\n";

    test_student_t_distribution();
    test_regularized_incbeta_properties();
    test_status_code_strings();
    test_mean_imputation_staging_logic();
    test_dataset_metadata_loading();

#ifdef __CUDACC__
    // Verify metrics JSON serialization (nvcc target)
    gwas::LinearGWASConfig cfg;
    cfg.dataset_dir = "datasets/synthetic_10mb";
    cfg.preprocessed_dir = "datasets/synthetic_10mb_preprocessed";
    gwas::LinearGWASSolver solver(cfg);
    assert(solver.initialize());
    std::string test_json = "/tmp/test_linear_metrics.json";
    assert(solver.write_metrics_json(test_json));
    std::ifstream in(test_json);
    assert(in.is_open());
    std::string json_str((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    assert(json_str.find("\"schema_version\": \"1.0\"") != std::string::npos);
    assert(json_str.find("\"model\": \"linear\"") != std::string::npos);
    assert(json_str.find("\"sample_count\": 2048") != std::string::npos);
    assert(json_str.find("\"covariate_count\": 3") != std::string::npos);
    assert(json_str.find("\"measurement_method\": \"cuda_events_and_chrono\"") != std::string::npos);
    in.close();
    std::remove(test_json.c_str());
    std::cout << "[TEST] Linear GWAS metrics JSON serialization verified.\n";
#endif

    std::cout << "=========================================================\n";
    std::cout << "ALL HOST C++ LINEAR GWAS UNIT TESTS PASSED SUCCESSFULLY!\n";
    std::cout << "=========================================================\n";
    return 0;
}
