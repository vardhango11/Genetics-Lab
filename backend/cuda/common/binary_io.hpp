#pragma once

/**
 * binary_io.hpp - Native C++17 Binary Readers & Staging Interface for GWAS Data.
 *
 * Implements high-performance, bounds-checked binary I/O for:
 *   - Raw float32 genotypes (variant-major (M, N) layout) with selective index streaming
 *   - Contiguous row-major covariates (N, K)
 *   - Phenotype vectors (N,)
 *   - Retained variant indices (.npy / binary)
 *
 * Designed with integer overflow protection and minimal host memory footprint.
 */

#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <sstream>

namespace gwas_io {

/**
 * Safe multiplication overflow check: returns true if (a * b) overflows SIZE_MAX.
 */
inline bool check_multiplication_overflow(size_t a, size_t b, size_t* result = nullptr) {
    if (a == 0 || b == 0) {
        if (result) *result = 0;
        return false;
    }
    if (a > (SIZE_MAX / b)) {
        return true;
    }
    if (result) *result = a * b;
    return false;
}

/**
 * Validates that file exists and matches expected byte length exactly.
 */
inline bool validate_file_size(const std::string& path, size_t expected_bytes) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "[BINARY IO ERROR] Could not open file: " << path << std::endl;
        return false;
    }
    std::streamsize actual_size = file.tellg();
    file.close();

    if (static_cast<size_t>(actual_size) != expected_bytes) {
        std::cerr << "[BINARY IO ERROR] File size mismatch for " << path
                  << ": expected " << expected_bytes << " bytes, found "
                  << actual_size << " bytes." << std::endl;
        return false;
    }
    return true;
}

/**
 * Reads a contiguous flat binary file of float32 elements into a std::vector.
 */
inline bool read_binary_float32(
    const std::string& path,
    size_t expected_elements,
    std::vector<float>& out
) {
    size_t expected_bytes = 0;
    if (check_multiplication_overflow(expected_elements, sizeof(float), &expected_bytes)) {
        std::cerr << "[BINARY IO ERROR] Integer overflow in expected byte calculation." << std::endl;
        return false;
    }

    if (!validate_file_size(path, expected_bytes)) {
        return false;
    }

    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) return false;

    out.resize(expected_elements);
    file.read(reinterpret_cast<char*>(out.data()), expected_bytes);
    if (!file) {
        std::cerr << "[BINARY IO ERROR] Incomplete read from " << path << std::endl;
        return false;
    }
    return true;
}

/**
 * Reads the analysis_covariates.bin file (N rows x K columns, row-major float32).
 */
inline bool read_covariates(
    const std::string& path,
    size_t num_samples,
    size_t num_covariates,
    std::vector<float>& out
) {
    size_t total_elements = 0;
    if (check_multiplication_overflow(num_samples, num_covariates, &total_elements)) {
        std::cerr << "[BINARY IO ERROR] Overflow in covariate dimensions (N * K)." << std::endl;
        return false;
    }
    return read_binary_float32(path, total_elements, out);
}

/**
 * Reads the phenotype vector (N elements, float32).
 */
inline bool read_phenotype(
    const std::string& path,
    size_t num_samples,
    std::vector<float>& out
) {
    return read_binary_float32(path, num_samples, out);
}

/**
 * Parses a NumPy .npy header for 1D int64 array (selected_variant_indices.npy)
 * and extracts the indices.
 */
inline bool read_selected_variant_indices(
    const std::string& path,
    std::vector<int64_t>& out
) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[BINARY IO ERROR] Cannot open indices file: " << path << std::endl;
        return false;
    }

    // Read magic string
    char magic[6];
    file.read(magic, 6);
    if (!file || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        // Fallback: If not standard NPY, try reading as raw int64 binary
        file.clear();
        file.seekg(0, std::ios::end);
        size_t file_len = file.tellg();
        file.seekg(0, std::ios::beg);
        if (file_len % sizeof(int64_t) == 0) {
            size_t count = file_len / sizeof(int64_t);
            out.resize(count);
            file.read(reinterpret_cast<char*>(out.data()), file_len);
            return true;
        }
        std::cerr << "[BINARY IO ERROR] Invalid NPY magic header in " << path << std::endl;
        return false;
    }

    uint8_t major = 0, minor = 0;
    file.read(reinterpret_cast<char*>(&major), 1);
    file.read(reinterpret_cast<char*>(&minor), 1);

    uint32_t header_len = 0;
    if (major == 1) {
        uint16_t hlen16 = 0;
        file.read(reinterpret_cast<char*>(&hlen16), 2);
        header_len = hlen16;
    } else if (major == 2) {
        file.read(reinterpret_cast<char*>(&header_len), 4);
    } else {
        std::cerr << "[BINARY IO ERROR] Unsupported NPY version " << static_cast<int>(major) << std::endl;
        return false;
    }

    std::string header_str(header_len, '\0');
    file.read(&header_str[0], header_len);

    // Extract shape (M,) from header string
    size_t shape_pos = header_str.find("'shape': (");
    if (shape_pos == std::string::npos) shape_pos = header_str.find("\"shape\": (");
    if (shape_pos == std::string::npos) {
        std::cerr << "[BINARY IO ERROR] Could not parse shape in NPY header" << std::endl;
        return false;
    }

    size_t num_start = shape_pos + 10;
    size_t num_end = header_str.find_first_of(",)", num_start);
    std::string num_str = header_str.substr(num_start, num_end - num_start);
    size_t num_variants = std::stoull(num_str);

    out.resize(num_variants);
    file.read(reinterpret_cast<char*>(out.data()), num_variants * sizeof(int64_t));
    if (!file) {
        std::cerr << "[BINARY IO ERROR] Failed reading int64 elements from " << path << std::endl;
        return false;
    }
    return true;
}

/**
 * Streams a single chunk of genotypes directly from genotypes.bin
 * using the selected variant indices mapping without loading the full matrix.
 *
 * @param genotypes_path Path to raw genotypes.bin (shape: total_variants x num_samples, float32)
 * @param selected_indices Array of original variant indices retained by QC
 * @param chunk_start Starting index within selected_indices
 * @param chunk_size Number of variants to read in this chunk
 * @param num_samples Number of samples (N)
 * @param total_variants Total variants (M) in the raw binary
 * @param out_chunk Output buffer of size (chunk_size * num_samples)
 * @return True on success
 */
inline bool read_genotype_chunk(
    const std::string& genotypes_path,
    const std::vector<int64_t>& selected_indices,
    size_t chunk_start,
    size_t chunk_size,
    size_t num_samples,
    size_t total_variants,
    std::vector<float>& out_chunk
) {
    if (chunk_start >= selected_indices.size()) {
        return false;
    }

    size_t actual_chunk_variants = std::min(chunk_size, selected_indices.size() - chunk_start);
    size_t total_chunk_floats = 0;
    if (check_multiplication_overflow(actual_chunk_variants, num_samples, &total_chunk_floats)) {
        std::cerr << "[BINARY IO ERROR] Overflow in chunk dimensions (B * N)." << std::endl;
        return false;
    }

    out_chunk.resize(total_chunk_floats);

    std::ifstream file(genotypes_path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[BINARY IO ERROR] Cannot open genotypes.bin: " << genotypes_path << std::endl;
        return false;
    }

    const size_t bytes_per_sample_row = num_samples * sizeof(float);

    for (size_t c = 0; c < actual_chunk_variants; ++c) {
        int64_t v_idx = selected_indices[chunk_start + c];
        if (v_idx < 0 || static_cast<size_t>(v_idx) >= total_variants) {
            std::cerr << "[BINARY IO ERROR] Selected variant index " << v_idx
                      << " out of bounds [0, " << total_variants << ")" << std::endl;
            return false;
        }

        // Byte offset in variant-major layout: 4 * (v_idx * N)
        size_t variant_offset = 0;
        if (check_multiplication_overflow(static_cast<size_t>(v_idx), bytes_per_sample_row, &variant_offset)) {
            std::cerr << "[BINARY IO ERROR] Offset integer overflow for variant " << v_idx << std::endl;
            return false;
        }

        file.seekg(variant_offset, std::ios::beg);
        float* dest_ptr = out_chunk.data() + (c * num_samples);
        file.read(reinterpret_cast<char*>(dest_ptr), bytes_per_sample_row);

        if (!file) {
            std::cerr << "[BINARY IO ERROR] Read failure at variant index " << v_idx << std::endl;
            return false;
        }
    }

    return true;
}

/**
 * Lightweight JSON parser helpers for manifest validation without external dependencies.
 */
inline bool find_json_int64(const std::string& json, const std::string& key, int64_t& out_val) {
    std::string pattern = "\"" + key + "\"";
    size_t pos = json.find(pattern);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pattern.size());
    if (pos == std::string::npos) return false;
    pos++;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\r' || json[pos] == '\n')) {
        pos++;
    }
    if (pos >= json.size()) return false;
    size_t end_pos = pos;
    while (end_pos < json.size() && (std::isdigit(json[end_pos]) || json[end_pos] == '-')) {
        end_pos++;
    }
    if (end_pos == pos) return false;
    try {
        out_val = std::stoll(json.substr(pos, end_pos - pos));
        return true;
    } catch (...) {
        return false;
    }
}

inline bool find_json_string(const std::string& json, const std::string& key, std::string& out_val) {
    std::string pattern = "\"" + key + "\"";
    size_t pos = json.find(pattern);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pattern.size());
    if (pos == std::string::npos) return false;
    pos = json.find('"', pos);
    if (pos == std::string::npos) return false;
    pos++;
    size_t end_pos = json.find('"', pos);
    if (end_pos == std::string::npos) return false;
    out_val = json.substr(pos, end_pos - pos);
    return true;
}

inline bool find_json_int_array(const std::string& json, const std::string& key, std::vector<int64_t>& out_vec) {
    std::string pattern = "\"" + key + "\"";
    size_t pos = json.find(pattern);
    if (pos == std::string::npos) return false;
    pos = json.find('[', pos + pattern.size());
    if (pos == std::string::npos) return false;
    pos++;
    size_t end_pos = json.find(']', pos);
    if (end_pos == std::string::npos) return false;
    std::string array_str = json.substr(pos, end_pos - pos);
    std::stringstream ss(array_str);
    std::string item;
    out_vec.clear();
    while (std::getline(ss, item, ',')) {
        size_t start = 0;
        while (start < item.size() && std::isspace(static_cast<unsigned char>(item[start]))) start++;
        size_t end = item.size();
        while (end > start && std::isspace(static_cast<unsigned char>(item[end - 1]))) end--;
        if (start < end) {
            try {
                out_vec.push_back(std::stoll(item.substr(start, end - start)));
            } catch (...) {
                return false;
            }
        }
    }
    return !out_vec.empty();
}

struct DatasetMetadataSummary {
    int64_t sample_count = 0;
    int64_t original_variant_count = 0;
    int64_t retained_variant_count = 0;
    int64_t covariate_count = 0;
    std::string endianness = "";
};

/**
 * Validates manifest structure, sample count, variant count, covariate count,
 * binary file sizes, and endianness across raw and preprocessed datasets.
 */
inline bool validate_manifest_and_staged_data(
    const std::string& dataset_dir,
    const std::string& preprocessed_dir,
    bool is_logistic,
    DatasetMetadataSummary& meta,
    std::string& err_msg
) {
    std::string pre_manifest_path = preprocessed_dir + "/preprocessing_manifest.json";
    std::ifstream pre_file(pre_manifest_path);
    if (!pre_file.is_open()) {
        err_msg = "Cannot open preprocessing manifest at " + pre_manifest_path;
        return false;
    }
    std::string pre_json((std::istreambuf_iterator<char>(pre_file)), std::istreambuf_iterator<char>());
    pre_file.close();

    if (!find_json_int64(pre_json, "original_sample_count", meta.sample_count)) {
        err_msg = "Missing 'original_sample_count' in preprocessing_manifest.json";
        return false;
    }
    if (!find_json_int64(pre_json, "original_variant_count", meta.original_variant_count)) {
        err_msg = "Missing 'original_variant_count' in preprocessing_manifest.json";
        return false;
    }
    if (!find_json_int64(pre_json, "retained_variant_count", meta.retained_variant_count)) {
        err_msg = "Missing 'retained_variant_count' in preprocessing_manifest.json";
        return false;
    }
    if (!find_json_string(pre_json, "endianness", meta.endianness)) {
        err_msg = "Missing 'endianness' in preprocessing_manifest.json";
        return false;
    }
    if (meta.endianness != "little") {
        err_msg = "Unsupported endianness in manifest: " + meta.endianness + " (expected 'little')";
        return false;
    }

    std::vector<int64_t> cov_shape;
    if (!find_json_int_array(pre_json, "covariates_shape", cov_shape) || cov_shape.size() != 2) {
        err_msg = "Invalid or missing 'covariates_shape' in preprocessing_manifest.json";
        return false;
    }
    if (cov_shape[0] != meta.sample_count) {
        err_msg = "Covariates shape sample dimension (" + std::to_string(cov_shape[0]) +
                  ") does not match sample_count (" + std::to_string(meta.sample_count) + ")";
        return false;
    }
    meta.covariate_count = cov_shape[1];

    // Optional cross-check against raw dataset_manifest.json if present
    std::string ds_manifest_path = dataset_dir + "/dataset_manifest.json";
    std::ifstream ds_file(ds_manifest_path);
    if (ds_file.is_open()) {
        std::string ds_json((std::istreambuf_iterator<char>(ds_file)), std::istreambuf_iterator<char>());
        ds_file.close();

        int64_t raw_n = 0;
        int64_t raw_m = 0;
        std::string raw_byte_order = "";
        if (find_json_int64(ds_json, "sample_count", raw_n) && raw_n != meta.sample_count) {
            err_msg = "Sample count mismatch: dataset_manifest.json has " + std::to_string(raw_n) +
                      " but preprocessing_manifest.json has " + std::to_string(meta.sample_count);
            return false;
        }
        if (find_json_int64(ds_json, "variant_count", raw_m) && raw_m != meta.original_variant_count) {
            err_msg = "Variant count mismatch: dataset_manifest.json has " + std::to_string(raw_m) +
                      " but preprocessing_manifest.json has " + std::to_string(meta.original_variant_count);
            return false;
        }
        if (find_json_string(ds_json, "byte_order", raw_byte_order) && raw_byte_order != meta.endianness) {
            err_msg = "Byte order mismatch: dataset has " + raw_byte_order + " but preprocessing has " + meta.endianness;
            return false;
        }
    }

    // Verify binary file sizes exactly match dimensions
    std::string cov_bin = preprocessed_dir + "/analysis_covariates.bin";
    size_t expected_cov_bytes = static_cast<size_t>(meta.sample_count) * meta.covariate_count * sizeof(float);
    if (!validate_file_size(cov_bin, expected_cov_bytes)) {
        err_msg = "Binary size mismatch for covariates file: " + cov_bin;
        return false;
    }

    std::string pheno_bin = preprocessed_dir + (is_logistic ? "/analysis_phenotype_binary.bin" : "/analysis_phenotype_continuous.bin");
    size_t expected_pheno_bytes = static_cast<size_t>(meta.sample_count) * sizeof(float);
    if (!validate_file_size(pheno_bin, expected_pheno_bytes)) {
        err_msg = "Binary size mismatch for phenotype file: " + pheno_bin;
        return false;
    }

    std::string geno_bin = dataset_dir + "/genotypes.bin";
    size_t expected_geno_bytes = static_cast<size_t>(meta.original_variant_count) * meta.sample_count * sizeof(float);
    if (!validate_file_size(geno_bin, expected_geno_bytes)) {
        err_msg = "Binary size mismatch for raw genotypes file: " + geno_bin;
        return false;
    }

    return true;
}

} // namespace gwas_io
