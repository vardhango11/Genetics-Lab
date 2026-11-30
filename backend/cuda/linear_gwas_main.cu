#include "linear_gwas.cuh"

#include <iostream>
#include <string>
#include <vector>
#include <cstdlib>
#include <filesystem>

namespace fs = std::filesystem;

void print_usage(const char* prog_name) {
    std::cout << "Usage: " << prog_name << " [options]\n"
              << "Options:\n"
              << "  --dataset <dir>       Path to raw dataset directory (contains genotypes.bin, variants.csv)\n"
              << "  --preprocessed <dir>  Path to preprocessed dataset directory (contains covariates, phenotype, indices)\n"
              << "  --output <file>       Path for output CSV results [default: results/linear_results.csv]\n"
              << "  --chunk-size <int>    Variants per streaming chunk [default: 512, 0 for auto-plan]\n"
              << "  --device <int>        CUDA device ID [default: 0]\n"
              << "  --max-variants <int>  Maximum variants to process (0 for all) [default: 0]\n"
              << "  --metrics-json <file> Path for machine-readable performance metrics JSON [optional]\n"
              << "  --help, -h            Show this help message and exit\n"
              << "\nExample:\n"
              << "  " << prog_name << " --dataset datasets/synthetic_10mb \\\n"
              << "                 --preprocessed datasets/synthetic_10mb_preprocessed \\\n"
              << "                 --output results/linear_results.csv\n";
}

int main(int argc, char* argv[]) {
    gwas::LinearGWASConfig config;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--dataset" && i + 1 < argc) {
            config.dataset_dir = argv[++i];
        } else if (arg == "--preprocessed" && i + 1 < argc) {
            config.preprocessed_dir = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            config.output_path = argv[++i];
        } else if (arg == "--chunk-size" && i + 1 < argc) {
            config.chunk_size = std::stoull(argv[++i]);
        } else if (arg == "--device" && i + 1 < argc) {
            config.device_id = std::stoi(argv[++i]);
        } else if (arg == "--max-variants" && i + 1 < argc) {
            config.max_variants = std::stoull(argv[++i]);
        } else if (arg == "--metrics-json" && i + 1 < argc) {
            config.metrics_json_path = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << std::endl;
            print_usage(argv[0]);
            return 1;
        }
    }

    if (config.dataset_dir.empty() || config.preprocessed_dir.empty()) {
        std::cerr << "Error: Both --dataset and --preprocessed arguments are required.\n\n";
        print_usage(argv[0]);
        return 1;
    }

    // Ensure output directory exists
    try {
        fs::path out_file(config.output_path);
        fs::path out_dir = out_file.parent_path();
        if (!out_dir.empty() && !fs::exists(out_dir)) {
            fs::create_directories(out_dir);
        }
    } catch (const std::exception& e) {
        std::cerr << "Warning: Could not create output directory: " << e.what() << std::endl;
    }

    std::cout << "=========================================================\n"
              << "CUDA Covariate-Adjusted Linear GWAS (Frisch-Waugh-Lovell)\n"
              << "=========================================================\n"
              << "Dataset dir:      " << config.dataset_dir << "\n"
              << "Preprocessed dir: " << config.preprocessed_dir << "\n"
              << "Output CSV:       " << config.output_path << "\n"
              << "Target Device:    CUDA Device " << config.device_id << "\n"
              << "Chunk size:       " << (config.chunk_size == 0 ? "Auto-planned" : std::to_string(config.chunk_size)) << "\n"
              << "Max variants:     " << (config.max_variants == 0 ? "All" : std::to_string(config.max_variants)) << "\n"
              << "=========================================================" << std::endl;

    gwas::LinearGWASSolver solver(config);

    if (!solver.initialize()) {
        std::cerr << "Fatal: Failed to initialize Linear GWAS solver." << std::endl;
        return 1;
    }

    if (!solver.run()) {
        std::cerr << "Fatal: Failed during GPU Linear GWAS execution." << std::endl;
        return 1;
    }

    if (!solver.write_results()) {
        std::cerr << "Fatal: Failed to write results to " << config.output_path << std::endl;
        return 1;
    }

    if (!config.metrics_json_path.empty()) {
        if (!solver.write_metrics_json()) {
            std::cerr << "Warning: Failed to write performance metrics JSON to " << config.metrics_json_path << std::endl;
        }
    }

    std::cout << "\n=========================================================\n"
              << "Linear GWAS Run Summary\n"
              << "=========================================================\n"
              << "Total Variants Processed: " << solver.get_processed_variants() << "\n"
              << "Valid (OK) Associations:  " << solver.get_ok_variants() << "\n"
              << "QR & Residualize Time:    " << solver.get_precomputation_time_ms() << " ms\n"
              << "Chunk Streaming Time:     " << solver.get_streaming_time_ms() << " ms\n"
              << "Output Path:              " << config.output_path << "\n"
              << "=========================================================" << std::endl;

    return 0;
}
