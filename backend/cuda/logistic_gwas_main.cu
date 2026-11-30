#include "logistic_gwas.cuh"

#include <iostream>
#include <string>
#include <vector>
#include <cstdlib>
#include <filesystem>

namespace fs = std::filesystem;

void print_usage(const char* prog_name) {
    std::cout << "Usage: " << prog_name << " [options]\n"
              << "Options:\n"
              << "  --dataset <dir>         Path to raw dataset directory (genotypes.bin, variants.csv)\n"
              << "  --preprocessed <dir>    Path to preprocessed directory (covariates, binary phenotype, indices)\n"
              << "  --output <file>         Path for output CSV results [default: results/logistic_results.csv]\n"
              << "  --device <int>          CUDA device index [default: 0]\n"
              << "  --chunk-size <int>      Variants per streaming chunk [default: 512, 0 for auto-plan]\n"
              << "  --max-variants <int>    Maximum variants to process (0 for all) [default: 0]\n"
              << "  --max-iterations <int>  Maximum IRLS iterations per variant [default: 25]\n"
              << "  --tolerance <double>    Parameter convergence step tolerance [default: 1e-6]\n"
              << "  --metrics-json <file>   Path for machine-readable performance metrics JSON [optional]\n"
              << "  --help, -h              Show this help message and exit\n"
              << "\nExample:\n"
              << "  " << prog_name << " --dataset datasets/synthetic_10mb \\\n"
              << "                  --preprocessed datasets/synthetic_10mb_preprocessed \\\n"
              << "                  --output results/logistic_results.csv\n";
}

int main(int argc, char* argv[]) {
    gwas::LogisticGWASConfig config;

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
        } else if (arg == "--device" && i + 1 < argc) {
            config.device_id = std::stoi(argv[++i]);
        } else if (arg == "--chunk-size" && i + 1 < argc) {
            config.chunk_size = std::stoull(argv[++i]);
        } else if (arg == "--max-variants" && i + 1 < argc) {
            config.max_variants = std::stoull(argv[++i]);
        } else if (arg == "--max-iterations" && i + 1 < argc) {
            config.max_iterations = std::stoi(argv[++i]);
        } else if (arg == "--tolerance" && i + 1 < argc) {
            config.tolerance = std::stod(argv[++i]);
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

    // Ensure output parent directory exists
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
              << "CUDA Covariate-Adjusted Logistic GWAS (Newton-Raphson)\n"
              << "=========================================================\n"
              << "Dataset dir:        " << config.dataset_dir << "\n"
              << "Preprocessed dir:   " << config.preprocessed_dir << "\n"
              << "Output CSV:         " << config.output_path << "\n"
              << "Target Device:      CUDA Device " << config.device_id << "\n"
              << "Chunk size:         " << (config.chunk_size == 0 ? "Auto-planned" : std::to_string(config.chunk_size)) << "\n"
              << "Max variants:       " << (config.max_variants == 0 ? "All" : std::to_string(config.max_variants)) << "\n"
              << "Max iterations:     " << config.max_iterations << "\n"
              << "Convergence tol:    " << config.tolerance << "\n"
              << "=========================================================" << std::endl;

    gwas::LogisticGWASSolver solver(config);

    if (!solver.initialize()) {
        std::cerr << "Fatal: Failed to initialize Logistic GWAS solver." << std::endl;
        return 1;
    }

    if (!solver.run()) {
        std::cerr << "Fatal: Failed during GPU Logistic GWAS execution." << std::endl;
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
              << "Logistic GWAS Run Summary\n"
              << "=========================================================\n"
              << "Total Variants Processed: " << solver.get_processed_variants() << "\n"
              << "Valid (OK) Associations:  " << solver.get_ok_variants() << "\n"
              << "Separated Variants:       " << solver.get_separated_variants() << "\n"
              << "Non-Converged Variants:   " << solver.get_nonconverged_variants() << "\n"
              << "Kernel Execution Time:    " << solver.get_execution_time_ms() << " ms\n"
              << "Output Path:              " << config.output_path << "\n"
              << "=========================================================" << std::endl;

    return 0;
}
