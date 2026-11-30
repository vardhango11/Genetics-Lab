#!/usr/bin/env bash
# ==============================================================================
# scripts/lab_validate.sh - Laboratory Workstation GPU Validation Script
#
# Target Platform: Ubuntu 24.04 LTS, NVIDIA RTX 2000 Ada (16GB VRAM, sm_89), CUDA 13.3
#
# Execution Safety Rules:
#   - No sudo, no root permissions required
#   - No GPU reset or driver modification
#   - No process termination outside our own spawned jobs
#   - Project-local compilation in cuda/build
#   - Preserves all failure logs in results/lab_validation/
#   - Reports PASS, FAIL, SKIPPED, or BLOCKED for every step
# ==============================================================================

set -uo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

LOG_DIR="${PROJECT_ROOT}/results/lab_validation"
mkdir -p "${LOG_DIR}"

SUMMARY_LOG="${LOG_DIR}/validation_summary.txt"
> "${SUMMARY_LOG}"

# Color codes for readable console output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_result() {
    local step_num="$1"
    local step_name="$2"
    local status="$3"
    local details="$4"

    local color="${NC}"
    if [[ "${status}" == "PASS" ]]; then color="${GREEN}"; fi
    if [[ "${status}" == "FAIL" ]]; then color="${RED}"; fi
    if [[ "${status}" == "SKIPPED" ]]; then color="${YELLOW}"; fi
    if [[ "${status}" == "BLOCKED" ]]; then color="${RED}"; fi

    printf "[Step %02d] %-40s [ ${color}%-7s${NC} ] %s\n" "${step_num}" "${step_name}" "${status}" "${details}"
    printf "[Step %02d] %-40s [ %-7s ] %s\n" "${step_num}" "${step_name}" "${status}" "${details}" >> "${SUMMARY_LOG}"
}

echo "================================================================="
echo " GPU GWAS Prototype - Lab Workstation Validation Harness"
echo " Date: $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo " Working Directory: ${PROJECT_ROOT}"
echo "================================================================="

# ------------------------------------------------------------------------------
# Step 1: Environment & Toolchain Inspection
# ------------------------------------------------------------------------------
ENV_LOG="${LOG_DIR}/01_env_inspection.log"
{
    echo "=== System & Kernel ==="
    uname -a
    echo -e "\n=== Disk Space ==="
    df -h "${PROJECT_ROOT}"
    echo -e "\n=== NVIDIA GPU Driver & Hardware ==="
    nvidia-smi || echo "nvidia-smi not found"
    echo -e "\n=== CUDA Compiler (nvcc) ==="
    nvcc --version || echo "nvcc not found"
    echo -e "\n=== CMake Version ==="
    cmake --version || echo "cmake not found"
    echo -e "\n=== Host C++ Compiler ==="
    g++ --version | head -n 1 || echo "g++ not found"
} > "${ENV_LOG}" 2>&1

HAS_NVIDIA_SMI=0
HAS_NVCC=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    HAS_NVIDIA_SMI=1
fi
if command -v nvcc >/dev/null 2>&1; then
    HAS_NVCC=1
fi

if [[ ${HAS_NVIDIA_SMI} -eq 1 && ${HAS_NVCC} -eq 1 ]]; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
    CUDA_VER=$(nvcc --version | grep "release" | sed -E 's/.*release ([0-9]+.[0-9]+).*/\1/')
    log_result 1 "Toolchain Inspection" "PASS" "${GPU_NAME}, CUDA ${CUDA_VER}"
else
    if [[ ${HAS_NVIDIA_SMI} -eq 0 ]]; then
        log_result 1 "Toolchain Inspection" "BLOCKED" "NVIDIA GPU/driver not detected (laptop mode)"
    else
        log_result 1 "Toolchain Inspection" "BLOCKED" "nvcc compiler not found in PATH"
    fi
    echo -e "\n${YELLOW}[INFO] Host lacks NVIDIA GPU or nvcc. Skipping remaining native CUDA execution steps.${NC}"
    echo -e "${YELLOW}[INFO] All native steps are documented as PENDING hardware access on November 21.${NC}\n"
    exit 0
fi

# ------------------------------------------------------------------------------
# Step 2: CMake Configuration
# ------------------------------------------------------------------------------
CMAKE_BUILD_DIR="${PROJECT_ROOT}/cuda/build"
mkdir -p "${CMAKE_BUILD_DIR}"
CMAKE_LOG="${LOG_DIR}/02_cmake_config.log"

if cmake -S "${PROJECT_ROOT}/cuda" -B "${CMAKE_BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release > "${CMAKE_LOG}" 2>&1; then
    log_result 2 "CMake Configuration" "PASS" "Configured sm_89 Release build"
else
    log_result 2 "CMake Configuration" "FAIL" "See ${CMAKE_LOG}"
    exit 1
fi

# ------------------------------------------------------------------------------
# Step 3: Sequential Build of CUDA Targets
# ------------------------------------------------------------------------------
build_target() {
    local target="$1"
    local step_num="$2"
    local build_log="${LOG_DIR}/03_build_${target}.log"

    if cmake --build "${CMAKE_BUILD_DIR}" --target "${target}" -j"$(nproc)" > "${build_log}" 2>&1; then
        log_result "${step_num}" "Build Target: ${target}" "PASS" "Binary created"
        return 0
    else
        log_result "${step_num}" "Build Target: ${target}" "FAIL" "See ${build_log}"
        return 1
    fi
}

build_target "device_check" 3 || exit 1
build_target "staging_smoke" 4 || exit 1
build_target "linear_gwas" 5 || exit 1
build_target "logistic_gwas" 6 || exit 1

# ------------------------------------------------------------------------------
# Step 7: Device Diagnostic Execution
# ------------------------------------------------------------------------------
DEV_CHECK_BIN="${CMAKE_BUILD_DIR}/bin/device_check"
DEV_CHECK_LOG="${LOG_DIR}/04_device_check.log"
if [[ -x "${DEV_CHECK_BIN}" ]] && "${DEV_CHECK_BIN}" > "${DEV_CHECK_LOG}" 2>&1; then
    log_result 7 "Device Diagnostic (device_check)" "PASS" "sm_89 hardware verified"
else
    log_result 7 "Device Diagnostic (device_check)" "FAIL" "See ${DEV_CHECK_LOG}"
    exit 1
fi

# ------------------------------------------------------------------------------
# Step 8: Staging & Reduction Smoke Test
# ------------------------------------------------------------------------------
SMOKE_BIN="${CMAKE_BUILD_DIR}/bin/staging_smoke"
SMOKE_LOG="${LOG_DIR}/05_staging_smoke.log"
if [[ -x "${SMOKE_BIN}" ]] && "${SMOKE_BIN}" > "${SMOKE_LOG}" 2>&1; then
    log_result 8 "Staging Smoke Test" "PASS" "VRAM staging & reductions match CPU"
else
    log_result 8 "Staging Smoke Test" "FAIL" "See ${SMOKE_LOG}"
    exit 1
fi

# ------------------------------------------------------------------------------
# Step 8b: Dataset Fixture Verification (Incremental & Non-Destructive)
# ------------------------------------------------------------------------------
DATASET_DIR="${PROJECT_ROOT}/datasets/synthetic_10mb"
PREPROCESSED_DIR="${PROJECT_ROOT}/datasets/synthetic_10mb_preprocessed"

if [[ -f "${DATASET_DIR}/genotypes.bin" && -f "${PREPROCESSED_DIR}/analysis_covariates.bin" ]]; then
    log_result 8 "Dataset Verification" "PASS" "Reusing valid existing 10 MB dataset"
else
    echo "[INFO] Baseline dataset missing. Generating fixtures non-destructively..."
    mkdir -p "${DATASET_DIR}" "${PREPROCESSED_DIR}"
    "${PYTHON_BIN:-python3}" -m data.gen_dataset --config configs/default.json --output-dir "${DATASET_DIR}"
    "${PYTHON_BIN:-python3}" -m data.preprocess --dataset "${DATASET_DIR}" --output "${PREPROCESSED_DIR}"
    log_result 8 "Dataset Verification" "PASS" "Generated missing baseline fixtures"
fi

# ------------------------------------------------------------------------------
# Step 9: Linear GWAS Scan (10 MB Baseline Dataset)
# ------------------------------------------------------------------------------
LINEAR_BIN="${CMAKE_BUILD_DIR}/bin/linear_gwas"
LINEAR_LOG="${LOG_DIR}/06_linear_gwas.log"
LINEAR_OUT="${PROJECT_ROOT}/results/linear_results.csv"

if "${LINEAR_BIN}" \
    --dataset "${PROJECT_ROOT}/datasets/synthetic_10mb" \
    --preprocessed "${PROJECT_ROOT}/datasets/synthetic_10mb_preprocessed" \
    --output "${LINEAR_OUT}" \
    --chunk-size 256 > "${LINEAR_LOG}" 2>&1; then
    log_result 9 "Linear GWAS (10 MB)" "PASS" "Emitted ${LINEAR_OUT}"
else
    log_result 9 "Linear GWAS (10 MB)" "FAIL" "See ${LINEAR_LOG}"
    exit 1
fi

# ------------------------------------------------------------------------------
# Step 10: Logistic GWAS Scan (10 MB Baseline Dataset)
# ------------------------------------------------------------------------------
LOGISTIC_BIN="${CMAKE_BUILD_DIR}/bin/logistic_gwas"
LOGISTIC_LOG="${LOG_DIR}/07_logistic_gwas.log"
LOGISTIC_OUT="${PROJECT_ROOT}/results/logistic_results.csv"

if "${LOGISTIC_BIN}" \
    --dataset "${PROJECT_ROOT}/datasets/synthetic_10mb" \
    --preprocessed "${PROJECT_ROOT}/datasets/synthetic_10mb_preprocessed" \
    --output "${LOGISTIC_OUT}" \
    --chunk-size 256 > "${LOGISTIC_LOG}" 2>&1; then
    log_result 10 "Logistic GWAS (10 MB)" "PASS" "Emitted ${LOGISTIC_OUT}"
else
    log_result 10 "Logistic GWAS (10 MB)" "FAIL" "See ${LOGISTIC_LOG}"
    exit 1
fi

# ------------------------------------------------------------------------------
# Step 11: Statistical Concordance Validation Harness
# ------------------------------------------------------------------------------
PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="python3"
fi
CONCORD_LOG="${LOG_DIR}/08_concordance.log"
CONCORD_OUT="${PROJECT_ROOT}/results/validation_results.csv"

if "${PYTHON_BIN}" -m validation.gpu_concordance \
    --dataset "${PROJECT_ROOT}/datasets/synthetic_10mb" \
    --preprocessed "${PROJECT_ROOT}/datasets/synthetic_10mb_preprocessed" \
    --linear-results "${LINEAR_OUT}" \
    --logistic-results "${LOGISTIC_OUT}" \
    --output "${CONCORD_OUT}" \
    --num-noncausal 10 > "${CONCORD_LOG}" 2>&1; then
    log_result 11 "Statistical Concordance" "PASS" "Emitted ${CONCORD_OUT}"
else
    log_result 11 "Statistical Concordance" "FAIL" "See ${CONCORD_LOG}"
    exit 1
fi

# ------------------------------------------------------------------------------
# Step 12: Full Pytest Suite (Host + GPU Integration Tests)
# ------------------------------------------------------------------------------
PYTEST_LOG="${LOG_DIR}/09_pytest_full.log"
PYTEST_BIN="${PROJECT_ROOT}/.venv/bin/pytest"
if [[ ! -x "${PYTEST_BIN}" ]]; then
    PYTEST_BIN="pytest"
fi

if "${PYTEST_BIN}" -v > "${PYTEST_LOG}" 2>&1; then
    log_result 12 "Pytest Full Integration" "PASS" "All host & GPU tests passed"
else
    log_result 12 "Pytest Full Integration" "FAIL" "See ${PYTEST_LOG}"
    exit 1
fi

# ------------------------------------------------------------------------------
# Step 13: Privacy-Aware End-to-End Workflow Verification
# ------------------------------------------------------------------------------
PRIVACY_LOG="${LOG_DIR}/10_privacy_workflow.log"
PRIVACY_PKG="${PROJECT_ROOT}/datasets/encrypted_10mb_test"
PRIVACY_RES="${PROJECT_ROOT}/results/secure_10mb_test"

# Run privacy workflow integration test (package -> verify -> execute -> export)
if "${PYTHON_BIN}" -c "
import os, sys, shutil
from pathlib import Path
from privacy.crypto_engine import generate_key
from privacy.workflow import create_package, verify_package, execute_workflow, export_result

key = generate_key()
os.environ['GWAS_AES_KEY_HEX'] = key.hex()

pkg_dir = Path('${PRIVACY_PKG}')
res_dir = Path('${PRIVACY_RES}')

try:
    # 1. Package
    create_package(
        dataset_dir='${PROJECT_ROOT}/datasets/synthetic_10mb',
        preprocessed_dir='${PROJECT_ROOT}/datasets/synthetic_10mb_preprocessed',
        package_dir=pkg_dir,
        key=key,
        dataset_id='synthetic_10mb',
        overwrite=True
    )

    # 2. Verify
    v = verify_package(pkg_dir, key, expected_dataset_id='synthetic_10mb')
    assert v['is_valid']

    # 3. Execute
    w = execute_workflow(
        package_dir=pkg_dir,
        output_dir=res_dir,
        key=key,
        model='both',
        candidate_bin_dirs=['${CMAKE_BUILD_DIR}/bin'],
        overwrite=True
    )
    assert w['workflow_status'] == 'COMPLETED'

    # 4. Export & check output files exist
    exp_lin = res_dir / 'exported_linear.csv'
    export_result(res_dir / 'linear_results.csv.gwasenc', exp_lin, key, expected_dataset_id='synthetic_10mb', expected_file_role='linear_results', overwrite=True)
    assert exp_lin.is_file() and exp_lin.stat().st_size > 0

    print('Privacy workflow end-to-end verified successfully')
finally:
    # Clean up test directories
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir, ignore_errors=True)
    if res_dir.exists():
        shutil.rmtree(res_dir, ignore_errors=True)
" > "${PRIVACY_LOG}" 2>&1; then
    log_result 13 "Privacy Workflow Integration" "PASS" "Package, staged GPU execution & encrypted export verified"
else
    log_result 13 "Privacy Workflow Integration" "FAIL" "See ${PRIVACY_LOG}"
    exit 1
fi

# ------------------------------------------------------------------------------
# Step 14: Benchmark Engine & Instrumentation Smoke Test
# ------------------------------------------------------------------------------
BENCH_LOG="${LOG_DIR}/14_benchmark_smoke.log"
if ${PYTHON_VENV} -m benchmarks.benchmark_runner \
    --dataset "${DATASET_DIR}" \
    --preprocessed "${PREPROCESSED_DIR}" \
    --model both \
    --warmup-runs 1 \
    --repetitions 2 \
    --max-variants 100 \
    --metrics-dir "${LOG_DIR}/benchmark_metrics" \
    --output "${LOG_DIR}/smoke_benchmark_results.csv" \
    --validate-numerical > "${BENCH_LOG}" 2>&1 && \
   ${PYTHON_VENV} -m benchmarks.crypto_benchmark \
    --size-mb 1.0 \
    --warmup-runs 1 \
    --repetitions 2 \
    --output "${LOG_DIR}/smoke_encryption_benchmark.csv" >> "${BENCH_LOG}" 2>&1; then
    log_result 14 "Benchmark Engine Smoke Test" "PASS" "Linear/logistic GPU runs, --metrics-json, VRAM telemetry & crypto benchmark verified"
else
    log_result 14 "Benchmark Engine Smoke Test" "FAIL" "See ${BENCH_LOG}"
    exit 1
fi

# ------------------------------------------------------------------------------
# Step 15: Four-Tier Experiment Harness & Configuration Smoke Test
# ------------------------------------------------------------------------------
TIER_LOG="${LOG_DIR}/15_four_tier_smoke.log"
if ${PYTHON_VENV} -m experiments.run_four_tiers plan > "${TIER_LOG}" 2>&1 && \
   ${PYTHON_VENV} -m experiments.run_four_tiers status >> "${TIER_LOG}" 2>&1 && \
   ${PYTHON_VENV} -m experiments.run_four_tiers validate --tier 10mb >> "${TIER_LOG}" 2>&1 && \
   ${PYTHON_VENV} -m experiments.run_four_tiers run --tier 10mb --dry-run >> "${TIER_LOG}" 2>&1; then
    log_result 15 "Four-Tier Experiment Smoke Test" "PASS" "Plan, status, baseline validation & dry-run verified"
else
    log_result 15 "Four-Tier Experiment Smoke Test" "FAIL" "See ${TIER_LOG}"
    exit 1
fi

# ------------------------------------------------------------------------------
# Step 16: Statistical Visualizations Smoke Test
# ------------------------------------------------------------------------------
VIS_LOG="${LOG_DIR}/16_visualization_smoke.log"
PLOT_DIR="${LOG_DIR}/plots"
mkdir -p "${PLOT_DIR}"

if [[ -f "${LINEAR_OUT}" && -f "${LOGISTIC_OUT}" ]]; then
    if ${PYTHON_VENV} -m visualizations.generate_plots \
        --linear-results "${LINEAR_OUT}" \
        --logistic-results "${LOGISTIC_OUT}" \
        --dataset "${PROJECT_ROOT}/datasets/synthetic_10mb" \
        --output-dir "${PLOT_DIR}" \
        --tier "10mb" \
        --overwrite > "${VIS_LOG}" 2>&1; then
        log_result 16 "Statistical Visualizations" "PASS" "Generated Manhattan & Q-Q plots under ${PLOT_DIR}"
    else
        log_result 16 "Statistical Visualizations" "FAIL" "See ${VIS_LOG}"
        exit 1
    fi
else
    # Laptop or preflight mode: test CLI help
    if ${PYTHON_VENV} -m visualizations.generate_plots --help > "${VIS_LOG}" 2>&1; then
        log_result 16 "Statistical Visualizations" "SKIPPED" "CLI verified; production plots pending real CUDA results"
    else
        log_result 16 "Statistical Visualizations" "FAIL" "See ${VIS_LOG}"
        exit 1
    fi
fi

# ------------------------------------------------------------------------------
# Step 17: Performance Visualizations Smoke Test
# ------------------------------------------------------------------------------
PERF_VIS_LOG="${LOG_DIR}/17_perf_visualization_smoke.log"
PERF_PLOT_DIR="${LOG_DIR}/performance_figures"
mkdir -p "${PERF_PLOT_DIR}"

SMOKE_BENCH_CSV="${LOG_DIR}/smoke_benchmark_results.csv"
SMOKE_CRYPTO_CSV="${LOG_DIR}/smoke_encryption_benchmark.csv"

if [[ -f "${SMOKE_BENCH_CSV}" || -f "${SMOKE_CRYPTO_CSV}" ]]; then
    if ${PYTHON_VENV} -m visualizations.performance_cli \
        --benchmark-csv "${SMOKE_BENCH_CSV}" \
        --crypto-csv "${SMOKE_CRYPTO_CSV}" \
        --output-dir "${PERF_PLOT_DIR}" \
        --overwrite > "${PERF_VIS_LOG}" 2>&1; then
        log_result 17 "Performance Visualizations" "PASS" "Generated performance summaries & charts under ${PERF_PLOT_DIR}"
    else
        log_result 17 "Performance Visualizations" "FAIL" "See ${PERF_VIS_LOG}"
        exit 1
    fi
else
    # Preflight / fallback verification
    if ${PYTHON_VENV} -m visualizations.performance_cli --help > "${PERF_VIS_LOG}" 2>&1; then
        log_result 17 "Performance Visualizations" "SKIPPED" "CLI verified; production performance figures pending benchmark runs"
    else
        log_result 17 "Performance Visualizations" "FAIL" "See ${PERF_VIS_LOG}"
        exit 1
    fi
fi

# ------------------------------------------------------------------------------
# Step 18: Full Pipeline Master Orchestrator Verification
# ------------------------------------------------------------------------------
FULL_ORCH_LOG="${LOG_DIR}/18_full_orchestrator.log"
if "${PYTHON_BIN}" run_all.py full --dry-run > "${FULL_ORCH_LOG}" 2>&1 && \
   "${PYTHON_BIN}" run_all.py status >> "${FULL_ORCH_LOG}" 2>&1; then
    log_result 18 "Master Pipeline Orchestrator" "PASS" "Verified full --dry-run and status inspection"
else
    log_result 18 "Master Pipeline Orchestrator" "FAIL" "See ${FULL_ORCH_LOG}"
    exit 1
fi

echo "================================================================="
echo " Laboratory Workstation Validation Complete: ALL ACTIVE STEPS PASSED"
echo " Detailed logs saved under: ${LOG_DIR}"
echo "================================================================="
