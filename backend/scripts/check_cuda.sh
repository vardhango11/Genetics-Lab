#!/usr/bin/env bash
# ==============================================================================
# scripts/check_cuda.sh
# Diagnostic script to check CUDA toolchain, compilers, and hardware devices.
# Safe to run on both the development laptop (no GPU) and lab workstation.
# ==============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "========================================================="
echo " CUDA Toolchain & Hardware Capability Inspection"
echo " Project: Privacy-Aware GPU-Based GWAS Prototype"
echo "========================================================="

# 1. Check C++ Compiler
echo -n "[1/5] Checking C++ Host Compiler (g++ / clang++)... "
if command -v g++ &>/dev/null; then
    CXX_VER=$(g++ --version | head -n 1)
    echo "FOUND: ${CXX_VER}"
elif command -v clang++ &>/dev/null; then
    CXX_VER=$(clang++ --version | head -n 1)
    echo "FOUND: ${CXX_VER}"
else
    echo "NOT FOUND"
fi

# 2. Check CMake
echo -n "[2/5] Checking CMake... "
if command -v cmake &>/dev/null; then
    CMAKE_VER=$(cmake --version | head -n 1)
    echo "FOUND: ${CMAKE_VER}"
else
    echo "NOT FOUND"
fi

# 3. Check NVIDIA Driver / Management Library
echo -n "[3/5] Checking NVIDIA Driver (nvidia-smi)... "
if command -v nvidia-smi &>/dev/null; then
    echo "FOUND"
    nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true
else
    echo "NOT FOUND (Expected on development laptop)"
fi

# 4. Check CUDA Compiler (nvcc)
echo -n "[4/5] Checking CUDA Compiler (nvcc)... "
if command -v nvcc &>/dev/null; then
    NVCC_VER=$(nvcc --version | grep "release" || true)
    echo "FOUND: ${NVCC_VER}"
    HAS_NVCC=true
elif [ -x "/usr/local/cuda/bin/nvcc" ]; then
    NVCC_VER=$(/usr/local/cuda/bin/nvcc --version | grep "release" || true)
    echo "FOUND at /usr/local/cuda/bin/nvcc: ${NVCC_VER}"
    export PATH="/usr/local/cuda/bin:${PATH}"
    HAS_NVCC=true
else
    echo "NOT FOUND (Development laptop mode: Python-only execution active)"
    HAS_NVCC=false
fi

# 5. Optional Compilation of Diagnostic Utility
echo "[5/5] CUDA Diagnostic Compilation Evaluation:"
if [ "${HAS_NVCC}" = true ]; then
    echo "  Attempting diagnostic compilation with CMake..."
    BUILD_DIR="${PROJECT_ROOT}/build"
    mkdir -p "${BUILD_DIR}"
    cd "${BUILD_DIR}"
    
    if cmake "${PROJECT_ROOT}/cuda" -DCMAKE_BUILD_TYPE=Release && cmake --build . --target device_check; then
        echo "  [SUCCESS] Compiled 'device_check' utility."
        echo "  Running device_check..."
        "${BUILD_DIR}/bin/device_check" || true
    else
        echo "  [WARNING] CMake compilation failed or produced errors."
    fi
else
    echo "  [INFO] Skipping CUDA compilation: nvcc is not available on this host."
    echo "  CUDA compilation and sm_89 execution are scheduled for the lab workstation."
fi

echo "========================================================="
echo " Toolchain check complete."
echo "========================================================="
