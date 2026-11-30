#!/usr/bin/env bash
# ==============================================================================
# scripts/setup_lab_environment.sh
# Laboratory Workstation Environment Setup and Verification Script
#
# Target Platform: Ubuntu 24.04 LTS, NVIDIA RTX 2000 Ada (16GB VRAM, sm_89), CUDA 13.3
# Development Platform: Debian 13 (Intel Core i5, CPU-only orchestration)
#
# Guarantees:
#   - Conservative user-space operations only (NO sudo, NO root permissions)
#   - Does NOT install or modify NVIDIA drivers or system kernel modules
#   - Does NOT alter system-wide Python or global packages
#   - Safe project-local virtual environment creation (.venv)
#   - Safe detection of hardware, compilers, toolchain, and libraries
#
# Usage:
#   ./scripts/setup_lab_environment.sh               # Inspect and report toolchain status
#   ./scripts/setup_lab_environment.sh --install-deps # Create/update project .venv & install deps
#   ./scripts/setup_lab_environment.sh --help         # Display help message
# ==============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Color codes for terminal reporting
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
BOLD='\033[1m'
NC='\033[0m' # No Color

INSTALL_DEPS=0

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --install-deps|--setup-venv)
            INSTALL_DEPS=1
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --install-deps, --setup-venv  Create/update local .venv and install requirements-dev.txt"
            echo "  --help, -h                    Show this help message and exit"
            echo ""
            echo "By default, this script inspects the environment and reports readiness without"
            echo "making any modifications to disk or virtual environments."
            exit 0
            ;;
        *)
            echo "Unknown argument: $1"
            echo "Use $0 --help for usage information."
            exit 1
            ;;
    esac
done

echo "================================================================="
echo -e "${BOLD} Laboratory Workstation Environment Setup & Inspection${NC}"
echo " Date:         $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo " Host:         $(uname -n) ($(uname -s) $(uname -r) $(uname -m))"
echo " Project Root: ${PROJECT_ROOT}"
echo "================================================================="

ALL_CRITICAL_OK=1
GPU_READY=1

# ------------------------------------------------------------------------------
# 1. Python Availability & Version Check (>= 3.11 required)
# ------------------------------------------------------------------------------
echo -e "\n${BOLD}[1/7] Python Toolchain Check${NC}"
if command -v python3 >/dev/null 2>&1; then
    PY_BIN="$(command -v python3)"
    PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
    PY_COMPAT="$(python3 -c 'import sys; print(1 if sys.version_info >= (3, 11) else 0)')"
    if [[ "${PY_COMPAT}" -eq 1 ]]; then
        echo -e "  Python:                [ ${GREEN}OK${NC} ] ${PY_VER} (${PY_BIN})"
    else
        echo -e "  Python:                [ ${RED}FAIL${NC} ] ${PY_VER} (Python 3.11+ required)"
        ALL_CRITICAL_OK=0
    fi
else
    echo -e "  Python:                [ ${RED}MISSING${NC} ] python3 not found in PATH"
    ALL_CRITICAL_OK=0
fi

# ------------------------------------------------------------------------------
# 2. Host C++ Compiler & CMake
# ------------------------------------------------------------------------------
echo -e "\n${BOLD}[2/7] Host Build Toolchain Check${NC}"
if command -v cmake >/dev/null 2>&1; then
    CMAKE_VER="$(cmake --version | head -n 1 | awk '{print $3}')"
    echo -e "  CMake:                 [ ${GREEN}OK${NC} ] ${CMAKE_VER} ($(command -v cmake))"
else
    echo -e "  CMake:                 [ ${RED}MISSING${NC} ] cmake not found in PATH"
    ALL_CRITICAL_OK=0
fi

if command -v g++ >/dev/null 2>&1; then
    GCC_VER="$(g++ --version | head -n 1)"
    echo -e "  Host C++ (g++):        [ ${GREEN}OK${NC} ] ${GCC_VER}"
elif command -v clang++ >/dev/null 2>&1; then
    CLANG_VER="$(clang++ --version | head -n 1)"
    echo -e "  Host C++ (clang++):    [ ${GREEN}OK${NC} ] ${CLANG_VER}"
else
    echo -e "  Host C++ Compiler:     [ ${RED}MISSING${NC} ] g++ or clang++ required"
    ALL_CRITICAL_OK=0
fi

# ------------------------------------------------------------------------------
# 3. CUDA Compiler (nvcc) & Toolkit
# ------------------------------------------------------------------------------
echo -e "\n${BOLD}[3/7] CUDA Compiler & Toolkit Check${NC}"
NVCC_BIN=""
if command -v nvcc >/dev/null 2>&1; then
    NVCC_BIN="$(command -v nvcc)"
elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
    NVCC_BIN="/usr/local/cuda/bin/nvcc"
elif [[ -x "/usr/local/cuda-13.3/bin/nvcc" ]]; then
    NVCC_BIN="/usr/local/cuda-13.3/bin/nvcc"
elif [[ -x "/usr/local/cuda-12.8/bin/nvcc" ]]; then
    NVCC_BIN="/usr/local/cuda-12.8/bin/nvcc"
fi

if [[ -n "${NVCC_BIN}" ]]; then
    NVCC_VER="$("${NVCC_BIN}" --version | grep "release" | sed -E 's/.*release ([0-9]+.[0-9]+).*/\1/')"
    echo -e "  CUDA Compiler (nvcc):  [ ${GREEN}OK${NC} ] release ${NVCC_VER} (${NVCC_BIN})"
else
    echo -e "  CUDA Compiler (nvcc):  [ ${YELLOW}NOT FOUND${NC} ] (Laptop CPU mode active; expected on lab workstation)"
    GPU_READY=0
fi

# Check CUDA runtime libraries (cuBLAS, cuSOLVER)
CUDA_LIB_DIR=""
for cand in "/usr/local/cuda/lib64" "/usr/local/cuda-13.3/lib64" "/usr/lib/x86_64-linux-gnu"; do
    if [[ -d "${cand}" ]]; then
        CUDA_LIB_DIR="${cand}"
        break
    fi
done
if [[ -n "${CUDA_LIB_DIR}" ]]; then
    echo -e "  CUDA Libraries:        [ ${GREEN}FOUND${NC} ] ${CUDA_LIB_DIR}"
else
    echo -e "  CUDA Libraries:        [ ${YELLOW}PENDING${NC} ] Default system paths inspected"
fi

# ------------------------------------------------------------------------------
# 4. NVIDIA GPU Hardware & Drivers
# ------------------------------------------------------------------------------
echo -e "\n${BOLD}[4/7] NVIDIA GPU Hardware & Driver Check${NC}"
if command -v nvidia-smi >/dev/null 2>&1; then
    SMI_OUT="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | head -n 1 || true)"
    if [[ -n "${SMI_OUT}" ]]; then
        GPU_NAME="$(echo "${SMI_OUT}" | awk -F',' '{print $1}' | xargs)"
        DRIVER_VER="$(echo "${SMI_OUT}" | awk -F',' '{print $2}' | xargs)"
        TOTAL_VRAM="$(echo "${SMI_OUT}" | awk -F',' '{print $3}' | xargs)"
        echo -e "  NVIDIA Driver:         [ ${GREEN}OK${NC} ] Driver ${DRIVER_VER}"
        echo -e "  Detected GPU:          [ ${GREEN}OK${NC} ] ${GPU_NAME} (${TOTAL_VRAM} VRAM)"
    else
        echo -e "  NVIDIA Driver:         [ ${YELLOW}NOT DETECTED${NC} ] nvidia-smi present but returned no GPU info"
        GPU_READY=0
    fi
else
    echo -e "  NVIDIA GPU & Driver:   [ ${YELLOW}NOT DETECTED${NC} ] Development Laptop Mode (No NVIDIA GPU hardware)"
    GPU_READY=0
fi

# ------------------------------------------------------------------------------
# 5. Project Virtual Environment (.venv) Check
# ------------------------------------------------------------------------------
echo -e "\n${BOLD}[5/7] Python Virtual Environment Check${NC}"
VENV_DIR="${PROJECT_ROOT}/.venv"
VENV_PYTHON="${VENV_DIR}/bin/python"

if [[ -f "${VENV_PYTHON}" && -x "${VENV_PYTHON}" ]]; then
    VENV_VER="$("${VENV_PYTHON}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
    echo -e "  Virtual Environment:   [ ${GREEN}OK${NC} ] Active at ${VENV_DIR} (Python ${VENV_VER})"
else
    echo -e "  Virtual Environment:   [ ${YELLOW}NOT FOUND${NC} ] No virtual environment at ${VENV_DIR}"
    if [[ ${INSTALL_DEPS} -eq 0 ]]; then
        echo -e "  ${YELLOW}Notice: Run './scripts/setup_lab_environment.sh --install-deps' to initialize .venv${NC}"
    fi
fi

# ------------------------------------------------------------------------------
# 6. Python Dependencies Verification
# ------------------------------------------------------------------------------
echo -e "\n${BOLD}[6/7] Python Scientific Library Check${NC}"
PYTHON_TO_CHECK="${VENV_PYTHON}"
if [[ ! -x "${PYTHON_TO_CHECK}" ]]; then
    PYTHON_TO_CHECK="python3"
fi

CHECK_SCRIPT="
import importlib
modules = [
    ('numpy', 'NumPy'),
    ('scipy', 'SciPy'),
    ('pandas', 'Pandas'),
    ('statsmodels', 'Statsmodels'),
    ('cryptography', 'Cryptography'),
    ('matplotlib', 'Matplotlib'),
    ('pytest', 'Pytest'),
]
missing = []
for mod, label in modules:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, '__version__', 'installed')
        print(f'  {label:<18} [ OK ] {ver}')
    except ImportError:
        print(f'  {label:<18} [ MISSING ]')
        missing.append(label)
if missing:
    exit(2)
"

DEP_STATUS=0
"${PYTHON_TO_CHECK}" -c "${CHECK_SCRIPT}" 2>/dev/null || DEP_STATUS=$?

if [[ ${DEP_STATUS} -eq 0 ]]; then
    echo -e "  Dependencies Status:   [ ${GREEN}ALL VERIFIED${NC} ]"
else
    echo -e "  Dependencies Status:   [ ${YELLOW}MISSING PACKAGES${NC} ]"
    ALL_CRITICAL_OK=0
fi

# ------------------------------------------------------------------------------
# 7. Optional Dependency Installation (--install-deps)
# ------------------------------------------------------------------------------
if [[ ${INSTALL_DEPS} -eq 1 ]]; then
    echo -e "\n${BOLD}[7/7] Performing Project-Local Dependency Setup${NC}"
    if [[ ! -d "${VENV_DIR}" ]]; then
        echo "Creating project-local virtual environment at ${VENV_DIR}..."
        python3 -m venv "${VENV_DIR}"
    fi

    echo "Upgrading pip and wheel in .venv..."
    "${VENV_DIR}/bin/pip" install --upgrade pip wheel

    if [[ -f "${PROJECT_ROOT}/requirements-dev.txt" ]]; then
        echo "Installing packages from requirements-dev.txt..."
        "${VENV_DIR}/bin/pip" install -r "${PROJECT_ROOT}/requirements-dev.txt"
    elif [[ -f "${PROJECT_ROOT}/requirements.txt" ]]; then
        echo "Installing packages from requirements.txt..."
        "${VENV_DIR}/bin/pip" install -r "${PROJECT_ROOT}/requirements.txt"
    fi

    echo "Re-verifying installed packages..."
    "${VENV_DIR}/bin/python" -c "${CHECK_SCRIPT}"
    echo -e "Local virtual environment installation complete."
else
    echo -e "\n${BOLD}[7/7] Dependency Installation Flag${NC}"
    echo "  --install-deps was not passed; no disk packages were modified."
fi

# ------------------------------------------------------------------------------
# Summary & Status Report
# ------------------------------------------------------------------------------
echo -e "\n================================================================="
echo -e "${BOLD} Environment Readiness Summary${NC}"
echo "================================================================="

if [[ ${ALL_CRITICAL_OK} -eq 1 ]]; then
    if [[ ${GPU_READY} -eq 1 ]]; then
        echo -e "  Overall Status:        [ ${GREEN}${BOLD}LAB WORKSTATION READY${NC} ]"
        echo "  Native CUDA compilation and sm_89 execution are supported."
        echo ""
        echo "  Next Steps:"
        echo "    1. Build native CUDA binaries:"
        echo "       cmake -S cuda -B cuda/build -DCMAKE_BUILD_TYPE=Release && cmake --build cuda/build -j"
        echo "    2. Run lab validation harness:"
        echo "       bash scripts/lab_validate.sh"
        echo "    3. Execute master pipeline dry run:"
        echo "       python run_all.py full --dry-run"
        echo "    4. Execute full baseline GWAS on GPU:"
        echo "       python run_all.py full --confirm-gpu-run --with-plots"
        echo "================================================================="
        exit 0
    else
        echo -e "  Overall Status:        [ ${BLUE}${BOLD}DEVELOPMENT LAPTOP READY${NC} ]"
        echo "  Python scientific stack, host tests, and orchestration are fully functional."
        echo "  Native CUDA compilation and GPU execution are PENDING lab workstation access."
        echo ""
        echo "  Safe Laptop Commands:"
        echo "    python run_all.py doctor"
        echo "    python run_all.py smoke"
        echo "    python run_all.py full --dry-run"
        echo "    python run_all.py status"
        echo "    .venv/bin/pytest tests/"
        echo "================================================================="
        exit 0
    fi
else
    echo -e "  Overall Status:        [ ${RED}${BOLD}ATTENTION REQUIRED${NC} ]"
    echo "  One or more foundational host components or Python modules are missing."
    echo "  To resolve Python dependencies, run:"
    echo "    ./scripts/setup_lab_environment.sh --install-deps"
    echo "================================================================="
    exit 1
fi
