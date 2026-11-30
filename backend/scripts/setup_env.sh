#!/usr/bin/env bash
# ==============================================================================
# scripts/setup_env.sh
# Sets up the local Python virtual environment for the GWAS prototype.
# Works without root/sudo privileges on Debian and Ubuntu.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=== Initializing Python Environment for GWAS Research Prototype ==="
echo "Project Root: ${PROJECT_ROOT}"

# 1. Verify Python availability and version
if ! command -v python3 &>/dev/null; then
    echo "[ERROR] python3 could not be found. Please install Python 3.11+."
    exit 1
fi

PY_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Detected Python version: ${PY_VERSION}"

# Check for Python 3.11 or newer
python3 -c 'import sys; assert sys.version_info >= (3, 11), f"Python 3.11+ required, found {sys.version}"'

# 2. Create local virtual environment if it does not exist
VENV_DIR="${PROJECT_ROOT}/.venv"

if [ ! -d "${VENV_DIR}" ]; then
    echo "Creating virtual environment at ${VENV_DIR}..."
    python3 -m venv "${VENV_DIR}"
else
    echo "Virtual environment already exists at ${VENV_DIR}."
fi

# 3. Upgrade pip and install requirements
echo "Installing project dependencies into virtual environment..."
"${VENV_DIR}/bin/pip" install --upgrade pip

if [ -f "${PROJECT_ROOT}/requirements-dev.txt" ]; then
    echo "Installing from requirements-dev.txt..."
    "${VENV_DIR}/bin/pip" install -r "${PROJECT_ROOT}/requirements-dev.txt"
else
    echo "Installing from requirements.txt..."
    "${VENV_DIR}/bin/pip" install -r "${PROJECT_ROOT}/requirements.txt"
fi

# 4. Verify imports
echo "Verifying installed packages..."
"${VENV_DIR}/bin/python" -c "
import numpy
import scipy
import pandas
import statsmodels
import cryptography
import matplotlib
import pytest
print('[SUCCESS] All required Python dependencies verified successfully.')
"

echo "=== Environment Setup Complete ==="
echo "To activate this environment manually, run:"
echo "    source ${PROJECT_ROOT}/.venv/bin/activate"
