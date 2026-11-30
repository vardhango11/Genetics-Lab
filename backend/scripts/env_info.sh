#!/usr/bin/env bash
# ==============================================================================
# scripts/env_info.sh
# Prints a concise summary of the host OS, CPU, memory, Python, and GPU environment.
# ==============================================================================

set -uo pipefail

echo "========================================================="
echo " System & Execution Environment Diagnostic Summary"
echo "========================================================="

echo -n "Operating System:     "
if command -v lsb_release &>/dev/null; then
    lsb_release -d | cut -f2
elif [ -f /etc/os-release ]; then
    grep PRETTY_NAME /etc/os-release | cut -d= -f2 | tr -d '"'
else
    uname -s
fi

echo "Kernel & Arch:        $(uname -s) $(uname -r) ($(uname -m))"
echo "Host Name:            $(hostname)"
echo "CPU Model:            $(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2 | sed 's/^[ \t]*//' || echo 'Unknown')"
echo "CPU Cores:            $(nproc)"
echo "Total System RAM:     $(free -h | awk '/^Mem:/ {print $2}')"

echo "---------------------------------------------------------"
echo "Python Runtime:       $(python3 --version 2>&1)"
echo "Virtualenv Active:    ${VIRTUAL_ENV:-None}"

if [ -f "/home/ankit2327/ankitSD/project/.venv/bin/python" ]; then
    echo "Project .venv Python: $(/home/ankit2327/ankitSD/project/.venv/bin/python --version 2>&1)"
else
    echo "Project .venv Python: Not found"
fi

echo "---------------------------------------------------------"
echo -n "NVIDIA GPU Status:    "
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
else
    echo "No NVIDIA GPU detected on this host (Laptop Development Mode)"
fi

echo -n "CUDA Compiler (nvcc): "
if command -v nvcc &>/dev/null; then
    nvcc --version | grep "release" || true
else
    echo "Not installed on this host"
fi

echo "========================================================="
