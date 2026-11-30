"""
tests/test_foundation.py - Foundational test suite for the GWAS research prototype.
Verifies project directories, configuration parsing, CLI subcommands, and environment.
Does not require an NVIDIA GPU to pass.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_required_directories():
    """Verify all foundational directories specified in the architecture exist."""
    required = [
        "configs",
        "data",
        "cuda",
        "cuda/common",
        "privacy",
        "validation",
        "benchmarks",
        "visualizations",
        "tests",
        "scripts",
        "datasets",
        "results",
    ]
    for rel_path in required:
        target = PROJECT_ROOT / rel_path
        assert target.is_dir(), f"Required directory missing: {rel_path}"


def test_config_loading():
    """Verify that configs/default.json exists and loads as valid JSON."""
    cfg_file = PROJECT_ROOT / "configs" / "default.json"
    assert cfg_file.is_file(), "default.json does not exist"
    with open(cfg_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, dict), "Config root must be a JSON object"


def test_config_validation():
    """Verify required top-level configuration sections and data contracts."""
    cfg_file = PROJECT_ROOT / "configs" / "default.json"
    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # 1. Metadata
    assert "project_metadata" in cfg
    assert cfg["project_metadata"]["random_seed"] == 42

    # 2. Dataset specifications & Data contract
    ds = cfg.get("dataset_specifications", {})
    tiers = ds.get("workload_tiers", {})
    for expected_tier in ["tier_10mb", "tier_100mb", "tier_250mb", "tier_1gb"]:
        assert expected_tier in tiers, f"Missing workload tier: {expected_tier}"

    rep = ds.get("data_representation", {})
    assert rep.get("genotype_dtype") == "float32"
    assert rep.get("orientation") == "variant_major"
    assert rep.get("genotype_encoding") == [0.0, 1.0, 2.0]

    # 3. Statistical Models
    models = cfg.get("statistical_models", {})
    assert "linear_gwas" in models
    assert "logistic_gwas" in models
    assert models["linear_gwas"]["algorithm"] == "Frisch-Waugh-Lovell (FWL) orthogonal projection"
    assert models["logistic_gwas"]["provisional_settings"]["max_iterations"] == 25

    # 4. Confidentiality
    crypto = cfg.get("confidentiality", {})
    assert crypto.get("mode") == "AES-128-GCM"
    assert "key" not in crypto, "Encryption keys must never be committed to configs"

    # 5. Hardware Target
    hw = cfg.get("hardware_targets", {})
    assert hw.get("workstation", {}).get("cuda_compute_capability") == "sm_89"


def test_output_directories_writable(tmp_path):
    """Verify results and datasets output directories are writable."""
    for out_name in ["results", "datasets"]:
        out_dir = PROJECT_ROOT / out_name
        test_file = out_dir / ".test_write.tmp"
        try:
            test_file.write_text("ok", encoding="utf-8")
            assert test_file.read_text(encoding="utf-8") == "ok"
        finally:
            if test_file.exists():
                test_file.unlink()


def test_cli_doctor():
    """Verify that 'python run_all.py doctor' executes and returns exit code 0."""
    run_script = PROJECT_ROOT / "run_all.py"
    proc = subprocess.run(
        [sys.executable, str(run_script), "doctor"],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.returncode == 0, f"doctor command failed: {proc.stderr}"
    assert "Privacy-Aware GPU-Based GWAS Prototype - System Doctor" in proc.stdout
    assert "Python Version:" in proc.stdout


def test_cli_smoke():
    """Verify that 'python run_all.py smoke' runs cleanly."""
    if os.environ.get("_GWAS_IN_SMOKE"):
        pytest.skip("Skipping nested smoke call to avoid recursive loop")
    run_script = PROJECT_ROOT / "run_all.py"
    proc = subprocess.run(
        [sys.executable, str(run_script), "smoke"],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.returncode == 0, f"smoke command failed: {proc.stderr}"
    assert "Foundation Smoke Test PASSED cleanly" in proc.stdout


def test_cli_full_not_implemented():
    """Verify that 'python run_all.py full' correctly exits with a nonzero code and error message."""
    run_script = PROJECT_ROOT / "run_all.py"
    proc = subprocess.run(
        [sys.executable, str(run_script), "full"],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.returncode != 0, "full mode should exit with non-zero return code"
    combined_output = proc.stdout + proc.stderr
    assert "confirm-gpu-run" in combined_output or "NOT IMPLEMENTED" in combined_output
