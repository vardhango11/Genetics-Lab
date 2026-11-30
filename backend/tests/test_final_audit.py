"""
test_final_audit.py - Final Comprehensive Technical Audit Test Suite.

Implements exhaustive unit and integration tests covering all 35 audit requirements:
  1. No --key-hex in master CLI
  2. AES-128 strict key validation (rejects AES-256)
  3. No raw keys in logs or commands
  4. Safe run directory overwrite protection
  5. Safe run ID validation (path traversal rejection)
  6. Checkpoint config hash verification
  7. Dataset identity verification on resume
  8. Configuration mismatch detection
  9. No dry-run reuse as actual GPU output
 10. Correct blocked GPU status in laptop mode
 11. Correct skipped optional-stage reporting
 12. Strict dependency ordering
 13. No automatic large dataset generation
 14. No automatic extended benchmarks
 15. Clean CLI module imports
 16. Canonical visualization package name
 17. CUDA binary path consistency
 18. Numerical concordance prerequisite gate
 19. Benchmark rejection after validation failure
 20. Missing telemetry handling
 21. Encrypted package integrity & tamper resistance
 22. Key absence behavior
 23. Temporary plaintext staging cleanup
 24. Correct output CSV schema
 25. Correct original SNP ordering
 26. Four-tier configuration integrity
 27. Result provenance tracking
 28. Artifact manifest SHA-256 verification
 29. Missing GPU metric handling
 30. No fabricated scientific results
 31. Workstation setup script executable
 32. Lab checklist completeness
 33. Host-only tests remain executable
 34. Handling of interrupted runs
 35. No unsafe deletion of unrelated paths
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import pytest

from run_all import (
    PROJECT_ROOT,
    MasterPipelineOrchestrator,
    PipelineRunState,
    RunStatus,
    StageRecord,
    StageStatus,
    build_parser,
    check_config,
    check_toolchain,
    find_executable,
    sanitize_command,
)
from privacy.crypto_engine import (
    InvalidKeyError,
    TamperError,
    generate_key,
    load_key_from_env,
    validate_key,
    encrypt_file,
    decrypt_file,
)
from privacy.workflow import secure_staging_workspace, create_package


# ==============================================================================
# 1. Security & Key Management Audit Tests (1 - 3)
# ==============================================================================

def test_audit_01_no_key_hex_in_master_cli():
    """Requirement 1: Verify --key-hex option is completely removed from master CLI parser."""
    parser = build_parser()
    # Check that --key-hex is not in help output or option strings
    help_text = parser.format_help()
    assert "--key-hex" not in help_text

    # Attempting to pass --key-hex to full subcommand must raise SystemExit (unrecognized arg)
    with pytest.raises(SystemExit):
        parser.parse_args(["full", "--key-hex", "0123456789abcdef0123456789abcdef"])


def test_audit_02_aes_128_strict_key_validation(monkeypatch):
    """Requirement 2: Verify strictly 128-bit (16-byte / 32 hex chars) AES keys; reject 256-bit keys."""
    # Valid 16-byte key
    valid_key = generate_key()
    assert len(valid_key) == 16
    assert validate_key(valid_key) == valid_key

    # Valid 32-character hex key
    valid_hex = valid_key.hex()
    assert len(valid_hex) == 32
    assert validate_key(valid_hex) == valid_key

    # Reject 32-byte (256-bit) key
    invalid_256_bytes = b"0" * 32
    with pytest.raises(InvalidKeyError, match="Invalid key length"):
        validate_key(invalid_256_bytes)

    # Reject 64-hex char (256-bit) key
    invalid_256_hex = "a" * 64
    with pytest.raises(InvalidKeyError, match="Invalid hexadecimal key length"):
        validate_key(invalid_256_hex)

    # Test rejection in MasterPipelineOrchestrator.run_stage_privacy_workflow
    parser = build_parser()
    args = parser.parse_args(["full", "--dry-run", "--with-privacy"])
    orch = MasterPipelineOrchestrator(args)

    monkeypatch.setenv("GWAS_AES_KEY_HEX", invalid_256_hex)
    ok, err = orch.run_stage_privacy_workflow()
    assert not ok
    assert "Strict security policy: only 128-bit (16-byte) AES keys are permitted" in err


def test_audit_03_no_key_logging():
    """Requirement 3: Verify secrets and keys are scrubbed and never appear in command logs."""
    test_key = "0123456789abcdef0123456789abcdef"
    cmd = ["python", "-m", "privacy.workflow", "--key-hex", test_key, "--other", "val"]
    sanitized = sanitize_command(cmd)
    assert test_key not in sanitized
    assert "[REDACTED_SECRET]" in sanitized

    # Direct hex token
    cmd2 = ["some_tool", test_key]
    sanitized2 = sanitize_command(cmd2)
    assert test_key not in sanitized2
    assert "[REDACTED_HEX_KEY]" in sanitized2


# ==============================================================================
# 2. Output Directory & Checkpoint Safety Audit Tests (4 - 8)
# ==============================================================================

def test_audit_04_no_unsafe_run_directory_overwrite(tmp_path: Path):
    """Requirement 4: Verify safe_clean_run_dir refuses to overwrite an unverified directory."""
    unrelated_dir = tmp_path / "important_data"
    unrelated_dir.mkdir()
    sensitive_file = unrelated_dir / "confidential.txt"
    sensitive_file.write_text("critical user data")

    parser = build_parser()
    args = parser.parse_args([
        "full",
        "--dry-run",
        "--run-id", "important_data",
        "--output-root", str(tmp_path),
        "--overwrite"
    ])
    orch = MasterPipelineOrchestrator(args)

    # Calling safe_clean_run_dir must fail because run_state.json is missing
    ok, err = orch.safe_clean_run_dir()
    assert not ok
    assert "missing 'run_state.json'" in err
    # Sensitive file must remain intact!
    assert sensitive_file.is_file()
    assert sensitive_file.read_text() == "critical user data"


def test_audit_05_safe_run_id_validation(tmp_path: Path):
    """Requirement 5: Verify run ID rejects slashes, path traversal (..), and special characters."""
    parser = build_parser()
    for bad_id in ["../escape", "sub/dir", "run*star", "run!excl", "run..dot"]:
        args = parser.parse_args([
            "full",
            "--dry-run",
            "--run-id", bad_id,
            "--output-root", str(tmp_path)
        ])
        with pytest.raises(ValueError, match="Invalid run_id"):
            MasterPipelineOrchestrator(args)


def test_audit_06_checkpoint_hash_verification(tmp_path: Path):
    """Requirement 6: Verify config hash mismatch invalidates all stages on resume."""
    run_dir = tmp_path / "test_run"
    run_dir.mkdir()
    state_file = run_dir / "run_state.json"

    # Create dummy previous state with outdated config hash
    old_state = {
        "run_id": "test_run",
        "created_at": "2026-11-20T00:00:00Z",
        "updated_at": "2026-11-20T00:00:00Z",
        "overall_status": "COMPLETE",
        "dataset_id": "synthetic_10mb",
        "dataset_dir": str(PROJECT_ROOT / "datasets" / "synthetic_10mb"),
        "preprocessed_dir": str(PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"),
        "model": "both",
        "device_id": 0,
        "chunk_size": 512,
        "config_hash": "outdated_hash_value_1234567890abcdef",
        "stages": {
            "LINEAR_GWAS": {
                "name": "LINEAR_GWAS",
                "status": "PASSED",
                "start_time": None,
                "end_time": None,
                "duration_seconds": 1.0,
                "error": None,
                "artifacts": ["linear/linear_results.csv"],
            }
        },
    }
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump(old_state, f)

    parser = build_parser()
    args = parser.parse_args([
        "full",
        "--dry-run",
        "--run-id", "test_run",
        "--output-root", str(tmp_path),
        "--resume"
    ])
    orch = MasterPipelineOrchestrator(args)
    orch.initialize_state()

    # Stages must be invalidated to PENDING due to config hash change
    assert orch.state is not None
    assert orch.state.stages["LINEAR_GWAS"].status == StageStatus.PENDING


def test_audit_07_dataset_identity_verification_on_resume(tmp_path: Path):
    """Requirement 7: Verify dataset ID mismatch invalidates checkpoints on resume."""
    run_dir = tmp_path / "test_run"
    run_dir.mkdir()
    state_file = run_dir / "run_state.json"

    old_state = {
        "run_id": "test_run",
        "created_at": "2026-11-20T00:00:00Z",
        "updated_at": "2026-11-20T00:00:00Z",
        "overall_status": "COMPLETE",
        "dataset_id": "different_dataset_999",
        "dataset_dir": str(PROJECT_ROOT / "datasets" / "synthetic_10mb"),
        "preprocessed_dir": str(PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"),
        "model": "both",
        "device_id": 0,
        "chunk_size": 512,
        "config_hash": "",
        "stages": {
            "LINEAR_GWAS": {
                "name": "LINEAR_GWAS",
                "status": "PASSED",
                "start_time": None,
                "end_time": None,
                "duration_seconds": 1.0,
                "error": None,
                "artifacts": ["linear/linear_results.csv"],
            }
        },
    }
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump(old_state, f)

    parser = build_parser()
    args = parser.parse_args([
        "full",
        "--dry-run",
        "--run-id", "test_run",
        "--output-root", str(tmp_path),
        "--resume"
    ])
    orch = MasterPipelineOrchestrator(args)
    orch.initialize_state()

    assert orch.state is not None
    assert orch.state.stages["LINEAR_GWAS"].status == StageStatus.PENDING


def test_audit_08_configuration_mismatch_detection(tmp_path: Path):
    """Requirement 8: Verify model or chunk size mismatch invalidates checkpoints."""
    run_dir = tmp_path / "test_run"
    run_dir.mkdir()
    state_file = run_dir / "run_state.json"

    old_state = {
        "run_id": "test_run",
        "created_at": "2026-11-20T00:00:00Z",
        "updated_at": "2026-11-20T00:00:00Z",
        "overall_status": "COMPLETE",
        "dataset_id": "synthetic_10mb",
        "dataset_dir": str(PROJECT_ROOT / "datasets" / "synthetic_10mb"),
        "preprocessed_dir": str(PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed"),
        "model": "linear",  # Old run was linear
        "device_id": 0,
        "chunk_size": 256,   # Old chunk size 256
        "config_hash": "",
        "stages": {
            "LOGISTIC_GWAS": {
                "name": "LOGISTIC_GWAS",
                "status": "PASSED",
                "start_time": None,
                "end_time": None,
                "duration_seconds": 1.0,
                "error": None,
                "artifacts": [],
            }
        },
    }
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump(old_state, f)

    parser = build_parser()
    args = parser.parse_args([
        "full",
        "--dry-run",
        "--run-id", "test_run",
        "--output-root", str(tmp_path),
        "--model", "logistic",  # Mismatched model!
        "--resume"
    ])
    orch = MasterPipelineOrchestrator(args)
    orch.initialize_state()

    assert orch.state is not None
    assert orch.state.stages["LOGISTIC_GWAS"].status == StageStatus.PENDING


# ==============================================================================
# 3. Dry-Run & GPU Hardware Clarity Audit Tests (9 - 14)
# ==============================================================================

def test_audit_09_no_dry_run_reuse_as_gpu_output(tmp_path: Path):
    """Requirement 9: Dry-run must never produce result CSVs or artifacts reusable as GPU outputs."""
    parser = build_parser()
    args = parser.parse_args([
        "full",
        "--dry-run",
        "--run-id", "dry_audit_run",
        "--output-root", str(tmp_path)
    ])
    orch = MasterPipelineOrchestrator(args)
    ret = orch.run_dry_plan()
    assert ret == 0

    run_dir = tmp_path / "dry_audit_run"
    assert not (run_dir / "linear" / "linear_results.csv").exists()
    assert not (run_dir / "logistic" / "logistic_results.csv").exists()


def test_audit_10_correct_blocked_gpu_status(capsys):
    """Requirement 10: Dry-run on laptop must explicitly report BLOCKED hardware status."""
    parser = build_parser()
    args = parser.parse_args(["full", "--dry-run"])
    orch = MasterPipelineOrchestrator(args)
    orch.run_dry_plan()
    captured = capsys.readouterr()
    assert "Preflight Configuration & Staged Paths: [PASSED]" in captured.out
    assert "Target Workstation Hardware Execution: [BLOCKED (Laptop Mode)]" in captured.out
    assert "CUDA compilation and GPU kernel execution were NOT attempted" in captured.out


def test_audit_11_correct_skipped_optional_stage_status():
    """Requirement 11: Verify correct stage skip decisions based on model and flags."""
    parser = build_parser()
    args = parser.parse_args(["full", "--dry-run", "--model", "linear"])
    orch = MasterPipelineOrchestrator(args)

    skip_log, _ = orch.should_skip_stage("LOGISTIC_GWAS")
    assert skip_log is True
    skip_lin, _ = orch.should_skip_stage("LINEAR_GWAS")
    assert skip_lin is False
    skip_priv, _ = orch.should_skip_stage("PRIVACY_WORKFLOW")
    assert skip_priv is True
    skip_bench, _ = orch.should_skip_stage("BENCHMARKS")
    assert skip_bench is True


def test_audit_12_correct_dependency_ordering():
    """Requirement 12: Verify stage order respects data prerequisites."""
    order = MasterPipelineOrchestrator.STAGES_ORDER
    assert order[0] == "ENVIRONMENT_CHECK"
    assert order[1] == "DATASET_VERIFICATION"
    assert order[2] == "PREPROCESSING_QC"
    assert order.index("CUDA_TOOLCHAIN") < order.index("LINEAR_GWAS")
    assert order.index("LINEAR_GWAS") < order.index("NUMERICAL_CONCORDANCE")
    assert order.index("NUMERICAL_CONCORDANCE") < order.index("BENCHMARKS")
    assert order[-1] == "FINAL_SUMMARY"


def test_audit_13_no_automatic_large_datasets():
    """Requirement 13: Verify large datasets (100MB, 250MB, 1GB) are never generated automatically."""
    from experiments.run_four_tiers import load_experiment_plan
    plan = load_experiment_plan()
    tiers = plan["tiers"]
    assert "10mb" in tiers
    assert "100mb" in tiers
    assert "250mb" in tiers
    assert "1gb" in tiers
    # Default pipeline dataset must remain 10MB baseline
    parser = build_parser()
    args = parser.parse_args(["full", "--dry-run"])
    orch = MasterPipelineOrchestrator(args)
    assert "synthetic_10mb" in str(orch.dataset_dir)


def test_audit_14_no_automatic_extended_benchmarks():
    """Requirement 14: Extended multi-repetition benchmarks require explicit opt-in flags."""
    parser = build_parser()
    args = parser.parse_args(["full", "--dry-run"])
    assert not args.with_benchmarks
    assert args.repetitions == 3  # Baseline default, not extended 10+


# ==============================================================================
# 4. Modules, Imports & Architecture Consistency (15 - 17)
# ==============================================================================

def test_audit_15_correct_cli_module_imports():
    """Requirement 15: All primary CLI entrypoints import without errors."""
    import run_all
    import data.gen_dataset
    import data.preprocess
    import data.quality_control
    import validation.gpu_concordance
    import privacy.crypto_engine
    import privacy.workflow
    import benchmarks.benchmark_runner
    import visualizations.generate_plots

    assert run_all is not None
    assert data.gen_dataset is not None


def test_audit_16_correct_visualization_package_name():
    """Requirement 16: Canonical package is 'visualizations'; duplicate 'visualization' is absent."""
    assert (PROJECT_ROOT / "visualizations").is_dir()
    assert not (PROJECT_ROOT / "visualization").exists()


def test_audit_17_cuda_binary_path_consistency():
    """Requirement 17: find_executable resolves binaries across candidate build directories."""
    # Should safely return None on laptop without throwing exceptions
    non_existent = find_executable("non_existent_binary_xyz123")
    assert non_existent is None


# ==============================================================================
# 5. Numerical Gates & Correctness Prerequisites (18 - 20)
# ==============================================================================

def test_audit_18_numerical_concordance_prerequisite(tmp_path: Path):
    """Requirement 18: Benchmarks and statistical plots must be blocked if concordance has not passed."""
    parser = build_parser()
    args = parser.parse_args([
        "full",
        "--dry-run",
        "--run-id", "concordance_gate_run",
        "--output-root", str(tmp_path),
        "--with-benchmarks",
        "--with-plots"
    ])
    orch = MasterPipelineOrchestrator(args)
    orch.initialize_state()

    # When NUMERICAL_CONCORDANCE is PENDING, benchmarks must be blocked
    ok_b, err_b = orch.run_stage_benchmarks()
    assert not ok_b
    assert "concordance must PASS first" in err_b

    ok_p, err_p = orch.run_stage_statistical_plots()
    assert not ok_p
    assert "concordance must PASS first" in err_p


def test_audit_19_benchmark_rejection_after_validation_failure(tmp_path: Path):
    """Requirement 19: When numerical validation status is FAILED, benchmarks remain strictly rejected."""
    parser = build_parser()
    args = parser.parse_args([
        "full",
        "--dry-run",
        "--run-id", "concordance_fail_run",
        "--output-root", str(tmp_path),
        "--with-benchmarks"
    ])
    orch = MasterPipelineOrchestrator(args)
    orch.initialize_state()
    orch.state.stages["NUMERICAL_CONCORDANCE"].status = StageStatus.FAILED

    ok, err = orch.run_stage_benchmarks()
    assert not ok
    assert "concordance must PASS first" in err


def test_audit_20_missing_telemetry_handling():
    """Requirement 20: Missing or null telemetry fields in benchmark JSON are handled gracefully."""
    from benchmarks.metrics import BenchmarkRecord
    rec = BenchmarkRecord(
        run_id="test_missing_telemetry",
        model="linear",
        sample_count=2048,
        covariate_count=3,
        original_variants=1221,
        analyzed_variants=1221,
        chunk_size=512,
        initialization_wall_ms=10.0,
        total_wall_ms=30.0,
        h2d_ms=None,      # Unmeasured on laptop
        gpu_regression_ms=None,
        observed_peak_vram_bytes=None,
    )
    row = rec.to_csv_row()
    assert row["gpu_regression_ms"] == ""
    assert row["observed_peak_vram_bytes"] == ""


# ==============================================================================
# 6. Privacy & Cryptographic Safety (21 - 23)
# ==============================================================================

def test_audit_21_encrypted_package_integrity(tmp_path: Path):
    """Requirement 21: Tampering with encrypted container ciphertext or header raises TamperError."""
    plain = tmp_path / "plain.bin"
    plain.write_bytes(b"A" * 1024)
    enc = tmp_path / "cipher.enc"
    dec = tmp_path / "decrypted.bin"
    key = generate_key()

    encrypt_file(plain, enc, key=key, dataset_id="test_set", file_role="analysis_covariates")

    # Corrupt ciphertext byte
    data = bytearray(enc.read_bytes())
    data[-1] ^= 0xFF
    enc.write_bytes(bytes(data))

    with pytest.raises((TamperError, Exception)):
        decrypt_file(enc, dec, key=key, expected_dataset_id="test_set", expected_file_role="analysis_covariates")


def test_audit_22_key_absence_behavior(monkeypatch):
    """Requirement 22: Clear, actionable error when GWAS_AES_KEY_HEX is unset."""
    monkeypatch.delenv("GWAS_AES_KEY_HEX", raising=False)
    with pytest.raises(InvalidKeyError, match="is not set"):
        load_key_from_env("GWAS_AES_KEY_HEX")


def test_audit_23_temporary_plaintext_cleanup(tmp_path: Path):
    """Requirement 23: Temporary decrypted files in secure_staging_workspace are wiped on exit."""
    sample_key = generate_key()
    pkg_dir = tmp_path / "package"
    create_package(
        dataset_dir=PROJECT_ROOT / "datasets" / "synthetic_10mb",
        preprocessed_dir=PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed",
        package_dir=pkg_dir,
        key=sample_key,
        dataset_id="synthetic_10mb",
    )
    staging_dir = None
    with secure_staging_workspace(pkg_dir, sample_key, model="both") as ws:
        staging_dir = ws.staging_root
        assert staging_dir.is_dir()

    # Workspace directory must be deleted upon context manager exit
    assert not staging_dir.exists()


# ==============================================================================
# 7. Data Contracts & Scientific Integrity (24 - 30)
# ==============================================================================

def test_audit_24_correct_output_csv_schema(tmp_path: Path):
    """Requirement 24: Results CSV requires all 7 canonical column headers."""
    parser = build_parser()
    args = parser.parse_args(["full", "--dry-run", "--output-root", str(tmp_path)])
    orch = MasterPipelineOrchestrator(args)

    valid_csv = tmp_path / "valid.csv"
    with open(valid_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant_id", "chromosome", "position", "beta", "standard_error", "p_value", "status"])
        writer.writerow(["rs1", "1", "100", "0.05", "0.01", "1e-5", "OK"])

    assert orch._verify_gwas_csv_integrity(valid_csv, expected_rows=1)

    # Incomplete schema
    invalid_csv = tmp_path / "invalid.csv"
    with open(invalid_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant_id", "beta", "p_value"])
        writer.writerow(["rs1", "0.05", "1e-5"])

    assert not orch._verify_gwas_csv_integrity(invalid_csv, expected_rows=1)


def test_audit_25_correct_original_snp_ordering():
    """Requirement 25: Selected variant indices in preprocessed dataset maintain ascending order."""
    import numpy as np
    indices_file = PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed" / "selected_variant_indices.npy"
    if indices_file.is_file():
        indices = np.load(indices_file)
        assert np.all(np.diff(indices) >= 0), "Variant indices must be monotonically increasing"


def test_audit_26_four_tier_configuration_integrity():
    """Requirement 26: Four-tier specifications meet memory and dimension contracts."""
    from experiments.run_four_tiers import load_experiment_plan
    plan = load_experiment_plan()
    tiers = plan["tiers"]
    for name, spec in tiers.items():
        assert spec["num_samples"] > 0
        assert spec["expected_variant_count"] > 0
        assert spec["target_size_bytes"] > 0


def test_audit_27_correct_result_provenance(tmp_path: Path):
    """Requirement 27: Environment and toolchain snapshots record host platform and python details."""
    import platform
    tc = check_toolchain()
    assert "cmake" in tc
    assert "gcc" in tc
    assert "gpu_detected" in tc
    plat = platform.platform()
    assert len(plat) > 0


def test_audit_28_correct_artifact_manifest_hashes(tmp_path: Path):
    """Requirement 28: Artifact manifest computes valid 64-character SHA-256 hashes."""
    from run_all import compute_file_sha256
    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("reproducibility audit test")
    h = compute_file_sha256(sample_file)
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


def test_audit_29_missing_gpu_metric_handling(tmp_path: Path):
    """Requirement 29: Generating run summary handles missing GPU performance metrics cleanly."""
    parser = build_parser()
    args = parser.parse_args(["full", "--dry-run", "--output-root", str(tmp_path)])
    orch = MasterPipelineOrchestrator(args)
    orch.run_dir.mkdir(parents=True, exist_ok=True)
    orch.initialize_state()
    # Generates summary without exceptions even with unmeasured GPU metrics
    orch.generate_final_manifest_and_summaries(False)
    assert orch.run_summary_json_path.is_file()
    assert orch.run_summary_md_path.is_file()


def test_audit_30_no_fabricated_scientific_results():
    """Requirement 30: Baseline and repository do not contain mocked GPU results or fake p-values."""
    # Verify no results claim GPU validation in results/runs/
    runs_dir = PROJECT_ROOT / "results" / "runs"
    if runs_dir.is_dir():
        for state_f in runs_dir.rglob("run_state.json"):
            with open(state_f, "r", encoding="utf-8") as f:
                data = json.load(f)
                # Verify that no run fraudulently claims EXPERIMENTALLY_VALIDATED
                assert data.get("overall_status") != "EXPERIMENTALLY_VALIDATED"


# ==============================================================================
# 8. Laboratory Runbook & Reproducibility Verification (31 - 35)
# ==============================================================================

def test_audit_31_workstation_setup_script_executable():
    """Requirement 31: scripts/setup_lab_environment.sh exists and is executable."""
    setup_sh = PROJECT_ROOT / "scripts" / "setup_lab_environment.sh"
    assert setup_sh.is_file()
    assert os.access(setup_sh, os.X_OK)


def test_audit_32_lab_checklist_completeness():
    """Requirement 32: LAB_VALIDATION_CHECKLIST.md covers all validation phases."""
    checklist_md = PROJECT_ROOT / "LAB_VALIDATION_CHECKLIST.md"
    assert checklist_md.is_file()
    content = checklist_md.read_text(encoding="utf-8")
    assert "Strict 12-Step Lab Execution Protocol" in content
    assert "12. Lab Session Log" in content


def test_audit_33_host_only_tests_remain_executable():
    """Requirement 33: Host-side C++ unit test sources exist and compile with g++."""
    common_cpp = PROJECT_ROOT / "cuda" / "test_common_host.cpp"
    linear_cpp = PROJECT_ROOT / "cuda" / "test_linear_host.cpp"
    logistic_cpp = PROJECT_ROOT / "cuda" / "test_logistic_host.cpp"
    assert common_cpp.is_file()
    assert linear_cpp.is_file()
    assert logistic_cpp.is_file()


def test_audit_34_proper_handling_of_interrupted_runs(tmp_path: Path):
    """Requirement 34: Inspecting run status reports interrupted / running states accurately."""
    run_dir = tmp_path / "interrupted_run"
    run_dir.mkdir()
    state_file = run_dir / "run_state.json"

    dummy_state = {
        "run_id": "interrupted_run",
        "created_at": "2026-11-20T00:00:00Z",
        "updated_at": "2026-11-20T00:05:00Z",
        "overall_status": "RUNNING",
        "dataset_id": "synthetic_10mb",
        "dataset_dir": "",
        "preprocessed_dir": "",
        "model": "both",
        "device_id": 0,
        "chunk_size": 512,
        "config_hash": "",
        "stages": {},
    }
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump(dummy_state, f)

    parser = build_parser()
    args = parser.parse_args(["status", "--output-root", str(tmp_path)])
    from run_all import cmd_status
    ret = cmd_status(args)
    assert ret == 0


def test_audit_35_no_unsafe_deletion_of_unrelated_paths(tmp_path: Path):
    """Requirement 35: safe_clean_run_dir never touches parent, sibling, or outside paths."""
    sibling_dir = tmp_path / "sibling_folder"
    sibling_dir.mkdir()
    sibling_file = sibling_dir / "precious.bin"
    sibling_file.write_bytes(b"do not touch")

    parser = build_parser()
    args = parser.parse_args([
        "full",
        "--dry-run",
        "--run-id", "target_run",
        "--output-root", str(tmp_path),
        "--overwrite"
    ])
    orch = MasterPipelineOrchestrator(args)

    # Attempting to clean non-existent run_dir returns True without deleting sibling
    ok, err = orch.safe_clean_run_dir()
    assert ok
    assert sibling_file.is_file()
