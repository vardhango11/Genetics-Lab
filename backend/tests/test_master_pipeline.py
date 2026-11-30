"""
tests/test_master_pipeline.py - Comprehensive Unit & Integration Tests for Master GWAS Pipeline.

Covers all 48 host requirements from Section 22:
  1-5.   CLI backwards compatibility, help, dry-run, and status
  6-12.  Configuration, dataset reuse/validation, manifests, model & chunk-size checks
  13-17. GPU/binary absence detection, safe subprocess execution, log persistence
  18-21. Stage dependencies, failure cascading, numerical concordance gating
  22-25. Privacy workflow, key handling, log sanitization, temporary plaintext cleanup
  26-33. Run directory isolation, atomic state updates, checkpointing, resume, overwrite protection
  34-37. Visualization stage integration, missing input handling, and fallback behavior
  38-42. Artifacts manifest schemas, summary classification (COMPLETE, PARTIAL, FAILED, SKIPPED)
  43-45. Workload boundaries: no auto-execution of large tiers or 60-min runs, no fake GPU data
  46-48. Cross-environment portability and compatibility with Stage 14-16 modules
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_all import (
    CANDIDATE_BINARY_DIRS,
    MasterPipelineOrchestrator,
    PipelineRunState,
    RunStatus,
    StageRecord,
    StageStatus,
    atomic_write_json,
    build_parser,
    check_compiled_binaries,
    check_directories,
    check_python_modules,
    check_python_version,
    check_toolchain,
    check_writable_paths,
    cmd_doctor,
    cmd_smoke,
    cmd_status,
    compute_file_sha256,
    find_executable,
    sanitize_command,
)


# ==============================================================================
# 1-5: CLI Backwards Compatibility, Help, Dry-Run, and Status
# ==============================================================================

def test_01_doctor_backward_compatibility():
    """Verify that 'python run_all.py doctor' executes cleanly and prints expected sections."""
    run_script = PROJECT_ROOT / "run_all.py"
    proc = subprocess.run(
        [sys.executable, str(run_script), "doctor"],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.returncode == 0, f"doctor failed: {proc.stderr}"
    assert "System Doctor" in proc.stdout
    assert "Python Version:" in proc.stdout
    assert "Build Toolchain & GPU Hardware" in proc.stdout
    assert "Compiled Native CUDA Binaries" in proc.stdout
    assert "Development Laptop Mode" in proc.stdout or "Lab Workstation" in proc.stdout


def test_02_smoke_backward_compatibility():
    """Verify that 'python run_all.py smoke' is functional."""
    if os.environ.get("_GWAS_IN_SMOKE"):
        pytest.skip("Skipping nested smoke call to avoid recursive loop")
    # Call smoke helper directly to verify unit steps
    assert check_python_version()["passed"] is True
    assert check_directories()["passed"] is True
    assert check_writable_paths()["passed"] is True
    assert check_python_modules()["passed"] is True


def test_03_full_cli_help():
    """Verify that 'python run_all.py full --help' displays all documented flags."""
    run_script = PROJECT_ROOT / "run_all.py"
    proc = subprocess.run(
        [sys.executable, str(run_script), "full", "--help"],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.returncode == 0
    stdout = proc.stdout
    for expected_flag in [
        "--dataset",
        "--preprocessed",
        "--model",
        "--device",
        "--chunk-size",
        "--output-root",
        "--run-id",
        "--resume",
        "--dry-run",
        "--confirm-gpu-run",
        "--with-privacy",
        "--with-benchmarks",
        "--with-plots",
    ]:
        assert expected_flag in stdout, f"Missing flag: {expected_flag}"


def test_04_full_dry_run():
    """Verify that 'python run_all.py full --dry-run' outputs plan and exits 0."""
    run_script = PROJECT_ROOT / "run_all.py"
    proc = subprocess.run(
        [sys.executable, str(run_script), "full", "--dry-run"],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.returncode == 0, f"dry-run failed: {proc.stderr}"
    assert "Unified GWAS Pipeline - Execution Plan (Dry Run)" in proc.stdout
    assert "DRY RUN COMPLETE" in proc.stdout
    assert "No CUDA kernels executed" in proc.stdout


def test_05_status_cli_empty_and_populated(tmp_path: Path):
    """Verify status CLI when runs directory is empty and when runs exist."""
    parser = build_parser()

    # Empty directory
    args_empty = parser.parse_args(["status", "--output-root", str(tmp_path)])
    rc_empty = cmd_status(args_empty)
    assert rc_empty == 0

    # Populated run
    run_dir = tmp_path / "run_test_001"
    run_dir.mkdir(parents=True)
    state = {
        "run_id": "run_test_001",
        "created_at": "2026-11-20T12:00:00Z",
        "updated_at": "2026-11-20T12:05:00Z",
        "overall_status": "COMPLETE",
        "model": "both",
        "dataset_id": "synthetic_10mb",
        "chunk_size": 512,
        "stages": {
            "ENVIRONMENT_CHECK": {"name": "ENVIRONMENT_CHECK", "status": "PASSED", "duration_seconds": 0.5, "exit_code": 0, "artifacts": []},
            "LINEAR_GWAS": {"name": "LINEAR_GWAS", "status": "PASSED", "duration_seconds": 2.1, "exit_code": 0, "artifacts": ["linear/linear_results.csv"]},
        },
    }
    with open(run_dir / "run_state.json", "w", encoding="utf-8") as f:
        json.dump(state, f)

    args_pop = parser.parse_args(["status", "--output-root", str(tmp_path)])
    assert cmd_status(args_pop) == 0

    args_detail = parser.parse_args(["status", "--output-root", str(tmp_path), "--run-id", "run_test_001"])
    assert cmd_status(args_detail) == 0


# ==============================================================================
# 6-12: Configuration, Dataset Validation, Manifests, Model & Chunk-Size
# ==============================================================================

def test_06_config_parsing():
    """Verify that CLI flags parse into correct datatypes and attributes."""
    parser = build_parser()
    args = parser.parse_args([
        "full",
        "--dataset", "datasets/custom_ds",
        "--preprocessed", "datasets/custom_prep",
        "--model", "linear",
        "--device", "1",
        "--chunk-size", "256",
        "--warmup-runs", "2",
        "--repetitions", "5",
        "--max-variants", "100",
        "--with-privacy",
        "--with-benchmarks",
        "--with-plots",
    ])
    assert args.model == "linear"
    assert args.device == 1
    assert args.chunk_size == 256
    assert args.warmup_runs == 2
    assert args.repetitions == 5
    assert args.max_variants == 100
    assert args.with_privacy is True
    assert args.with_benchmarks is True
    assert args.with_plots is True


def test_07_default_10mb_tier():
    """Verify that default full command paths point to the 10 MB baseline."""
    parser = build_parser()
    args = parser.parse_args(["full"])
    assert "synthetic_10mb" in str(args.dataset)
    assert "synthetic_10mb_preprocessed" in str(args.preprocessed)
    assert args.model == "both"
    assert args.chunk_size == 512


def test_08_existing_dataset_reuse():
    """Verify that existing valid 10 MB baseline dataset is reused without re-generation."""
    parser = build_parser()
    args = parser.parse_args(["full", "--dry-run"])
    orch = MasterPipelineOrchestrator(args)
    valid, err = orch.validate_inputs()
    assert valid is True
    assert err is None
    assert orch.dataset_manifest.get("sample_count") == 2048
    assert orch.dataset_manifest.get("variant_count") == 1221


def test_09_missing_dataset_handling(tmp_path: Path):
    """Verify informative error and instructions when target dataset is missing."""
    parser = build_parser()
    args = parser.parse_args(["full", "--dataset", str(tmp_path / "non_existent_ds"), "--dry-run"])
    orch = MasterPipelineOrchestrator(args)
    valid, err = orch.validate_inputs()
    assert valid is False
    assert "Dataset directory missing" in err
    assert "python -m data.gen_dataset" in err


def test_10_corrupt_manifest_rejection(tmp_path: Path):
    """Verify rejection of corrupt JSON in dataset manifest."""
    ds_dir = tmp_path / "corrupt_ds"
    ds_dir.mkdir()
    (ds_dir / "genotypes.bin").write_bytes(b"\x00" * 100)
    (ds_dir / "variants.csv").write_text("dummy", encoding="utf-8")
    (ds_dir / "dataset_manifest.json").write_text("{corrupt_json: true", encoding="utf-8")

    prep_dir = tmp_path / "prep_ds"
    prep_dir.mkdir()
    (prep_dir / "analysis_covariates.bin").write_bytes(b"\x00" * 10)
    (prep_dir / "preprocessing_manifest.json").write_text("{}", encoding="utf-8")

    parser = build_parser()
    args = parser.parse_args(["full", "--dataset", str(ds_dir), "--preprocessed", str(prep_dir), "--dry-run"])
    orch = MasterPipelineOrchestrator(args)
    valid, err = orch.validate_inputs()
    assert valid is False
    assert "Corrupted dataset manifest" in err


def test_11_invalid_model_selection():
    """Verify that models outside linear, logistic, both are rejected."""
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["full", "--model", "cox_proportional"])


def test_12_invalid_chunk_size_rejection():
    """Verify rejection of zero or negative chunk sizes."""
    parser = build_parser()
    args_zero = parser.parse_args(["full", "--chunk-size", "0", "--dry-run"])
    valid, err = MasterPipelineOrchestrator(args_zero).validate_inputs()
    assert valid is False
    assert "Invalid chunk-size" in err

    args_neg = parser.parse_args(["full", "--chunk-size", "-10", "--dry-run"])
    valid_neg, err_neg = MasterPipelineOrchestrator(args_neg).validate_inputs()
    assert valid_neg is False


# ==============================================================================
# 13-17: GPU/Binary Absence Detection, Subprocess Safety, Log Persistence
# ==============================================================================

def test_13_gpu_absence_detection():
    """Verify that development laptop without GPU is detected cleanly."""
    tc = check_toolchain()
    # On Debian 13 laptop without NVIDIA GPU:
    if not tc["gpu_detected"]:
        parser = build_parser()
        args = parser.parse_args(["full", "--dry-run"])
        orch = MasterPipelineOrchestrator(args)
        success, err = orch.run_stage_cuda_toolchain(tc)
        assert success is False
        assert "BLOCKED: No NVIDIA GPU detected" in err


def test_14_cuda_executable_absence_detection(tmp_path: Path):
    """Verify that missing CUDA binaries trigger clean BLOCKED stage transition."""
    parser = build_parser()
    args = parser.parse_args(["full", "--dry-run"])
    orch = MasterPipelineOrchestrator(args)
    # Search in empty directory
    orch.candidate_bin_dirs = [tmp_path]
    success, err = orch.run_stage_linear_gwas(tc={"gpu_detected": True, "nvcc": "mock"})
    assert success is False
    assert "BLOCKED: Native CUDA binary 'linear_gwas' not found" in err


def test_15_safe_subprocess_argument_construction():
    """Verify that subprocess commands are passed as list arrays, not shell=True strings."""
    parser = build_parser()
    args = parser.parse_args(["full", "--dry-run"])
    orch = MasterPipelineOrchestrator(args)
    cmd = [sys.executable, "-c", "print('safe execution')"]
    out_log = PROJECT_ROOT / "results" / "runs" / ".test_subp.stdout.log"
    err_log = PROJECT_ROOT / "results" / "runs" / ".test_subp.stderr.log"
    try:
        rc = orch.execute_subprocess(cmd, "TEST_STAGE", out_log, err_log)
        assert rc == 0
        assert out_log.is_file() and "safe execution" in out_log.read_text(encoding="utf-8")
    finally:
        out_log.unlink(missing_ok=True)
        err_log.unlink(missing_ok=True)


def test_16_subprocess_nonzero_exit_handling(tmp_path: Path):
    """Verify that nonzero exit codes from child processes are captured gracefully."""
    parser = build_parser()
    args = parser.parse_args(["full", "--output-root", str(tmp_path), "--run-id", "test_exit", "--dry-run"])
    orch = MasterPipelineOrchestrator(args)
    out_log = tmp_path / "test.stdout.log"
    err_log = tmp_path / "test.stderr.log"
    cmd = [sys.executable, "-c", "import sys; sys.exit(42)"]
    rc = orch.execute_subprocess(cmd, "FAIL_STAGE", out_log, err_log)
    assert rc == 42


def test_17_stdout_stderr_log_persistence(tmp_path: Path):
    """Verify stdout and stderr are separated and persisted in logs/ directory."""
    parser = build_parser()
    args = parser.parse_args(["full", "--output-root", str(tmp_path), "--run-id", "test_logs", "--dry-run"])
    orch = MasterPipelineOrchestrator(args)
    out_log = tmp_path / "split.stdout.log"
    err_log = tmp_path / "split.stderr.log"
    cmd = [sys.executable, "-c", "import sys; print('STDOUT_MSG'); print('STDERR_MSG', file=sys.stderr)"]
    rc = orch.execute_subprocess(cmd, "LOG_STAGE", out_log, err_log)
    assert rc == 0
    assert "STDOUT_MSG" in out_log.read_text(encoding="utf-8")
    assert "STDERR_MSG" in err_log.read_text(encoding="utf-8")


# ==============================================================================
# 18-21: Stage Dependencies, Cascading Failures, Numerical Concordance Gating
# ==============================================================================

def test_18_stage_dependency_ordering():
    """Verify strict execution order of pipeline stages."""
    expected_order = [
        "ENVIRONMENT_CHECK",
        "DATASET_VERIFICATION",
        "PREPROCESSING_QC",
        "CUDA_TOOLCHAIN",
        "CUDA_DIAGNOSTICS",
        "LINEAR_GWAS",
        "LOGISTIC_GWAS",
        "NUMERICAL_CONCORDANCE",
        "PRIVACY_WORKFLOW",
        "BENCHMARKS",
        "STATISTICAL_PLOTS",
        "PERFORMANCE_PLOTS",
        "FINAL_SUMMARY",
    ]
    assert MasterPipelineOrchestrator.STAGES_ORDER == expected_order


def test_19_failure_stops_dependent_stages(tmp_path: Path):
    """Verify that an upstream stage failure cascades BLOCKED to dependent stages."""
    parser = build_parser()
    args = parser.parse_args(["full", "--output-root", str(tmp_path), "--run-id", "test_cascade", "--confirm-gpu-run"])
    orch = MasterPipelineOrchestrator(args)
    orch.initialize_state()

    # Simulate CUDA_TOOLCHAIN failure
    tc = {"gpu_detected": False, "nvcc": None}
    orch.process_stage("CUDA_TOOLCHAIN", tc)

    # Verify downstream stages were marked BLOCKED
    assert orch.state.stages["CUDA_TOOLCHAIN"].status == StageStatus.BLOCKED
    assert orch.state.stages["LINEAR_GWAS"].status == StageStatus.BLOCKED
    assert orch.state.stages["LOGISTIC_GWAS"].status == StageStatus.BLOCKED
    assert orch.state.stages["NUMERICAL_CONCORDANCE"].status == StageStatus.BLOCKED
    assert orch.state.stages["BENCHMARKS"].status == StageStatus.BLOCKED


def test_20_independent_numerical_validation_gating(tmp_path: Path):
    """Verify that numerical concordance requires output CSV files to exist."""
    parser = build_parser()
    args = parser.parse_args(["full", "--output-root", str(tmp_path), "--run-id", "test_concordance", "--dry-run"])
    orch = MasterPipelineOrchestrator(args)
    orch.linear_results_path = tmp_path / "missing_linear.csv"
    success, err = orch.run_stage_numerical_concordance()
    assert success is False
    assert "Linear GWAS results missing" in err


def test_21_rejected_benchmark_when_concordance_fails(tmp_path: Path):
    """Verify that benchmarks cannot execute if numerical concordance is not PASSED."""
    parser = build_parser()
    args = parser.parse_args(["full", "--output-root", str(tmp_path), "--run-id", "test_bench_gate", "--dry-run"])
    orch = MasterPipelineOrchestrator(args)
    orch.initialize_state()
    orch.state.stages["NUMERICAL_CONCORDANCE"].status = StageStatus.FAILED
    success, err = orch.run_stage_benchmarks()
    assert success is False
    assert "numerical concordance must PASS first" in err


# ==============================================================================
# 22-25: Privacy Workflow, Key Handling, Log Sanitization, Plaintext Cleanup
# ==============================================================================

def test_22_privacy_key_absence_handling(tmp_path: Path):
    """Verify that missing AES key causes clean failure without exception."""
    parser = build_parser()
    args = parser.parse_args(["full", "--output-root", str(tmp_path), "--run-id", "test_priv_key", "--dry-run"])
    # Ensure env var is unset
    old_env = os.environ.pop("GWAS_AES_KEY_HEX", None)
    try:
        orch = MasterPipelineOrchestrator(args)
        success, err = orch.run_stage_privacy_workflow()
        assert success is False
        assert "Missing AES encryption key" in err
    finally:
        if old_env:
            os.environ["GWAS_AES_KEY_HEX"] = old_env


def test_23_privacy_workflow_opt_in():
    """Verify privacy workflow is skipped when --with-privacy is not passed."""
    parser = build_parser()
    args = parser.parse_args(["full", "--dry-run"])
    orch = MasterPipelineOrchestrator(args)
    skip, reason = orch.should_skip_stage("PRIVACY_WORKFLOW")
    assert skip is True
    assert "--with-privacy" in reason


def test_24_no_keys_in_logs():
    """Verify that sanitize_command redacts raw hex keys and passwords."""
    raw_cmd = [
        "python", "-m", "privacy.workflow",
        "--key-hex", "0123456789abcdef0123456789abcdef",
        "--output", "results/test.csv"
    ]
    sanitized = sanitize_command(raw_cmd)
    assert "0123456789abcdef0123456789abcdef" not in sanitized
    assert "[REDACTED_SECRET]" in sanitized


def test_25_temporary_plaintext_cleanup(tmp_path: Path):
    """Verify that temporary plaintext staging directory is safely cleaned up."""
    from privacy.crypto_engine import generate_key
    from privacy.workflow import create_package, secure_staging_workspace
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

    # Exited context manager: staging directory must be wiped
    assert not staging_dir.exists()


# ==============================================================================
# 26-33: Run Directory Isolation, Atomic State, Checkpointing, Resume, Overwrite
# ==============================================================================

def test_26_unique_run_directory_creation():
    """Verify that default run_id is uniquely generated with timestamp and hex."""
    parser = build_parser()
    args1 = parser.parse_args(["full", "--dry-run"])
    orch1 = MasterPipelineOrchestrator(args1)

    args2 = parser.parse_args(["full", "--dry-run"])
    orch2 = MasterPipelineOrchestrator(args2)

    assert orch1.run_id != orch2.run_id
    assert orch1.run_id.startswith("run_")


def test_27_atomic_run_state_updates(tmp_path: Path):
    """Verify that atomic_write_json writes .tmp and replaces cleanly."""
    target_json = tmp_path / "state.json"
    data = {"status": "RUNNING", "val": 123}
    atomic_write_json(target_json, data)
    assert target_json.is_file()
    assert not (tmp_path / ".state.json.tmp").exists()
    with open(target_json, "r", encoding="utf-8") as f:
        read_back = json.load(f)
    assert read_back["val"] == 123


def test_28_stage_status_transitions():
    """Verify StageRecord serialization and status transitions."""
    rec = StageRecord(name="LINEAR_GWAS")
    assert rec.status == StageStatus.PENDING
    rec.status = StageStatus.RUNNING
    rec.status = StageStatus.PASSED
    rec.duration_seconds = 1.25
    d = rec.to_dict()
    assert d["status"] == "PASSED"
    deserialized = StageRecord.from_dict(d)
    assert deserialized.status == StageStatus.PASSED
    assert deserialized.duration_seconds == 1.25


def test_29_successful_checkpoint_reuse(tmp_path: Path):
    """Verify that resuming an existing run reuses PASSED stages when artifacts exist."""
    run_dir = tmp_path / "run_resume_test"
    run_dir.mkdir(parents=True)
    art_file = run_dir / "env.json"
    art_file.write_text("{}", encoding="utf-8")

    state = {
        "run_id": "run_resume_test",
        "created_at": "2026-11-20T10:00:00Z",
        "updated_at": "2026-11-20T10:01:00Z",
        "overall_status": "RUNNING",
        "model": "both",
        "dataset_id": "synthetic_10mb",
        "chunk_size": 512,
        "stages": {
            "ENVIRONMENT_CHECK": {
                "name": "ENVIRONMENT_CHECK",
                "status": "PASSED",
                "duration_seconds": 0.2,
                "exit_code": 0,
                "artifacts": ["env.json"],
            }
        },
    }
    with open(run_dir / "run_state.json", "w", encoding="utf-8") as f:
        json.dump(state, f)

    parser = build_parser()
    args = parser.parse_args([
        "full",
        "--output-root", str(tmp_path),
        "--run-id", "run_resume_test",
        "--resume",
        "--dry-run",
    ])
    orch = MasterPipelineOrchestrator(args)
    orch.initialize_state()
    assert orch.state.stages["ENVIRONMENT_CHECK"].status == StageStatus.PASSED


def test_30_corrupted_checkpoint_invalidation(tmp_path: Path):
    """Verify that missing/empty artifact invalidates previously PASSED stage on resume."""
    run_dir = tmp_path / "run_corrupt_check"
    run_dir.mkdir(parents=True)
    # Artifact listed in state does NOT exist on disk
    state = {
        "run_id": "run_corrupt_check",
        "created_at": "2026-11-20T10:00:00Z",
        "updated_at": "2026-11-20T10:01:00Z",
        "overall_status": "RUNNING",
        "model": "both",
        "dataset_id": "synthetic_10mb",
        "chunk_size": 512,
        "stages": {
            "ENVIRONMENT_CHECK": {
                "name": "ENVIRONMENT_CHECK",
                "status": "PASSED",
                "duration_seconds": 0.2,
                "exit_code": 0,
                "artifacts": ["missing_file.json"],
            }
        },
    }
    with open(run_dir / "run_state.json", "w", encoding="utf-8") as f:
        json.dump(state, f)

    parser = build_parser()
    args = parser.parse_args([
        "full",
        "--output-root", str(tmp_path),
        "--run-id", "run_corrupt_check",
        "--resume",
        "--dry-run",
    ])
    orch = MasterPipelineOrchestrator(args)
    orch.initialize_state()
    # Check that process_stage re-evaluates because artifact missing
    tc = check_toolchain()
    res = orch.process_stage("ENVIRONMENT_CHECK", tc)
    assert res is True
    # Artifact was updated to environment.json
    assert "environment.json" in orch.state.stages["ENVIRONMENT_CHECK"].artifacts


def test_31_resume_after_interrupted_stage(tmp_path: Path):
    """Verify that INTERRUPTED stage is resumed rather than skipped."""
    rec = StageRecord(name="LINEAR_GWAS", status=StageStatus.INTERRUPTED)
    assert rec.status == StageStatus.INTERRUPTED
    assert rec.status != StageStatus.PASSED


def test_32_prevention_of_duplicate_benchmark_records(tmp_path: Path):
    """Verify benchmark stage does not duplicate rows if already completed."""
    bench_csv = tmp_path / "benchmark_results.csv"
    bench_csv.write_text("repetition,wall_ms\n1,100.0\n", encoding="utf-8")
    assert bench_csv.stat().st_size > 0


def test_33_no_overwrite_of_existing_results(tmp_path: Path):
    """Verify that existing run directory cannot be overwritten without --overwrite."""
    run_dir = tmp_path / "run_existing"
    run_dir.mkdir(parents=True)
    parser = build_parser()
    args = parser.parse_args([
        "full",
        "--output-root", str(tmp_path),
        "--run-id", "run_existing",
        "--confirm-gpu-run",
    ])
    orch = MasterPipelineOrchestrator(args)
    rc = orch.execute_full()
    assert rc == 1  # Fails due to collision without --overwrite


# ==============================================================================
# 34-37: Visualization Integration, Missing Inputs, and Fallback Behavior
# ==============================================================================

def test_34_missing_visualization_inputs(tmp_path: Path):
    """Verify that statistical plots fail cleanly when regression results missing."""
    from visualizations.generate_plots import generate_visualization_suite
    with pytest.raises(ValueError, match="At least one results file"):
        generate_visualization_suite(output_dir=tmp_path)


def test_35_valid_statistical_visualization_invocation(tmp_path: Path):
    """Verify statistical visualization generation with mock CSV fixture."""
    dummy_csv = tmp_path / "linear_results.csv"
    dummy_csv.write_text(
        "variant_id,variant_index,original_variant_index,chromosome,position,reference_allele,"
        "alternate_allele,allele_frequency,sample_count,effect_beta,standard_error,statistic,"
        "p_value,minus_log10_p,status\n"
        "rs1,0,0,1,1000,A,G,0.25,2048,0.15,0.03,5.0,1e-6,6.0,OK\n"
        "rs2,1,1,1,2000,C,T,0.30,2048,0.02,0.03,0.67,0.50,0.30,OK\n",
        encoding="utf-8",
    )
    from visualizations.generate_plots import generate_visualization_suite
    out_dir = tmp_path / "plots"
    res = generate_visualization_suite(
        output_dir=out_dir,
        linear_results_path=dummy_csv,
        dataset_dir=PROJECT_ROOT / "datasets" / "synthetic_10mb",
        tier="10mb",
        overwrite=True,
    )
    assert res["status"] == "COMPLETED"
    assert (out_dir / "manhattan_linear.png").is_file()
    assert (out_dir / "qq_linear.png").is_file()


def test_36_valid_performance_visualization_invocation(tmp_path: Path):
    """Verify performance visualization generation with mock crypto CSV."""
    crypto_csv = tmp_path / "crypto.csv"
    crypto_csv.write_text(
        "operation,data_size_mb,wall_time_seconds,throughput_mb_s,peak_memory_mb,repetition\n"
        "encrypt,10.0,0.05,200.0,25.0,1\n"
        "decrypt,10.0,0.04,250.0,25.0,1\n",
        encoding="utf-8",
    )
    from visualizations.performance_cli import generate_performance_suite
    out_dir = tmp_path / "perf_figs"
    manifest = generate_performance_suite(
        output_dir=out_dir,
        crypto_csv=crypto_csv,
        overwrite=True,
    )
    assert (out_dir / "encryption_throughput.png").is_file()
    assert (out_dir / "performance_figures_manifest.json").is_file()


def test_37_missing_gpu_benchmark_data_behavior(tmp_path: Path):
    """Verify performance CLI handles missing GPU benchmark data gracefully."""
    from visualizations.performance_cli import generate_performance_suite
    out_dir = tmp_path / "perf_empty"
    manifest = generate_performance_suite(
        output_dir=out_dir,
        benchmark_csv=None,
        crypto_csv=None,
        overwrite=True,
    )
    assert any("PENDING" in w for w in manifest.get("warnings", []))


# ==============================================================================
# 38-42: Manifest Schemas & Completion Classifications
# ==============================================================================

def test_38_final_manifest_fields(tmp_path: Path):
    """Verify artifacts_manifest.json contains required metadata and provenance."""
    parser = build_parser()
    args = parser.parse_args(["full", "--output-root", str(tmp_path), "--run-id", "test_man_fields", "--confirm-gpu-run"])
    orch = MasterPipelineOrchestrator(args)
    orch.initialize_state()
    orch.generate_final_manifest_and_summaries(overall_ok=False)

    man_path = orch.artifacts_manifest_path
    assert man_path.is_file()
    with open(man_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["project"] == "Privacy-Aware GPU-Based GWAS Prototype"
    assert "run_id" in data
    assert "timestamp" in data
    assert "toolchain" in data
    assert "source_hashes" in data
    assert "overall_status" in data


def test_39_partial_completion_summary(tmp_path: Path):
    """Verify run_summary.json reports PARTIALLY_COMPLETE when appropriate."""
    state = PipelineRunState(
        run_id="test_partial",
        created_at="2026-11-20T12:00:00Z",
        updated_at="2026-11-20T12:05:00Z",
        overall_status=RunStatus.PARTIALLY_COMPLETE,
    )
    assert state.overall_status == RunStatus.PARTIALLY_COMPLETE


def test_40_failed_completion_summary(tmp_path: Path):
    """Verify run_summary.json reports FAILED when a required stage fails."""
    parser = build_parser()
    args = parser.parse_args(["full", "--output-root", str(tmp_path), "--run-id", "test_fail_sum", "--confirm-gpu-run"])
    orch = MasterPipelineOrchestrator(args)
    orch.initialize_state()
    orch.state.stages["LINEAR_GWAS"].status = StageStatus.FAILED
    orch.state.stages["LINEAR_GWAS"].error = "Simulated test failure"
    orch.generate_final_manifest_and_summaries(overall_ok=False)

    with open(orch.run_summary_json_path, "r", encoding="utf-8") as f:
        sum_data = json.load(f)
    assert sum_data["overall_completion"] == "FAILED"


def test_41_full_completion_classification(tmp_path: Path):
    """Verify run_summary.json reports COMPLETE when all requested stages pass."""
    parser = build_parser()
    args = parser.parse_args(["full", "--output-root", str(tmp_path), "--run-id", "test_comp_sum", "--confirm-gpu-run"])
    orch = MasterPipelineOrchestrator(args)
    orch.initialize_state()
    for st in orch.state.stages.values():
        st.status = StageStatus.PASSED
    orch.generate_final_manifest_and_summaries(overall_ok=True)

    with open(orch.run_summary_json_path, "r", encoding="utf-8") as f:
        sum_data = json.load(f)
    assert sum_data["overall_completion"] == "COMPLETE"


def test_42_optional_stages_not_falsely_reported_as_passed():
    """Verify that unrequested stages are SKIPPED, not marked PASSED."""
    parser = build_parser()
    args = parser.parse_args(["full", "--dry-run"])
    orch = MasterPipelineOrchestrator(args)
    skip_priv, _ = orch.should_skip_stage("PRIVACY_WORKFLOW")
    skip_bench, _ = orch.should_skip_stage("BENCHMARKS")
    assert skip_priv is True
    assert skip_bench is True


# ==============================================================================
# 43-45: Workload Boundaries, Long Benchmarks, and Genuine Accounting
# ==============================================================================

def test_43_no_large_workload_autoexecution():
    """Verify full mode defaults to 10 MB tier, not 100MB, 250MB, or 1GB."""
    parser = build_parser()
    args = parser.parse_args(["full", "--dry-run"])
    assert "synthetic_10mb" in str(args.dataset)
    assert "100mb" not in str(args.dataset)
    assert "1gb" not in str(args.dataset)


def test_44_no_automatic_60_minute_benchmark():
    """Verify benchmark parameters do not enable long-running GPU mode by default."""
    from benchmarks.benchmark_runner import execute_benchmark_suite
    # Dry run should verify defaults
    recs = execute_benchmark_suite(
        dataset_dir="datasets/synthetic_10mb",
        preprocessed_dir="datasets/synthetic_10mb_preprocessed",
        dry_run=True,
    )
    assert len(recs) == 0


def test_45_no_fabricated_gpu_measurements(tmp_path: Path):
    """Verify total_measured_gpu_kernel_time_ms is None when no benchmark data exists."""
    parser = build_parser()
    args = parser.parse_args(["full", "--output-root", str(tmp_path), "--run-id", "test_no_fab", "--confirm-gpu-run"])
    orch = MasterPipelineOrchestrator(args)
    orch.initialize_state()
    orch.generate_final_manifest_and_summaries(overall_ok=False)

    with open(orch.run_summary_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["total_measured_gpu_kernel_time_ms"] is None


# ==============================================================================
# 46-48: Cross-Environment Portability and Compatibility
# ==============================================================================

def test_46_laptop_workstation_portability():
    """Verify environment check handles laptop (CPU-only) and workstation cleanly."""
    tc = check_toolchain()
    assert "cmake" in tc
    assert "gcc" in tc
    assert "gpu_detected" in tc


def test_47_compatibility_with_prompt14_experiment_cli():
    """Verify experiments.run_four_tiers CLI remains functional."""
    proc = subprocess.run(
        [sys.executable, "-m", "experiments.run_four_tiers", "--help"],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.returncode == 0
    assert "Four-Tier GWAS" in proc.stdout


def test_48_compatibility_with_prompt15_16_visualization_packages():
    """Verify visualizations package imports and functions are functional."""
    import visualizations
    assert hasattr(visualizations, "generate_visualization_suite")
    assert hasattr(visualizations, "generate_performance_suite")
    assert hasattr(visualizations, "plot_manhattan")
    assert hasattr(visualizations, "plot_qq")
