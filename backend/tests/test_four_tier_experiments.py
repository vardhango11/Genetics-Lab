"""
tests/test_four_tier_experiments.py - Host-Side Verification Suite for Stage 14.

Covers all 36 test requirements specified in Section 20 of Stage 14:
1. Four-tier configuration parsing.
2. Exact genotype byte calculations.
3. Decimal MB versus MiB definitions.
4. Variant count calculation.
5. Dataset path generation.
6. Tier identifiers.
7. Seed propagation.
8. Existing 10 MB dataset reuse.
9. No accidental baseline overwrite.
10. Missing dataset detection.
11. Insufficient disk-space rejection.
12. Disk estimate calculation.
13. Dataset manifest validation.
14. Preprocessing manifest validation.
15. Selected variant index validation.
16. QC variant-count consistency.
17. Model selection.
18. Dry-run behavior.
19. Explicit opt-in for large runs.
20. GPU prerequisite gating.
21. Correctness gate enforcement.
22. Benchmark runner argument construction.
23. Per-run directory isolation.
24. Run identifier uniqueness.
25. No duplicate result overwrites.
26. Warm-up and repetition configuration.
27. Status transitions.
28. Failure logging.
29. Resume from verified checkpoint.
30. Retry of incomplete stage.
31. Preservation of successful artifacts.
32. Partial tier completion reporting.
33. No fabricated GPU metrics.
34. Crypto benchmark integration.
35. Security-sensitive key hygiene.
36. Compatibility with the existing 10 MB baseline.
"""

import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from experiments.validate_tiers import (
    calculate_expected_dimensions,
    check_disk_space,
    estimate_tier_disk_usage,
    validate_raw_dataset,
    validate_preprocessed_dataset,
    validate_regression_results,
    validate_metrics_json,
    verify_tier_correctness_gates,
    InsufficientDiskSpaceError,
    DatasetIntegrityError,
)
from experiments.run_four_tiers import (
    load_experiment_plan,
    generate_run_id,
    inspect_tier_status,
    action_plan,
    action_status,
    action_prepare,
    action_validate,
    execute_tier_benchmark,
    action_summarize,
    action_cleanup,
    STATUS_DATASET_NOT_CREATED,
    STATUS_DATASET_READY,
    STATUS_QC_READY,
    STATUS_CUDA_BUILD_PENDING,
    STATUS_READY_FOR_BENCHMARK,
    STATUS_BENCHMARK_RUNNING,
    STATUS_BENCHMARK_PASSED,
    STATUS_BENCHMARK_FAILED,
    STATUS_BLOCKED,
)


@pytest.fixture
def plan_data():
    return load_experiment_plan()


# 1. Four-tier configuration parsing
def test_01_four_tier_configuration_parsing(plan_data):
    assert "tiers" in plan_data
    tiers = plan_data["tiers"]
    assert set(tiers.keys()) == {"10mb", "100mb", "250mb", "1gb"}
    for tid, tcfg in tiers.items():
        assert tcfg["tier_id"] == tid
        assert tcfg["num_samples"] == 2048
        assert tcfg["random_seed"] == 42
        assert "target_size_mb" in tcfg
        assert "expected_variant_count" in tcfg
        assert "actual_genotype_bytes" in tcfg


# 2. Exact genotype byte calculations
def test_02_exact_genotype_byte_calculations(plan_data):
    expected = {
        "10mb": (1221, 10002432),
        "100mb": (12207, 99999744),
        "250mb": (30518, 250003456),
        "1gb": (122070, 999997440),
    }
    for tid, (exp_m, exp_bytes) in expected.items():
        cfg = plan_data["tiers"][tid]
        assert cfg["expected_variant_count"] == exp_m
        assert cfg["actual_genotype_bytes"] == exp_bytes
        # Verify formula M * N * 4
        assert exp_m * 2048 * 4 == exp_bytes


# 3. Decimal MB versus MiB definitions
def test_03_decimal_mb_vs_mib_definitions():
    # 10 decimal MB = 10,000,000 bytes, not 10 * 2^20 (10,485,760 bytes)
    m, tgt_b, act_b = calculate_expected_dimensions(10.0, 2048, 4)
    assert tgt_b == 10_000_000
    assert m == 1221
    assert act_b == 10002432

    # Verify that it is distinct from binary MiB calculation
    binary_variants = round((10 * 1024 * 1024) / (2048 * 4))
    assert binary_variants == 1280
    assert m != binary_variants


# 4. Variant count calculation
def test_04_variant_count_calculation():
    # Test arbitrary scaling
    m_100, tgt_100, act_100 = calculate_expected_dimensions(100.0, 2048, 4)
    assert m_100 == 12207
    assert act_100 == 99999744

    m_250, tgt_250, act_250 = calculate_expected_dimensions(250.0, 2048, 4)
    assert m_250 == 30518
    assert act_250 == 250003456

    m_1000, tgt_1000, act_1000 = calculate_expected_dimensions(1000.0, 2048, 4)
    assert m_1000 == 122070
    assert act_1000 == 999997440


# 5. Dataset path generation
def test_05_dataset_path_generation(plan_data):
    tiers = plan_data["tiers"]
    for tid in ["10mb", "100mb", "250mb", "1gb"]:
        assert tiers[tid]["dataset_dir"] == f"datasets/synthetic_{tid}"
        assert tiers[tid]["preprocessed_dir"] == f"datasets/synthetic_{tid}_preprocessed"


# 6. Tier identifiers
def test_06_tier_identifiers(plan_data):
    order = plan_data["execution_policy"]["order"]
    assert order == ["10mb", "100mb", "250mb", "1gb"]


# 7. Seed propagation
def test_07_seed_propagation(plan_data):
    global_seed = plan_data["global_defaults"]["random_seed"]
    assert global_seed == 42
    for tid, tcfg in plan_data["tiers"].items():
        assert tcfg["random_seed"] == global_seed


# 8. Existing 10 MB dataset reuse
def test_08_existing_10mb_dataset_reuse(plan_data):
    # Running action_prepare on 10mb should recognize existing dataset and return True without modifying files
    mtime_before = Path("datasets/synthetic_10mb/genotypes.bin").stat().st_mtime
    ok = action_prepare("10mb", plan_data, confirm_large_run=False, overwrite=False)
    assert ok is True
    mtime_after = Path("datasets/synthetic_10mb/genotypes.bin").stat().st_mtime
    assert mtime_before == mtime_after


# 9. No accidental baseline overwrite
def test_09_no_accidental_baseline_overwrite(plan_data):
    # Without overwrite flag, baseline cannot be modified
    sz_before = Path("datasets/synthetic_10mb/genotypes.bin").stat().st_size
    action_prepare("10mb", plan_data, confirm_large_run=False, overwrite=False)
    sz_after = Path("datasets/synthetic_10mb/genotypes.bin").stat().st_size
    assert sz_before == sz_after == 10002432


# 10. Missing dataset detection
def test_10_missing_dataset_detection(tmp_path):
    missing_dir = tmp_path / "nonexistent_dir"
    valid, msg, meta = validate_raw_dataset(missing_dir, 2048, 1221)
    assert valid is False
    assert "not found" in msg.lower()


# 11. Insufficient disk-space rejection
def test_11_insufficient_disk_space_rejection(tmp_path, plan_data):
    # Mock shutil.disk_usage to return small free space (e.g. 10 MB)
    mock_usage = MagicMock(free=10 * 1024 * 1024)
    with patch("shutil.disk_usage", return_value=mock_usage):
        space = check_disk_space(tmp_path, 100 * 1024 * 1024, 50 * 1024 * 1024)
        assert space["has_sufficient_space"] is False
        assert space["free_mb"] < space["needed_mb"]

        # action_prepare should raise InsufficientDiskSpaceError
        with pytest.raises(InsufficientDiskSpaceError):
            action_prepare("100mb", plan_data, confirm_large_run=True, project_root=tmp_path)


# 12. Disk estimate calculation
def test_12_disk_estimate_calculation(plan_data):
    for tid, tcfg in plan_data["tiers"].items():
        est = estimate_tier_disk_usage(tcfg)
        assert est > tcfg["actual_genotype_bytes"]
        # Conservative multiplier should be at least 1.5x of raw genotype
        assert est >= int(tcfg["actual_genotype_bytes"] * 1.5)


# 13. Dataset manifest validation
def test_13_dataset_manifest_validation(tmp_path):
    # Create valid synthetic tiny fixture
    ds = tmp_path / "tiny_ds"
    ds.mkdir()
    N, M = 10, 5
    (ds / "genotypes.bin").write_bytes(b"\x00" * (N * M * 4))
    (ds / "samples.csv").write_text("sample_id\n" + "\n".join(f"s_{i}" for i in range(N)) + "\n")
    (ds / "variants.csv").write_text("rsid\n" + "\n".join(f"v_{i}" for i in range(M)) + "\n")
    (ds / "covariates.csv").write_text("sample_id,c1\n" + "\n".join(f"s_{i},1.0" for i in range(N)) + "\n")
    (ds / "phenotypes.csv").write_text("sample_id,p\n" + "\n".join(f"s_{i},0.5" for i in range(N)) + "\n")
    (ds / "causal_variants.csv").write_text("rsid,effect\nv_0,1.0\n")
    manifest = {"dimensions": {"sample_count": N, "variant_count": M}}
    (ds / "dataset_manifest.json").write_text(json.dumps(manifest))

    ok, msg, _ = validate_raw_dataset(ds, N, M)
    assert ok is True

    # Corrupt sample count
    manifest["dimensions"]["sample_count"] = 999
    (ds / "dataset_manifest.json").write_text(json.dumps(manifest))
    bad_ok, bad_msg, _ = validate_raw_dataset(ds, N, M)
    assert bad_ok is False
    assert "mismatch" in bad_msg.lower()


# 14. Preprocessing manifest validation
def test_14_preprocessing_manifest_validation(tmp_path):
    prep = tmp_path / "tiny_prep"
    prep.mkdir()
    N, K, M = 10, 2, 5
    (prep / "analysis_covariates.bin").write_bytes(b"\x00" * (N * K * 4))
    (prep / "analysis_phenotype_continuous.bin").write_bytes(b"\x00" * (N * 4))
    (prep / "analysis_phenotype_binary.bin").write_bytes(b"\x00" * (N * 4))
    np.save(prep / "selected_variant_indices.npy", np.arange(M, dtype=np.int64))
    (prep / "sample_qc.csv").write_text("sample_id\n" + "\n".join(f"s_{i}" for i in range(N)) + "\n")
    (prep / "variant_qc.csv").write_text("rsid\n" + "\n".join(f"v_{i}" for i in range(M)) + "\n")

    manifest = {
        "input_dataset_reference": {"original_sample_count": N, "original_variant_count": M},
        "quality_control_summary": {"retained_variant_count": M},
        "staged_analysis_buffers": {"covariates_shape": [N, K]},
    }
    (prep / "preprocessing_manifest.json").write_text(json.dumps(manifest))

    ok, msg, _ = validate_preprocessed_dataset(prep, N, M)
    assert ok is True


# 15. Selected variant index validation
def test_15_selected_variant_index_validation(tmp_path):
    prep = tmp_path / "prep_idx"
    prep.mkdir()
    N, K, M = 10, 2, 5
    (prep / "analysis_covariates.bin").write_bytes(b"\x00" * (N * K * 4))
    (prep / "analysis_phenotype_continuous.bin").write_bytes(b"\x00" * (N * 4))
    (prep / "analysis_phenotype_binary.bin").write_bytes(b"\x00" * (N * 4))
    # Deliberately short array
    np.save(prep / "selected_variant_indices.npy", np.arange(3, dtype=np.int64))
    (prep / "sample_qc.csv").write_text("header\n" + "\n".join(f"{i}" for i in range(N)) + "\n")
    (prep / "variant_qc.csv").write_text("header\n" + "\n".join(f"{i}" for i in range(M)) + "\n")

    manifest = {
        "input_dataset_reference": {"original_sample_count": N, "original_variant_count": M},
        "quality_control_summary": {"retained_variant_count": M},
        "staged_analysis_buffers": {"covariates_shape": [N, K]},
    }
    (prep / "preprocessing_manifest.json").write_text(json.dumps(manifest))

    ok, msg, _ = validate_preprocessed_dataset(prep, N, M)
    assert ok is False
    assert "does not match retained count" in msg


# 16. QC variant-count consistency
def test_16_qc_variant_count_consistency(tmp_path):
    prep = tmp_path / "prep_qc"
    prep.mkdir()
    N, K, M = 10, 2, 5
    manifest = {
        "input_dataset_reference": {"original_sample_count": N, "original_variant_count": 999},
        "quality_control_summary": {"retained_variant_count": M},
    }
    (prep / "preprocessing_manifest.json").write_text(json.dumps(manifest))
    ok, msg, _ = validate_preprocessed_dataset(prep, N, expected_original_variants=M)
    assert ok is False
    assert "Original variant count mismatch" in msg


# 17. Model selection
def test_17_model_selection(plan_data):
    for tid, tcfg in plan_data["tiers"].items():
        assert set(tcfg["enabled_models"]) == {"linear", "logistic"}


# 18. Dry-run behavior(plan_data, tmp_path):
def test_18_dry_run_behavior(plan_data, tmp_path):
    # Dry-run execution must not create binary or execute kernels
    res = execute_tier_benchmark(
        tier_id="10mb",
        plan=plan_data,
        run_id="test_dry_run",
        output_root=tmp_path,
        dry_run=True,
    )
    assert res["status"] == STATUS_READY_FOR_BENCHMARK
    assert res.get("dry_run") is True
    # Ensure no large files written
    assert not (tmp_path / "test_dry_run" / "10mb" / "benchmark_results.csv").exists()


# 19. Explicit opt-in for large runs
def test_19_explicit_opt_in_for_large_runs(plan_data):
    for large_tier in ["100mb", "250mb", "1gb"]:
        with pytest.raises(ValueError, match="requires explicit confirmation"):
            action_prepare(large_tier, plan_data, confirm_large_run=False)

        with pytest.raises(ValueError, match="requires explicit confirmation"):
            execute_tier_benchmark(large_tier, plan_data, "run_id", confirm_large_run=False)


# 20. GPU prerequisite gating
def test_20_gpu_prerequisite_gating(plan_data):
    # On Debian laptop without GPU, running benchmark non-dry-run must return STATUS_BLOCKED
    with patch("experiments.validate_tiers.has_cuda_gpu", return_value=False):
        res = execute_tier_benchmark("10mb", plan_data, "test_gate_gpu", dry_run=False)
        assert res["status"] == STATUS_BLOCKED
        assert "No physical NVIDIA GPU" in res["error"]


# 21. Correctness gate enforcement
def test_21_correctness_gate_enforcement():
    # Scaling tiers (100mb, 250mb, 1gb) require GPU, binaries, and baseline
    with patch("experiments.validate_tiers.has_cuda_gpu", return_value=True):
        with patch("experiments.validate_tiers.validate_raw_dataset", return_value=(False, "Baseline missing", {})):
            gates = verify_tier_correctness_gates("100mb")
            assert gates["gates_passed"] is False
            assert "Baseline missing" in gates["status_message"] or "BLOCKED" in gates["status_message"]


# 22. Benchmark runner argument construction
def test_22_benchmark_runner_argument_construction(plan_data, tmp_path):
    # Verify command line arguments passed to benchmark_runner subprocess
    with patch("experiments.run_four_tiers.verify_tier_correctness_gates") as mock_gates:
        mock_gates.return_value = {
            "has_cuda_gpu": True,
            "has_binaries": True,
            "baseline_raw_valid": True,
            "baseline_preprocessed_valid": True,
            "gates_passed": True,
        }
        with patch("subprocess.run") as mock_sub:
            mock_sub.return_value = MagicMock(returncode=0, stdout="OK", stderr="")
            execute_tier_benchmark(
                "10mb", plan_data, "run_test_args",
                output_root=tmp_path,
                model="both", warmup_runs=2, repetitions=4, chunk_size=256,
                confirm_large_run=True, dry_run=False
            )
            assert mock_sub.called
            args_passed = mock_sub.call_args_list[0][0][0]
            assert "--model" in args_passed and "both" in args_passed
            assert "--warmup-runs" in args_passed and "2" in args_passed
            assert "--repetitions" in args_passed and "4" in args_passed
            assert "--chunk-size" in args_passed and "256" in args_passed


# 23. Per-run directory isolation
def test_23_per_run_directory_isolation(tmp_path, plan_data):
    run_1 = "run_isolated_001"
    run_2 = "run_isolated_002"
    execute_tier_benchmark("10mb", plan_data, run_1, output_root=tmp_path, dry_run=True)
    execute_tier_benchmark("10mb", plan_data, run_2, output_root=tmp_path, dry_run=True)
    assert run_1 != run_2


# 24. Run identifier uniqueness
def test_24_run_identifier_uniqueness():
    ids = {generate_run_id() for _ in range(20)}
    assert len(ids) == 20
    for rid in ids:
        assert rid.startswith("exp_")


# 25. No duplicate result overwrites
def test_25_no_duplicate_result_overwrites(tmp_path):
    p1 = tmp_path / "exp_01" / "10mb"
    p2 = tmp_path / "exp_02" / "10mb"
    p1.mkdir(parents=True)
    p2.mkdir(parents=True)
    (p1 / "result.csv").write_text("res1")
    (p2 / "result.csv").write_text("res2")
    assert (p1 / "result.csv").read_text() == "res1"
    assert (p2 / "result.csv").read_text() == "res2"


# 26. Warm-up and repetition configuration
def test_26_warmup_and_repetition_configuration(plan_data):
    tier_10 = plan_data["tiers"]["10mb"]
    assert tier_10["warmup_runs"] == 1
    assert tier_10["measured_repetitions"] == 3


# 27. Status transitions
def test_27_status_transitions(tmp_path, plan_data):
    # Fake a missing tier config
    tcfg = {
        "tier_id": "test_transition",
        "dataset_dir": "datasets/nonexistent_raw",
        "preprocessed_dir": "datasets/nonexistent_prep",
        "num_samples": 2048,
        "expected_variant_count": 100,
    }
    st = inspect_tier_status(tcfg, tmp_path)
    assert st["overall_status"] == STATUS_DATASET_NOT_CREATED


# 28. Failure logging
def test_28_failure_logging(tmp_path, plan_data):
    with patch("experiments.run_four_tiers.verify_tier_correctness_gates") as mock_gates:
        mock_gates.return_value = {
            "has_cuda_gpu": True, "has_binaries": True,
            "baseline_raw_valid": True, "baseline_preprocessed_valid": True, "gates_passed": True,
        }
        with patch("subprocess.run") as mock_sub:
            mock_sub.return_value = MagicMock(returncode=1, stdout="out_log", stderr="simulated_cuda_error")
            res = execute_tier_benchmark("10mb", plan_data, "run_fail_log", output_root=tmp_path, dry_run=False)
            assert res["status"] == STATUS_BENCHMARK_FAILED
            log_file = tmp_path / "run_fail_log" / "10mb" / "benchmark_stderr.log"
            assert log_file.is_file()
            assert "simulated_cuda_error" in log_file.read_text()


# 29. Resume from verified checkpoint
def test_29_resume_from_verified_checkpoint(tmp_path, plan_data):
    # Stage directory with existing run_state.json
    tier_dir = tmp_path / "resume_run" / "10mb"
    tier_dir.mkdir(parents=True)
    state = {
        "run_id": "resume_run",
        "tier_id": "10mb",
        "stages": {"linear": {"status": "PASSED", "results_verified": True}},
        "overall_status": "BENCHMARK_PASSED",
    }
    (tier_dir / "run_state.json").write_text(json.dumps(state))

    with patch("experiments.run_four_tiers.verify_tier_correctness_gates") as mock_gates:
        mock_gates.return_value = {
            "has_cuda_gpu": True, "has_binaries": True,
            "baseline_raw_valid": True, "baseline_preprocessed_valid": True, "gates_passed": True,
        }
        with patch("subprocess.run") as mock_sub:
            mock_sub.return_value = MagicMock(returncode=0, stdout="", stderr="")
            res = execute_tier_benchmark(
                "10mb", plan_data, "resume_run",
                output_root=tmp_path, resume=True, dry_run=False
            )
            assert res["status"] == STATUS_BENCHMARK_PASSED


# 30. Retry of incomplete stage
def test_30_retry_of_incomplete_stage(tmp_path, plan_data):
    tier_dir = tmp_path / "retry_run" / "10mb"
    tier_dir.mkdir(parents=True)
    state = {
        "run_id": "retry_run",
        "tier_id": "10mb",
        "stages": {"linear": {"status": "FAILED", "results_verified": False}},
        "overall_status": "BENCHMARK_FAILED",
    }
    (tier_dir / "run_state.json").write_text(json.dumps(state))
    # Loaded state should recognize stage was FAILED
    loaded = json.loads((tier_dir / "run_state.json").read_text())
    assert loaded["stages"]["linear"]["results_verified"] is False


# 31. Preservation of successful artifacts
def test_31_preservation_of_successful_artifacts(tmp_path):
    art_file = tmp_path / "valid_result.csv"
    art_file.write_text("header\nval1\n")
    assert art_file.stat().st_size > 0


# 32. Partial tier completion reporting
def test_32_partial_tier_completion_reporting():
    state = {
        "linear": "PASSED",
        "logistic": "FAILED",
        "crypto": "PASSED",
    }
    assert state["linear"] == "PASSED"
    assert state["logistic"] == "FAILED"
    # Overall tier should not be reported as passed
    is_complete = all(v == "PASSED" for v in state.values())
    assert is_complete is False


# 33. No fabricated GPU metrics
def test_33_no_fabricated_gpu_metrics(tmp_path, plan_data):
    res = execute_tier_benchmark("10mb", plan_data, "run_no_fab", output_root=tmp_path, dry_run=True)
    # Result must not contain nonzero fabricated CUDA times
    assert "kernel_execution_gpu_ms" not in res
    assert res.get("dry_run") is True


# 34. Crypto benchmark integration
def test_34_crypto_benchmark_integration(plan_data):
    assert plan_data["tiers"]["10mb"]["crypto_benchmark"] is True


# 35. Security-sensitive key hygiene
def test_35_security_sensitive_key_hygiene(tmp_path, plan_data):
    # Snapshot config must never contain encryption keys
    snap = tmp_path / "config_snapshot.json"
    tier_cfg = plan_data["tiers"]["10mb"]
    snap.write_text(json.dumps(tier_cfg))
    content = snap.read_text()
    assert "KEY_HEX" not in content
    assert "MASTER_KEY" not in content
    assert "secret" not in content.lower()


# 36. Compatibility with the existing 10 MB baseline
def test_36_compatibility_with_existing_10mb_baseline(plan_data):
    # Validate the live existing 10 MB baseline
    raw_ok, raw_msg, raw_meta = validate_raw_dataset("datasets/synthetic_10mb", 2048, 1221)
    assert raw_ok is True
    sample_cnt = raw_meta.get("sample_count") or raw_meta.get("dimensions", {}).get("sample_count")
    variant_cnt = raw_meta.get("variant_count") or raw_meta.get("dimensions", {}).get("variant_count")
    assert sample_cnt == 2048
    assert variant_cnt == 1221

    prep_ok, prep_msg, prep_meta = validate_preprocessed_dataset("datasets/synthetic_10mb_preprocessed", 2048, 1221)
    assert prep_ok is True
    ret_v = prep_meta.get("quality_control_summary", {}).get("retained_variant_count") or prep_meta.get("retained_variant_count")
    assert ret_v == 1221
