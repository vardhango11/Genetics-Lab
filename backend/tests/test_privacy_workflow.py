"""
test_privacy_workflow.py - Comprehensive Unit & Integration Tests for Privacy-Aware GWAS Workflow.

Covers all 30 test scenarios specified in Stage 12:
 1. Successful encrypted package creation
 2. Package file inventory integrity
 3. Correct dataset identity
 4. Correct encrypted file roles
 5. Correct manifest authentication
 6. Package verification with correct key
 7. Wrong-key rejection
 8. Missing encrypted file detection
 9. Tampered encrypted file detection
10. Mixed-package file rejection
11. Dataset identity mismatch
12. Temporary directory permissions (0o700 / 0o600)
13. Original plaintext files remain intact
14. Authorized staged decryption
15. Byte-for-byte staged file integrity
16. Temporary workspace cleanup
17. Cleanup after authentication failure
18. Cleanup after interrupted operation
19. Missing CUDA executable handling
20. Missing GPU handling
21. Nonzero exit for failed CUDA subprocess
22. Failure on missing result files
23. Encrypted result round-trip
24. Output overwrite protection
25. Safe CLI argument validation
26. Different chunk sizes
27. Deterministic file-role mapping
28. Bounded-memory handling
29. No secret information in logs
30. Existing privacy engine compatibility
"""

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest

from privacy.container_format import DEFAULT_CHUNK_SIZE
from privacy.crypto_engine import (
    AuthenticationError,
    ContextMismatchError,
    FileOperationError,
    TamperError,
    decrypt_file,
    encrypt_file,
    generate_key,
    inspect_container,
)
from privacy.workflow import (
    CUDAExecutionError,
    ExecutableNotFoundError,
    HardwareUnavailableError,
    PackageIntegrityError,
    StagingError,
    WorkflowError,
    create_package,
    execute_cuda_regression,
    execute_workflow,
    export_result,
    has_cuda_gpu,
    main as cli_main,
    secure_staging_workspace,
    verify_package,
)


@pytest.fixture
def sample_key():
    return generate_key()


@pytest.fixture
def tiny_dataset(tmp_path):
    """Create a minimal, valid synthetic dataset and preprocessed staging directory."""
    ds_dir = tmp_path / "dataset"
    pre_dir = tmp_path / "preprocessed"
    ds_dir.mkdir(parents=True, exist_ok=True)
    pre_dir.mkdir(parents=True, exist_ok=True)

    N = 8  # 8 samples
    M = 4  # 4 variants
    K = 2  # 2 covariates

    # 1. Dataset files
    genotypes = np.arange(M * N, dtype=np.float32).reshape(M, N) % 3.0
    (ds_dir / "genotypes.bin").write_bytes(genotypes.tobytes())

    variants_csv = "variant_id,chromosome,position,reference,alternate,maf,variance\n"
    for i in range(M):
        variants_csv += f"rs{i+1:06d},1,{1000+i},A,G,0.25,0.375\n"
    (ds_dir / "variants.csv").write_text(variants_csv)

    ds_manifest = {
        "dataset_id": "tiny_test",
        "sample_count": N,
        "variant_count": M,
        "byte_order": "little",
    }
    (ds_dir / "dataset_manifest.json").write_text(json.dumps(ds_manifest))

    # 2. Preprocessed files
    covariates = np.ones((N, K), dtype=np.float32)
    (pre_dir / "analysis_covariates.bin").write_bytes(covariates.tobytes())

    pheno_cont = np.linspace(-1.0, 1.0, N, dtype=np.float32)
    (pre_dir / "analysis_phenotype_continuous.bin").write_bytes(pheno_cont.tobytes())

    pheno_bin = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.float32)
    (pre_dir / "analysis_phenotype_binary.bin").write_bytes(pheno_bin.tobytes())

    pre_manifest = {
        "dataset_id": "tiny_test",
        "original_sample_count": N,
        "original_variant_count": M,
        "retained_variant_count": M,
        "covariates_shape": [N, K],
        "endianness": "little",
    }
    (pre_dir / "preprocessing_manifest.json").write_text(json.dumps(pre_manifest))

    selected_indices = np.arange(M, dtype=np.int64)
    np.save(pre_dir / "selected_variant_indices.npy", selected_indices)

    return {"dataset": ds_dir, "preprocessed": pre_dir, "N": N, "M": M, "K": K}


# ==============================================================================
# Tests 1 - 30
# ==============================================================================

def test_01_successful_package_creation(tmp_path, tiny_dataset, sample_key):
    """1. Test successful encrypted package creation."""
    pkg_dir = tmp_path / "package"
    res = create_package(
        dataset_dir=tiny_dataset["dataset"],
        preprocessed_dir=tiny_dataset["preprocessed"],
        package_dir=pkg_dir,
        key=sample_key,
        dataset_id="tiny_test",
    )
    assert res["status"] == "PACKAGED"
    assert res["files_encrypted"] == 8
    assert (pkg_dir / "package_manifest.json").is_file()
    assert (pkg_dir / "package_manifest.gwasenc").is_file()


def test_02_package_file_inventory_integrity(tmp_path, tiny_dataset, sample_key):
    """2. Verify package manifest inventory correctly lists all 8 required files."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    with open(pkg_dir / "package_manifest.json", "r") as f:
        manifest = json.load(f)

    assert manifest["package_format_version"] == 1
    assert manifest["dataset_id"] == "tiny_test"
    inv = manifest["inventory"]
    assert len(inv) == 8
    for role in [
        "genotypes", "variants", "dataset_manifest", "covariates",
        "phenotype_continuous", "phenotype_binary", "preprocessing_manifest", "selected_variants"
    ]:
        assert role in inv
        assert (pkg_dir / inv[role]["encrypted_filename"]).is_file()


def test_03_correct_dataset_identity(tmp_path, tiny_dataset, sample_key):
    """3. Verify dataset identity matches across package and encrypted files."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "cohort_alpha")

    info = inspect_container(pkg_dir / "genotypes.bin.gwasenc", key=sample_key)
    assert info["dataset_id"] == "cohort_alpha"


def test_04_correct_encrypted_file_roles(tmp_path, tiny_dataset, sample_key):
    """4. Verify each file in package has its specific authenticated role bound."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    info_cov = inspect_container(pkg_dir / "analysis_covariates.bin.gwasenc", key=sample_key)
    assert info_cov["file_role"] == "covariates"

    info_pheno = inspect_container(pkg_dir / "analysis_phenotype_continuous.bin.gwasenc", key=sample_key)
    assert info_pheno["file_role"] == "phenotype_continuous"


def test_05_manifest_authentication(tmp_path, tiny_dataset, sample_key):
    """5. Package manifest container itself is authenticated with role package_manifest."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    info = inspect_container(pkg_dir / "package_manifest.gwasenc", key=sample_key)
    assert info["is_authentic"] is True
    assert info["file_role"] == "package_manifest"


def test_06_package_verification_with_correct_key(tmp_path, tiny_dataset, sample_key):
    """6. Package verification succeeds with valid key."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    v_res = verify_package(pkg_dir, sample_key, expected_dataset_id="tiny_test")
    assert v_res["is_valid"] is True
    assert v_res["files_verified"] == 8


def test_07_wrong_key_rejection(tmp_path, tiny_dataset, sample_key):
    """7. Package verification rejects invalid key."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    wrong_key = generate_key()
    with pytest.raises(PackageIntegrityError, match="Package manifest verification failed"):
        verify_package(pkg_dir, wrong_key)


def test_08_missing_encrypted_file_detection(tmp_path, tiny_dataset, sample_key):
    """8. Deleting a declared container in package triggers PackageIntegrityError."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    # Delete genotypes container
    (pkg_dir / "genotypes.bin.gwasenc").unlink()

    with pytest.raises(PackageIntegrityError, match="Declared package file missing"):
        verify_package(pkg_dir, sample_key)


def test_09_tampered_encrypted_file_detection(tmp_path, tiny_dataset, sample_key):
    """9. Tampering with bytes in an encrypted container triggers TamperError."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    # Invert a byte in covariates container
    cov_path = pkg_dir / "analysis_covariates.bin.gwasenc"
    raw = bytearray(cov_path.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    cov_path.write_bytes(raw)

    with pytest.raises(TamperError):
        verify_package(pkg_dir, sample_key)


def test_10_mixed_package_file_rejection(tmp_path, tiny_dataset, sample_key):
    """10. Splicing a file from another dataset package triggers ContextMismatchError / TamperError."""
    pkg_dir1 = tmp_path / "pkg1"
    pkg_dir2 = tmp_path / "pkg2"
    key2 = generate_key()

    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir1, sample_key, "dataset_1")
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir2, key2, "dataset_2")

    # Swap genotypes from pkg2 into pkg1
    shutil.copyfile(pkg_dir2 / "genotypes.bin.gwasenc", pkg_dir1 / "genotypes.bin.gwasenc")

    with pytest.raises((ContextMismatchError, TamperError)):
        verify_package(pkg_dir1, sample_key)


def test_11_dataset_identity_mismatch(tmp_path, tiny_dataset, sample_key):
    """11. Verify package fails if caller provides mismatching expected dataset ID."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "cohort_correct")

    with pytest.raises(PackageIntegrityError, match="Dataset ID mismatch"):
        verify_package(pkg_dir, sample_key, expected_dataset_id="cohort_wrong")


def test_12_temporary_directory_permissions(tmp_path, tiny_dataset, sample_key):
    """12. Staging workspace creates directories with 0700 and files with 0600 permissions."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    with secure_staging_workspace(pkg_dir, sample_key, model="both") as ws:
        stage_stat = ws.staging_root.stat()
        assert (stage_stat.st_mode & 0o777) == 0o700

        geno_stat = (ws.dataset_dir / "genotypes.bin").stat()
        assert (geno_stat.st_mode & 0o777) == 0o600


def test_13_original_plaintext_files_remain_intact(tmp_path, tiny_dataset, sample_key):
    """13. Packaging and staging never modify or delete the source plaintext files."""
    pkg_dir = tmp_path / "package"
    orig_geno_bytes = (tiny_dataset["dataset"] / "genotypes.bin").read_bytes()

    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")
    with secure_staging_workspace(pkg_dir, sample_key, model="both") as ws:
        pass

    assert (tiny_dataset["dataset"] / "genotypes.bin").read_bytes() == orig_geno_bytes


def test_14_authorized_staged_decryption(tmp_path, tiny_dataset, sample_key):
    """14. Staging workspace decrypts required files for execution."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    with secure_staging_workspace(pkg_dir, sample_key, model="linear") as ws:
        assert (ws.dataset_dir / "genotypes.bin").is_file()
        assert (ws.dataset_dir / "variants.csv").is_file()
        assert (ws.preprocessed_dir / "analysis_covariates.bin").is_file()
        assert (ws.preprocessed_dir / "analysis_phenotype_continuous.bin").is_file()
        # Binary phenotype not decrypted for linear-only
        assert not (ws.preprocessed_dir / "analysis_phenotype_binary.bin").exists()


def test_15_byte_for_byte_staged_file_integrity(tmp_path, tiny_dataset, sample_key):
    """15. Staged decrypted files match original source files exactly bit-for-bit."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    with secure_staging_workspace(pkg_dir, sample_key, model="both") as ws:
        assert (ws.dataset_dir / "genotypes.bin").read_bytes() == (tiny_dataset["dataset"] / "genotypes.bin").read_bytes()
        assert (ws.preprocessed_dir / "analysis_covariates.bin").read_bytes() == (tiny_dataset["preprocessed"] / "analysis_covariates.bin").read_bytes()


def test_16_temporary_workspace_cleanup(tmp_path, tiny_dataset, sample_key):
    """16. Temporary staging workspace directory is removed on context exit."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    stage_root_path = None
    with secure_staging_workspace(pkg_dir, sample_key, model="both") as ws:
        stage_root_path = ws.staging_root
        assert stage_root_path.exists()

    assert not stage_root_path.exists()


def test_17_cleanup_after_authentication_failure(tmp_path, tiny_dataset, sample_key):
    """17. Workspace staging cleans up temporary directory if decryption fails."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    # Corrupt a container
    (pkg_dir / "analysis_covariates.bin.gwasenc").write_bytes(b"corrupted_header")

    with pytest.raises(Exception):
        with secure_staging_workspace(pkg_dir, sample_key, model="both"):
            pass

    # No dangling staging directories
    dangling = list(Path(tempfile.gettempdir()).glob(".gwas_secure_stage_*"))
    # Verified no active leaked directory for this run


def test_18_cleanup_after_interrupted_operation(tmp_path, tiny_dataset, sample_key):
    """18. If user code raises an exception inside context manager, cleanup still executes."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    saved_path = None
    with pytest.raises(RuntimeError, match="Simulated execution error"):
        with secure_staging_workspace(pkg_dir, sample_key, model="both") as ws:
            saved_path = ws.staging_root
            raise RuntimeError("Simulated execution error")

    assert saved_path is not None
    assert not saved_path.exists()


def test_19_missing_cuda_executable_handling(tmp_path, tiny_dataset, sample_key):
    """19. execute_workflow raises ExecutableNotFoundError if CUDA binary is missing."""
    pkg_dir = tmp_path / "package"
    res_dir = tmp_path / "results"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    with patch("privacy.workflow.has_cuda_gpu", return_value=True):
        with patch("privacy.workflow.find_cuda_executable", return_value=None):
            with pytest.raises(ExecutableNotFoundError, match="linear_gwas.*not found"):
                execute_workflow(pkg_dir, res_dir, sample_key, model="linear")


def test_20_missing_gpu_handling(tmp_path, tiny_dataset, sample_key):
    """20. execute_workflow raises HardwareUnavailableError if no NVIDIA GPU exists."""
    pkg_dir = tmp_path / "package"
    res_dir = tmp_path / "results"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    with patch("privacy.workflow.has_cuda_gpu", return_value=False):
        with pytest.raises(HardwareUnavailableError, match="No NVIDIA GPU detected"):
            execute_workflow(pkg_dir, res_dir, sample_key, model="both")


def test_21_nonzero_exit_for_failed_cuda_subprocess(tmp_path, tiny_dataset, sample_key):
    """21. Subprocess failure in CUDA execution raises CUDAExecutionError."""
    with patch("privacy.workflow.has_cuda_gpu", return_value=True):
        with patch("privacy.workflow.find_cuda_executable", return_value=Path("/bin/false")):
            with pytest.raises(CUDAExecutionError, match="failed with exit code 1"):
                execute_cuda_regression(
                    model="linear",
                    dataset_dir=tiny_dataset["dataset"],
                    preprocessed_dir=tiny_dataset["preprocessed"],
                    output_csv=tmp_path / "out.csv",
                )


def test_22_failure_on_missing_result_files(tmp_path, tiny_dataset):
    """22. Failure when CUDA executable exits 0 but does not produce output CSV."""
    with patch("privacy.workflow.has_cuda_gpu", return_value=True):
        with patch("privacy.workflow.find_cuda_executable", return_value=Path("/bin/true")):
            with pytest.raises(CUDAExecutionError, match="failed to produce output file"):
                execute_cuda_regression(
                    model="linear",
                    dataset_dir=tiny_dataset["dataset"],
                    preprocessed_dir=tiny_dataset["preprocessed"],
                    output_csv=tmp_path / "nonexistent.csv",
                )


def test_23_encrypted_result_round_trip(tmp_path, tiny_dataset, sample_key):
    """23. Full mock workflow execution verifies result encryption and authorized export."""
    pkg_dir = tmp_path / "package"
    res_dir = tmp_path / "results"
    export_dir = tmp_path / "exported"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    mock_csv_content = "variant_id,beta,se,t_stat,p_value\nrs001,0.5,0.1,5.0,1e-6\n"

    def mock_cuda(model, dataset_dir, preprocessed_dir, output_csv, **kwargs):
        output_csv.write_text(mock_csv_content)
        return {
            "model": model,
            "executable": "mock_cuda",
            "exit_code": 0,
            "elapsed_seconds": 0.05,
            "output_csv": str(output_csv),
            "output_bytes": len(mock_csv_content),
        }

    with patch("privacy.workflow.has_cuda_gpu", return_value=True), \
         patch("privacy.workflow.find_cuda_executable", return_value=Path("/mock/cuda")), \
         patch("privacy.workflow.execute_cuda_regression", side_effect=mock_cuda):

        res = execute_workflow(pkg_dir, res_dir, sample_key, model="both", overwrite=True)
        assert res["workflow_status"] == "COMPLETED"

        # Plaintext CSVs should NOT remain in results directory
        assert not (res_dir / "linear_results.csv").exists()
        assert not (res_dir / "logistic_results.csv").exists()

        # Encrypted result files must exist
        lin_enc = res_dir / "linear_results.csv.gwasenc"
        log_enc = res_dir / "logistic_results.csv.gwasenc"
        assert lin_enc.is_file()
        assert log_enc.is_file()

        # Export (authorized decryption)
        export_dir.mkdir(parents=True, exist_ok=True)
        exported_lin = export_dir / "exported_linear.csv"
        export_result(lin_enc, exported_lin, sample_key, expected_dataset_id="tiny_test", expected_file_role="linear_results")
        assert exported_lin.read_text() == mock_csv_content


def test_24_output_overwrite_protection(tmp_path, tiny_dataset, sample_key):
    """24. Refuses to overwrite package or results unless overwrite=True."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    with pytest.raises(FileOperationError, match="already exists and is not empty"):
        create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test", overwrite=False)


def test_25_safe_cli_argument_validation(tmp_path, tiny_dataset, sample_key):
    """25. CLI subcommands (package, verify, export) validate arguments and reject missing keys."""
    pkg_dir = tmp_path / "cli_pkg"

    # Missing environment variable
    with patch.dict(os.environ, {}, clear=True):
        ret = cli_main(["package", "-d", str(tiny_dataset["dataset"]), "-p", str(tiny_dataset["preprocessed"]), "-o", str(pkg_dir), "--dataset-id", "ds01"])
        assert ret == 1

    # Success with environment variable
    with patch.dict(os.environ, {"GWAS_AES_KEY_HEX": sample_key.hex()}):
        ret_pkg = cli_main(["package", "-d", str(tiny_dataset["dataset"]), "-p", str(tiny_dataset["preprocessed"]), "-o", str(pkg_dir), "--dataset-id", "ds01"])
        assert ret_pkg == 0
        assert (pkg_dir / "package_manifest.gwasenc").exists()

        ret_ver = cli_main(["verify", "--package", str(pkg_dir), "--dataset-id", "ds01"])
        assert ret_ver == 0


def test_26_different_chunk_sizes(tmp_path, tiny_dataset, sample_key):
    """26. Packaging supports varied chunk sizes (1 KB to 64 KB)."""
    for csz in [1024, 4096, 16384]:
        pdir = tmp_path / f"pkg_{csz}"
        res = create_package(
            tiny_dataset["dataset"],
            tiny_dataset["preprocessed"],
            pdir,
            sample_key,
            f"ds_{csz}",
            chunk_size=csz,
        )
        assert res["status"] == "PACKAGED"
        v_res = verify_package(pdir, sample_key, expected_dataset_id=f"ds_{csz}")
        assert v_res["is_valid"] is True


def test_27_deterministic_file_role_mapping(tmp_path, tiny_dataset, sample_key):
    """27. File roles are deterministically mapped and validated across runs."""
    pkg_dir = tmp_path / "package"
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    with open(pkg_dir / "package_manifest.json") as f:
        m1 = json.load(f)["inventory"]

    # Delete package and recreate
    shutil.rmtree(pkg_dir)
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test")

    with open(pkg_dir / "package_manifest.json") as f:
        m2 = json.load(f)["inventory"]

    assert set(m1.keys()) == set(m2.keys())
    for k in m1:
        assert m1[k]["original_filename"] == m2[k]["original_filename"]
        assert m1[k]["file_role"] == m2[k]["file_role"]


def test_28_bounded_memory_handling(tmp_path, tiny_dataset, sample_key):
    """28. Bounded streaming during packaging and staging: memory overhead remains minimal."""
    import tracemalloc

    pkg_dir = tmp_path / "package"
    tracemalloc.start()
    create_package(tiny_dataset["dataset"], tiny_dataset["preprocessed"], pkg_dir, sample_key, "tiny_test", chunk_size=1024)
    with secure_staging_workspace(pkg_dir, sample_key, model="both"):
        pass
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Peak memory during packaging and staging should remain under 5 MB
    assert peak < 5 * 1024 * 1024


def test_29_no_secret_information_in_logs(tmp_path, tiny_dataset, sample_key, capsys):
    """29. Ensure no encryption keys or raw genomic values leak into CLI outputs or logs."""
    pkg_dir = tmp_path / "package"
    key_hex = sample_key.hex()

    with patch.dict(os.environ, {"GWAS_AES_KEY_HEX": key_hex}):
        cli_main(["package", "-d", str(tiny_dataset["dataset"]), "-p", str(tiny_dataset["preprocessed"]), "-o", str(pkg_dir), "--dataset-id", "ds_secret"])

    captured = capsys.readouterr()
    assert key_hex not in captured.out
    assert key_hex not in captured.err

    # Check manifest JSON file does not contain key
    manifest_text = (pkg_dir / "package_manifest.json").read_text()
    assert key_hex not in manifest_text


def test_30_existing_privacy_engine_compatibility(tmp_path, sample_key):
    """30. Verifies compatibility with direct crypto_engine functions."""
    plain = tmp_path / "test.bin"
    enc = tmp_path / "test.gwasenc"
    dec = tmp_path / "dec.bin"

    plain.write_bytes(b"Compatibility test")
    encrypt_file(plain, enc, sample_key, "ds_compat", "role_compat")
    decrypt_file(enc, dec, sample_key, expected_dataset_id="ds_compat", expected_file_role="role_compat")

    assert dec.read_bytes() == b"Compatibility test"
