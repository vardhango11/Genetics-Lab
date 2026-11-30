"""
workflow.py - Privacy-Aware End-to-End GWAS Workflow Orchestrator.

Orchestrates the complete lifecycle:
  1. Package dataset files into authenticated .gwasenc containers.
  2. Verify package completeness, AAD binding, and inventory integrity.
  3. Authorized decryption into an isolated, restricted temporary workspace.
  4. Native CUDA GWAS execution (linear, logistic, or both) on NVIDIA GPU.
  5. Encrypted result serialization (.gwasenc) and temporary plaintext cleanup.
  6. Audit logging and failure containment.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Set, Union

from privacy.container_format import (
    DEFAULT_CHUNK_SIZE,
    ContainerFormatError,
)
from privacy.crypto_engine import (
    AuthenticationError,
    ContextMismatchError,
    CryptoEngineError,
    FileOperationError,
    InvalidKeyError,
    TamperError,
    decrypt_file,
    encrypt_file,
    generate_key,
    inspect_container,
    load_key_from_env,
    validate_key,
    verify_container_integrity,
)


# ==============================================================================
# Exceptions
# ==============================================================================

class WorkflowError(Exception):
    """Base exception for privacy workflow failures."""
    pass


class HardwareUnavailableError(WorkflowError):
    """Raised when required GPU hardware is unavailable."""
    pass


class ExecutableNotFoundError(WorkflowError):
    """Raised when required native CUDA binaries are missing."""
    pass


class PackageIntegrityError(WorkflowError):
    """Raised when package inventory, manifest, or files fail validation."""
    pass


class StagingError(WorkflowError):
    """Raised when temporary staging or decryption fails."""
    pass


class CUDAExecutionError(WorkflowError):
    """Raised when native CUDA GWAS execution fails."""
    pass


# ==============================================================================
# Package Specification & Roles
# ==============================================================================

PACKAGE_FORMAT_VERSION: int = 1

PACKAGE_REQUIRED_ROLES: Dict[str, Dict[str, str]] = {
    "genotypes": {"source_dir": "dataset", "source_name": "genotypes.bin"},
    "variants": {"source_dir": "dataset", "source_name": "variants.csv"},
    "dataset_manifest": {"source_dir": "dataset", "source_name": "dataset_manifest.json"},
    "covariates": {"source_dir": "preprocessed", "source_name": "analysis_covariates.bin"},
    "phenotype_continuous": {"source_dir": "preprocessed", "source_name": "analysis_phenotype_continuous.bin"},
    "phenotype_binary": {"source_dir": "preprocessed", "source_name": "analysis_phenotype_binary.bin"},
    "preprocessing_manifest": {"source_dir": "preprocessed", "source_name": "preprocessing_manifest.json"},
    "selected_variants": {"source_dir": "preprocessed", "source_name": "selected_variant_indices.npy"},
}


@dataclass
class StagedPaths:
    staging_root: Path
    dataset_dir: Path
    preprocessed_dir: Path


# ==============================================================================
# Hardware & Subprocess Probes
# ==============================================================================

def has_cuda_gpu() -> bool:
    """Check if an NVIDIA GPU is available via nvidia-smi."""
    try:
        res = subprocess.run(
            ["nvidia-smi"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=5,
        )
        return res.returncode == 0
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired):
        return False


def find_cuda_executable(name: str, candidate_dirs: Optional[List[Union[str, Path]]] = None) -> Optional[Path]:
    """Locate a compiled CUDA binary."""
    dirs_to_check = candidate_dirs or [
        Path("cuda/build/bin"),
        Path("cuda/build"),
        Path("/usr/local/bin"),
    ]
    for d in dirs_to_check:
        p = Path(d) / name
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()
    
    # Also check PATH
    which_path = shutil.which(name)
    if which_path:
        return Path(which_path).resolve()

    return None


# ==============================================================================
# Package Creation & Verification
# ==============================================================================

def create_package(
    dataset_dir: Union[str, Path],
    preprocessed_dir: Union[str, Path],
    package_dir: Union[str, Path],
    key: Union[bytes, str],
    dataset_id: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Encrypt all required genomic analysis files into a secure dataset package.
    
    Creates:
      - Encrypted .gwasenc containers for all required files.
      - Authenticated package manifest binding file inventory, roles, and hashes.
    """
    raw_key = validate_key(key)
    abs_ds = Path(dataset_dir).resolve()
    abs_pre = Path(preprocessed_dir).resolve()
    abs_pkg = Path(package_dir).resolve()

    if not abs_ds.is_dir():
        raise FileOperationError(f"Dataset directory does not exist: '{abs_ds}'")
    if not abs_pre.is_dir():
        raise FileOperationError(f"Preprocessed directory does not exist: '{abs_pre}'")

    if abs_pkg.exists():
        if not overwrite and any(abs_pkg.iterdir()):
            raise FileOperationError(
                f"Package directory '{abs_pkg}' already exists and is not empty. Use overwrite=True."
            )
    else:
        abs_pkg.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    inventory: Dict[str, Dict[str, Any]] = {}
    total_plaintext_bytes = 0
    total_ciphertext_bytes = 0

    for role, info in PACKAGE_REQUIRED_ROLES.items():
        src_parent = abs_ds if info["source_dir"] == "dataset" else abs_pre
        src_file = src_parent / info["source_name"]

        if not src_file.is_file():
            raise PackageIntegrityError(
                f"Missing required genomic input file for role '{role}': '{src_file}'"
            )

        enc_filename = f"{info['source_name']}.gwasenc"
        out_enc_file = abs_pkg / enc_filename

        enc_result = encrypt_file(
            input_path=src_file,
            output_path=out_enc_file,
            key=raw_key,
            dataset_id=dataset_id,
            file_role=role,
            chunk_size=chunk_size,
            overwrite=overwrite,
        )

        container_info = inspect_container(out_enc_file, key=raw_key)

        inventory[role] = {
            "file_role": role,
            "original_filename": info["source_name"],
            "encrypted_filename": enc_filename,
            "source_dir_type": info["source_dir"],
            "plaintext_length": enc_result["plaintext_length"],
            "ciphertext_length": enc_result["ciphertext_length"],
            "chunk_count": enc_result["chunk_count"],
            "header_tag_hex": container_info["header_tag_hex"],
        }

        total_plaintext_bytes += enc_result["plaintext_length"]
        total_ciphertext_bytes += enc_result["ciphertext_length"]

    # Package Manifest (Metadata & Inventory)
    manifest_data = {
        "package_format_version": PACKAGE_FORMAT_VERSION,
        "dataset_id": dataset_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pipeline_version": "1.0.0",
        "supported_models": ["linear", "logistic"],
        "total_files": len(inventory),
        "total_plaintext_bytes": total_plaintext_bytes,
        "total_ciphertext_bytes": total_ciphertext_bytes,
        "inventory": inventory,
    }

    raw_manifest_path = abs_pkg / "package_manifest.json"
    with open(raw_manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    # Encrypt and authenticate the package manifest itself
    enc_manifest_path = abs_pkg / "package_manifest.gwasenc"
    encrypt_file(
        input_path=raw_manifest_path,
        output_path=enc_manifest_path,
        key=raw_key,
        dataset_id=dataset_id,
        file_role="package_manifest",
        chunk_size=chunk_size,
        overwrite=True,
    )

    # Restrict permissions
    os.chmod(raw_manifest_path, 0o600)
    os.chmod(enc_manifest_path, 0o600)

    elapsed_s = time.perf_counter() - t0

    return {
        "status": "PACKAGED",
        "package_dir": str(abs_pkg),
        "dataset_id": dataset_id,
        "files_encrypted": len(inventory),
        "total_plaintext_bytes": total_plaintext_bytes,
        "total_ciphertext_bytes": total_ciphertext_bytes,
        "elapsed_seconds": elapsed_s,
    }


def verify_package(
    package_dir: Union[str, Path],
    key: Union[bytes, str],
    expected_dataset_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Verify package completeness, cryptographic authenticity, and inventory integrity.
    
    Verifies:
      - Authenticated package manifest exists and passes AES-GCM verification.
      - All declared files exist with correct roles, sizes, and tags.
      - No unauthorized or extra files exist in the package directory.
    """
    raw_key = validate_key(key)
    abs_pkg = Path(package_dir).resolve()

    if not abs_pkg.is_dir():
        raise FileOperationError(f"Package directory does not exist: '{abs_pkg}'")

    enc_manifest = abs_pkg / "package_manifest.gwasenc"
    if not enc_manifest.is_file():
        raise PackageIntegrityError(
            f"Package manifest container missing: '{enc_manifest}'. Package is incomplete or corrupted."
        )

    # 1. Authenticate and read package manifest
    with tempfile.NamedTemporaryFile(prefix=".pkg_manifest_dec_", delete=False) as tmp:
        tmp_manifest_path = Path(tmp.name)
    try:
        decrypt_file(
            input_path=enc_manifest,
            output_path=tmp_manifest_path,
            key=raw_key,
            expected_dataset_id=expected_dataset_id,
            expected_file_role="package_manifest",
            overwrite=True,
        )
        with open(tmp_manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except (AuthenticationError, TamperError, ContextMismatchError) as exc:
        raise PackageIntegrityError(f"Package manifest verification failed: {exc}") from exc
    finally:
        if tmp_manifest_path.exists():
            tmp_manifest_path.unlink()

    # 2. Check dataset ID
    dataset_id = manifest.get("dataset_id")
    if expected_dataset_id and dataset_id != expected_dataset_id:
        raise PackageIntegrityError(
            f"Package dataset ID '{dataset_id}' does not match expected '{expected_dataset_id}'"
        )

    # 3. Check inventory completeness
    inventory = manifest.get("inventory", {})
    expected_roles = set(PACKAGE_REQUIRED_ROLES.keys())
    missing_roles = expected_roles - set(inventory.keys())
    if missing_roles:
        raise PackageIntegrityError(
            f"Package manifest is missing required roles: {sorted(missing_roles)}"
        )

    expected_files: Set[str] = {"package_manifest.json", "package_manifest.gwasenc"}
    for role, item in inventory.items():
        enc_name = item.get("encrypted_filename")
        if not enc_name:
            raise PackageIntegrityError(f"Inventory item for role '{role}' missing 'encrypted_filename'")

        expected_files.add(enc_name)
        enc_path = abs_pkg / enc_name
        if not enc_path.is_file():
            raise PackageIntegrityError(
                f"Declared package file missing for role '{role}': '{enc_name}'"
            )

        # Inspect and verify header authentication & metadata
        info = inspect_container(enc_path, key=raw_key)
        if not info["is_authentic"]:
            raise TamperError(
                f"File '{enc_name}' for role '{role}' failed cryptographic authentication (wrong key or tampering)"
            )
        if info["dataset_id"] != dataset_id:
            raise ContextMismatchError(
                f"File '{enc_name}' dataset ID '{info['dataset_id']}' mismatches package dataset ID '{dataset_id}'"
            )
        if info["file_role"] != role:
            raise ContextMismatchError(
                f"File '{enc_name}' role '{info['file_role']}' mismatches declared inventory role '{role}'"
            )
        if info["header_tag_hex"] != item.get("header_tag_hex"):
            raise TamperError(
                f"Header tag mismatch in '{enc_name}' for role '{role}' (possible file substitution)"
            )

        # Full cryptographic integrity verification across all chunks
        verify_container_integrity(
            path=enc_path,
            key=raw_key,
            expected_dataset_id=dataset_id,
            expected_file_role=role,
        )

    # 4. Check for unauthorized extraneous files in package
    actual_files = {p.name for p in abs_pkg.iterdir() if p.is_file()}
    extra_files = actual_files - expected_files
    if extra_files:
        raise PackageIntegrityError(
            f"Unauthorized extraneous files detected in package: {sorted(extra_files)}"
        )

    return {
        "status": "VERIFIED",
        "dataset_id": dataset_id,
        "files_verified": len(inventory),
        "is_valid": True,
    }


# ==============================================================================
# Secure Temporary Staging Workspace
# ==============================================================================

@contextmanager
def secure_staging_workspace(
    package_dir: Union[str, Path],
    key: Union[bytes, str],
    expected_dataset_id: Optional[str] = None,
    model: str = "both",
    custom_temp_dir: Optional[Union[str, Path]] = None,
) -> Generator[StagedPaths, None, None]:
    """
    Context manager providing an isolated, permission-restricted temporary workspace.

    Lifecycle:
      1. Verifies package integrity and authenticates the manifest.
      2. Creates temporary directory with restrictive permissions (0o700).
      3. Decrypts required files for the selected model into dataset/ and preprocessed/.
      4. Sets file permissions to owner read/write only (0o600).
      5. Yields StagedPaths to computation.
      6. On exit (success, failure, or interrupt): unlinks all temporary plaintext files.
    """
    raw_key = validate_key(key)
    abs_pkg = Path(package_dir).resolve()

    if model not in ("linear", "logistic", "both"):
        raise WorkflowError(f"Unsupported model '{model}'; must be 'linear', 'logistic', or 'both'")

    # 1. Verify package first
    verify_result = verify_package(abs_pkg, raw_key, expected_dataset_id=expected_dataset_id)
    dataset_id = verify_result["dataset_id"]

    # Read manifest inventory
    enc_manifest = abs_pkg / "package_manifest.gwasenc"
    with tempfile.NamedTemporaryFile(prefix=".manifest_read_", delete=False) as tmp_f:
        tmp_mpath = Path(tmp_f.name)
    try:
        decrypt_file(enc_manifest, tmp_mpath, raw_key, expected_dataset_id=dataset_id, expected_file_role="package_manifest", overwrite=True)
        with open(tmp_mpath, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    finally:
        if tmp_mpath.exists():
            tmp_mpath.unlink()

    inventory = manifest["inventory"]

    # 2. Determine roles to decrypt
    roles_to_decrypt: Set[str] = {
        "genotypes",
        "variants",
        "dataset_manifest",
        "covariates",
        "preprocessing_manifest",
        "selected_variants",
    }
    if model in ("linear", "both"):
        roles_to_decrypt.add("phenotype_continuous")
    if model in ("logistic", "both"):
        roles_to_decrypt.add("phenotype_binary")

    # 3. Create isolated staging workspace
    temp_parent = Path(custom_temp_dir).resolve() if custom_temp_dir else None
    if temp_parent and not temp_parent.is_dir():
        temp_parent.mkdir(parents=True, exist_ok=True)

    stage_root = Path(tempfile.mkdtemp(dir=temp_parent, prefix=".gwas_secure_stage_"))
    os.chmod(stage_root, 0o700)

    dataset_dir = stage_root / "dataset"
    preprocessed_dir = stage_root / "preprocessed"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    preprocessed_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(dataset_dir, 0o700)
    os.chmod(preprocessed_dir, 0o700)

    try:
        # Decrypt required files
        for role in roles_to_decrypt:
            item = inventory[role]
            src_enc = abs_pkg / item["encrypted_filename"]
            target_dir = dataset_dir if item["source_dir_type"] == "dataset" else preprocessed_dir
            target_file = target_dir / item["original_filename"]

            decrypt_file(
                input_path=src_enc,
                output_path=target_file,
                key=raw_key,
                expected_dataset_id=dataset_id,
                expected_file_role=role,
                overwrite=True,
            )
            os.chmod(target_file, 0o600)

        # Basic pre-execution validation of staged files
        for role in roles_to_decrypt:
            item = inventory[role]
            target_dir = dataset_dir if item["source_dir_type"] == "dataset" else preprocessed_dir
            tf = target_dir / item["original_filename"]
            if not tf.is_file():
                raise StagingError(f"Staged file missing after decryption: '{tf}'")
            if tf.stat().st_size != item["plaintext_length"]:
                raise StagingError(
                    f"Staged file size mismatch for '{tf.name}': "
                    f"got {tf.stat().st_size}, expected {item['plaintext_length']}"
                )

        yield StagedPaths(
            staging_root=stage_root,
            dataset_dir=dataset_dir,
            preprocessed_dir=preprocessed_dir,
        )

    finally:
        # Secure cleanup: remove all plaintext files and temporary staging tree
        shutil.rmtree(stage_root, ignore_errors=True)


# ==============================================================================
# Native CUDA Execution Integration
# ==============================================================================

def execute_cuda_regression(
    model: str,
    dataset_dir: Path,
    preprocessed_dir: Path,
    output_csv: Path,
    device_id: int = 0,
    chunk_size: int = 256,
    candidate_bin_dirs: Optional[List[Union[str, Path]]] = None,
) -> Dict[str, Any]:
    """
    Invoke native CUDA linear_gwas or logistic_gwas via safe subprocess execution.
    
    Strictly checks:
      - NVIDIA GPU hardware exists.
      - Executable exists and has execute permissions.
      - Never uses shell=True.
      - Does NOT fall back to CPU regression.
    """
    if not has_cuda_gpu():
        raise HardwareUnavailableError(
            "No NVIDIA GPU or active CUDA driver detected on this host. "
            "Native CUDA GWAS execution halted. (Laptop development environment)"
        )

    bin_name = "linear_gwas" if model == "linear" else "logistic_gwas"
    exe_path = find_cuda_executable(bin_name, candidate_dirs=candidate_bin_dirs)
    if not exe_path:
        raise ExecutableNotFoundError(
            f"Native CUDA executable '{bin_name}' not found. "
            f"Please build on the lab workstation using: cmake -S cuda -B cuda/build && cmake --build cuda/build"
        )

    cmd = [
        str(exe_path),
        "--dataset", str(dataset_dir),
        "--preprocessed", str(preprocessed_dir),
        "--output", str(output_csv),
        "--device", str(device_id),
        "--chunk-size", str(chunk_size),
    ]

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    elapsed_s = time.perf_counter() - t0

    if proc.returncode != 0:
        raise CUDAExecutionError(
            f"CUDA {bin_name} failed with exit code {proc.returncode}.\n"
            f"STDERR: {proc.stderr}\n"
            f"STDOUT: {proc.stdout}"
        )

    if not output_csv.is_file() or output_csv.stat().st_size == 0:
        raise CUDAExecutionError(
            f"CUDA {bin_name} completed with code 0 but failed to produce output file '{output_csv}'"
        )

    return {
        "model": model,
        "executable": str(exe_path),
        "exit_code": proc.returncode,
        "elapsed_seconds": elapsed_s,
        "output_csv": str(output_csv),
        "output_bytes": output_csv.stat().st_size,
    }


# ==============================================================================
# Complete Privacy-Aware Workflow
# ==============================================================================

def execute_workflow(
    package_dir: Union[str, Path],
    output_dir: Union[str, Path],
    key: Union[bytes, str],
    model: str = "both",
    device_id: int = 0,
    chunk_size: int = 256,
    custom_temp_dir: Optional[Union[str, Path]] = None,
    candidate_bin_dirs: Optional[List[Union[str, Path]]] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Execute the complete privacy-preserving GWAS workflow:
      Authorized Decryption -> Temporary Plaintext Staging -> Native CUDA GWAS -> Encrypted Result Serialization -> Cleanup.
    """
    raw_key = validate_key(key)
    abs_pkg = Path(package_dir).resolve()
    abs_out = Path(output_dir).resolve()

    if model not in ("linear", "logistic", "both"):
        raise WorkflowError(f"Unsupported model '{model}'; must be 'linear', 'logistic', or 'both'")

    # Pre-flight check: hardware must exist before attempting workflow
    if not has_cuda_gpu():
        raise HardwareUnavailableError(
            "Hardware prerequisite check failed: No NVIDIA GPU detected. "
            "Encrypted-to-GPU execution requires access to the lab workstation."
        )

    # Check executable existence
    if model in ("linear", "both"):
        if not find_cuda_executable("linear_gwas", candidate_dirs=candidate_bin_dirs):
            raise ExecutableNotFoundError(
                "Executable 'linear_gwas' not found. Compilation required before workflow execution."
            )
    if model in ("logistic", "both"):
        if not find_cuda_executable("logistic_gwas", candidate_dirs=candidate_bin_dirs):
            raise ExecutableNotFoundError(
                "Executable 'logistic_gwas' not found. Compilation required before workflow execution."
            )

    if not abs_out.exists():
        abs_out.mkdir(parents=True, exist_ok=True)
    os.chmod(abs_out, 0o700)

    # Output collision check
    linear_enc_out = abs_out / "linear_results.csv.gwasenc"
    logistic_enc_out = abs_out / "logistic_results.csv.gwasenc"
    if not overwrite:
        if model in ("linear", "both") and linear_enc_out.exists():
            raise FileOperationError(f"Encrypted result '{linear_enc_out}' already exists. Use overwrite=True.")
        if model in ("logistic", "both") and logistic_enc_out.exists():
            raise FileOperationError(f"Encrypted result '{logistic_enc_out}' already exists. Use overwrite=True.")

    # Temporary results directory for raw CUDA output before encryption
    res_temp_root = Path(tempfile.mkdtemp(dir=custom_temp_dir, prefix=".gwas_res_tmp_"))
    os.chmod(res_temp_root, 0o700)

    workflow_t0 = time.perf_counter()
    audit_stages: List[Dict[str, Any]] = []

    try:
        with secure_staging_workspace(
            package_dir=abs_pkg,
            key=raw_key,
            model=model,
            custom_temp_dir=custom_temp_dir,
        ) as workspace:
            
            # Read package dataset_id
            enc_manifest = abs_pkg / "package_manifest.gwasenc"
            hdr = inspect_container(enc_manifest, key=raw_key)
            dataset_id = hdr["dataset_id"]

            audit_stages.append({
                "stage": "staging_decryption",
                "status": "SUCCESS",
                "dataset_id": dataset_id,
            })

            # Run Linear GWAS
            linear_info = None
            if model in ("linear", "both"):
                temp_lin_csv = res_temp_root / "linear_results.csv"
                t_lin0 = time.perf_counter()
                linear_info = execute_cuda_regression(
                    model="linear",
                    dataset_dir=workspace.dataset_dir,
                    preprocessed_dir=workspace.preprocessed_dir,
                    output_csv=temp_lin_csv,
                    device_id=device_id,
                    chunk_size=chunk_size,
                    candidate_bin_dirs=candidate_bin_dirs,
                )
                audit_stages.append({
                    "stage": "cuda_linear_gwas",
                    "status": "SUCCESS",
                    "elapsed_seconds": time.perf_counter() - t_lin0,
                    "rows_written": linear_info["output_bytes"],
                })

                # Encrypt linear results
                encrypt_file(
                    input_path=temp_lin_csv,
                    output_path=linear_enc_out,
                    key=raw_key,
                    dataset_id=dataset_id,
                    file_role="linear_results",
                    overwrite=overwrite,
                )
                os.chmod(linear_enc_out, 0o600)
                temp_lin_csv.unlink()

            # Run Logistic GWAS
            logistic_info = None
            if model in ("logistic", "both"):
                temp_log_csv = res_temp_root / "logistic_results.csv"
                t_log0 = time.perf_counter()
                logistic_info = execute_cuda_regression(
                    model="logistic",
                    dataset_dir=workspace.dataset_dir,
                    preprocessed_dir=workspace.preprocessed_dir,
                    output_csv=temp_log_csv,
                    device_id=device_id,
                    chunk_size=chunk_size,
                    candidate_bin_dirs=candidate_bin_dirs,
                )
                audit_stages.append({
                    "stage": "cuda_logistic_gwas",
                    "status": "SUCCESS",
                    "elapsed_seconds": time.perf_counter() - t_log0,
                    "rows_written": logistic_info["output_bytes"],
                })

                # Encrypt logistic results
                encrypt_file(
                    input_path=temp_log_csv,
                    output_path=logistic_enc_out,
                    key=raw_key,
                    dataset_id=dataset_id,
                    file_role="logistic_results",
                    overwrite=overwrite,
                )
                os.chmod(logistic_enc_out, 0o600)
                temp_log_csv.unlink()

            # Record final audit report
            total_elapsed = time.perf_counter() - workflow_t0
            audit_report = {
                "workflow_status": "COMPLETED",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "dataset_id": dataset_id,
                "model": model,
                "device_id": device_id,
                "total_elapsed_seconds": total_elapsed,
                "stages": audit_stages,
            }

            audit_file = abs_out / "workflow_audit.json"
            with open(audit_file, "w", encoding="utf-8") as af:
                json.dump(audit_report, af, indent=2)
            os.chmod(audit_file, 0o600)

            # Also encrypt audit report
            encrypt_file(
                input_path=audit_file,
                output_path=abs_out / "workflow_audit.json.gwasenc",
                key=raw_key,
                dataset_id=dataset_id,
                file_role="workflow_audit",
                overwrite=True,
            )
            os.chmod(abs_out / "workflow_audit.json.gwasenc", 0o600)

            return audit_report

    finally:
        # Secure cleanup of temporary results directory
        shutil.rmtree(res_temp_root, ignore_errors=True)


# ==============================================================================
# Authorized Result Export
# ==============================================================================

def export_result(
    encrypted_file: Union[str, Path],
    output_file: Union[str, Path],
    key: Union[bytes, str],
    expected_dataset_id: Optional[str] = None,
    expected_file_role: Optional[str] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Explicitly authorized export/decryption of an encrypted result file (.gwasenc)
    for downstream statistical visualization and concordance checking.
    """
    raw_key = validate_key(key)
    res = decrypt_file(
        input_path=encrypted_file,
        output_path=output_file,
        key=raw_key,
        expected_dataset_id=expected_dataset_id,
        expected_file_role=expected_file_role,
        overwrite=overwrite,
    )
    return res


# ==============================================================================
# Command-Line Interface (CLI)
# ==============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m privacy.workflow",
        description="Privacy-Aware End-to-End GWAS Workflow Orchestrator (.gwasenc)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. Package
    pkg_p = subparsers.add_parser("package", help="Encrypt and package genomic files into .gwasenc directory")
    pkg_p.add_argument("--dataset", "-d", required=True, help="Raw dataset directory")
    pkg_p.add_argument("--preprocessed", "-p", required=True, help="Preprocessed dataset directory")
    pkg_p.add_argument("--output", "-o", required=True, help="Output encrypted package directory")
    pkg_p.add_argument("--dataset-id", required=True, help="Dataset identifier to bind in AAD")
    pkg_p.add_argument("--chunk-size", "-c", type=int, default=DEFAULT_CHUNK_SIZE, help="Chunk size in bytes")
    pkg_p.add_argument("--overwrite", "-f", action="store_true", help="Overwrite existing package directory")

    # 2. Verify
    ver_p = subparsers.add_parser("verify", help="Verify package completeness, AAD binding, and integrity")
    ver_p.add_argument("--package", required=True, help="Encrypted package directory")
    ver_p.add_argument("--dataset-id", default=None, help="Expected dataset identifier")

    # 3. Execute
    exe_p = subparsers.add_parser("execute", help="Decrypt, stage, run CUDA GWAS, and encrypt outputs")
    exe_p.add_argument("--package", required=True, help="Encrypted package directory")
    exe_p.add_argument("--output", "-o", required=True, help="Output directory for encrypted results")
    exe_p.add_argument("--model", "-m", choices=["linear", "logistic", "both"], default="both", help="GWAS model(s)")
    exe_p.add_argument("--device", type=int, default=0, help="CUDA device ID")
    exe_p.add_argument("--chunk-size", type=int, default=256, help="CUDA streaming chunk size")
    exe_p.add_argument("--temp-dir", default=None, help="Custom temporary staging directory")
    exe_p.add_argument("--overwrite", "-f", action="store_true", help="Overwrite existing results")

    # 4. Export
    exp_p = subparsers.add_parser("export", help="Authorized decryption of an encrypted result file")
    exp_p.add_argument("--input", "-i", required=True, help="Encrypted .gwasenc file")
    exp_p.add_argument("--output", "-o", required=True, help="Destination plaintext output path")
    exp_p.add_argument("--dataset-id", default=None, help="Expected dataset identifier")
    exp_p.add_argument("--role", default=None, help="Expected file role")
    exp_p.add_argument("--overwrite", "-f", action="store_true", help="Overwrite destination file")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        key = load_key_from_env()

        if args.command == "package":
            res = create_package(
                dataset_dir=args.dataset,
                preprocessed_dir=args.preprocessed,
                package_dir=args.output,
                key=key,
                dataset_id=args.dataset_id,
                chunk_size=args.chunk_size,
                overwrite=args.overwrite,
            )
            print("=================================================================")
            print(" Encrypted Dataset Packaging: SUCCESS")
            print("=================================================================")
            print(f"  Package Dir:      {res['package_dir']}")
            print(f"  Dataset ID:       {res['dataset_id']}")
            print(f"  Files Encrypted:  {res['files_encrypted']}")
            print(f"  Total Plaintext:  {res['total_plaintext_bytes']:,} bytes")
            print(f"  Total Ciphertext: {res['total_ciphertext_bytes']:,} bytes")
            print(f"  Time Elapsed:     {res['elapsed_seconds']:.2f} seconds")
            print("=================================================================")
            return 0

        elif args.command == "verify":
            res = verify_package(
                package_dir=args.package,
                key=key,
                expected_dataset_id=args.dataset_id,
            )
            print("=================================================================")
            print(" Encrypted Package Verification: PASS")
            print("=================================================================")
            print(f"  Dataset ID:       {res['dataset_id']}")
            print(f"  Files Verified:   {res['files_verified']}")
            print(f"  Authenticity:     VALID (AAD & GCM Tags Authenticated)")
            print("=================================================================")
            return 0

        elif args.command == "execute":
            res = execute_workflow(
                package_dir=args.package,
                output_dir=args.output,
                key=key,
                model=args.model,
                device_id=args.device,
                chunk_size=args.chunk_size,
                custom_temp_dir=args.temp_dir,
                overwrite=args.overwrite,
            )
            print("=================================================================")
            print(" Privacy-Aware End-to-End GWAS Execution: COMPLETED")
            print("=================================================================")
            print(f"  Dataset ID:       {res['dataset_id']}")
            print(f"  Model:            {res['model']}")
            print(f"  Elapsed Time:     {res['total_elapsed_seconds']:.2f} seconds")
            print("=================================================================")
            return 0

        elif args.command == "export":
            res = export_result(
                encrypted_file=args.input,
                output_file=args.output,
                key=key,
                expected_dataset_id=args.dataset_id,
                expected_file_role=args.role,
                overwrite=args.overwrite,
            )
            print("=================================================================")
            print(" Authorized Result Export: SUCCESS")
            print("=================================================================")
            print(f"  Exported File:    {res['output_path']}")
            print(f"  Plaintext Size:   {res['plaintext_length']:,} bytes")
            print("=================================================================")
            return 0

    except HardwareUnavailableError as exc:
        print(f"[HARDWARE UNAVAILABLE] {exc}", file=sys.stderr)
        return 2
    except WorkflowError as exc:
        print(f"[WORKFLOW ERROR] {exc}", file=sys.stderr)
        return 1
    except CryptoEngineError as exc:
        print(f"[CRYPTO ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[UNEXPECTED ERROR] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
