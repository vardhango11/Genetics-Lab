"""
privacy - Cryptographic Storage & Privacy Protection Layer.

Provides AES-128-GCM authenticated encryption for genomic datasets at rest,
bounded-memory streaming container formats (.gwasenc), secure key handling,
and end-to-end privacy workflow orchestration.
"""

from __future__ import annotations
import importlib
from typing import Any

__all__ = [
    # Crypto Engine
    "encrypt_file",
    "decrypt_file",
    "inspect_container",
    "generate_key",
    "validate_key",
    "load_key_from_env",
    "CryptoEngineError",
    "InvalidKeyError",
    "AuthenticationError",
    "TamperError",
    "ContainerFormatError",
    "TruncatedContainerError",
    "ChunkOrderError",
    "ContextMismatchError",
    "FileOperationError",
    # Workflow Orchestration
    "create_package",
    "verify_package",
    "secure_staging_workspace",
    "execute_workflow",
    "export_result",
    "WorkflowError",
    "HardwareUnavailableError",
    "ExecutableNotFoundError",
    "PackageIntegrityError",
    "StagingError",
    "CUDAExecutionError",
    "StagedPaths",
]


def __getattr__(name: str) -> Any:
    if name == "crypto_engine":
        return importlib.import_module("privacy.crypto_engine")
    if name == "container_format":
        return importlib.import_module("privacy.container_format")
    if name == "workflow":
        return importlib.import_module("privacy.workflow")

    # Workflow symbols
    wf = importlib.import_module("privacy.workflow")
    if hasattr(wf, name):
        return getattr(wf, name)

    # Crypto engine symbols
    ce = importlib.import_module("privacy.crypto_engine")
    if hasattr(ce, name):
        return getattr(ce, name)

    # Container format symbols
    cf = importlib.import_module("privacy.container_format")
    if hasattr(cf, name):
        return getattr(cf, name)

    raise AttributeError(f"module 'privacy' has no attribute '{name}'")
