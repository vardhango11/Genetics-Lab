#!/usr/bin/env python3
"""
run_all.py - Master Application Entry Point & Unified Pipeline Orchestrator.

Subcommands:
    doctor  - Inspects host system, toolchain, Python environment, GPU, and CUDA binaries.
    smoke   - Runs foundational host-side validation checks and pytest test suite.
    full    - Master GWAS pipeline orchestrator (linear/logistic, numerical validation,
              privacy-aware workflow, benchmarks, and publication visualizations).
    status  - Inspects and reports previous execution states from results/runs/.

Research Prototype:
    GPU-Based Confidential Computing for Privacy-Preserving, Distributed GWAS.
    Target Workstation: Ubuntu 24.04 LTS, NVIDIA RTX 2000 Ada (16GB VRAM, sm_89), CUDA 13.3.
    Development Host: Debian 13 (Intel Core i5, CPU-only orchestration).
"""

from __future__ import annotations

import argparse
import datetime
import enum
import hashlib
import importlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED_DIRECTORIES = [
    "configs",
    "data",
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

REQUIRED_PYTHON_MODULES = [
    ("numpy", "NumPy"),
    ("scipy", "SciPy"),
    ("pandas", "Pandas"),
    ("statsmodels", "Statsmodels"),
    ("cryptography", "Cryptography"),
    ("matplotlib", "Matplotlib"),
    ("pytest", "Pytest"),
]

CANDIDATE_BINARY_DIRS = [
    Path("cuda/build/bin"),
    Path("cuda/bin"),
    Path("cuda/build"),
    Path("build/bin"),
]


# ==============================================================================
# Pipeline Status Enums & Dataclasses
# ==============================================================================

class StageStatus(str, enum.Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    PASSED = "PASSED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"
    SKIPPED = "SKIPPED"
    INTERRUPTED = "INTERRUPTED"


class RunStatus(str, enum.Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETE = "COMPLETE"
    PARTIALLY_COMPLETE = "PARTIALLY_COMPLETE"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"
    NUMERIC_VALIDATION_FAILED = "NUMERIC_VALIDATION_FAILED"


@dataclass
class StageRecord:
    name: str
    status: StageStatus = StageStatus.PENDING
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    duration_seconds: float = 0.0
    command: Optional[List[str]] = None
    exit_code: Optional[int] = None
    artifacts: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> StageRecord:
        data = dict(data)
        data["status"] = StageStatus(data["status"])
        return cls(**data)


@dataclass
class PipelineRunState:
    run_id: str
    created_at: str
    updated_at: str
    overall_status: RunStatus = RunStatus.PENDING
    dataset_id: str = "synthetic_10mb"
    dataset_dir: str = "datasets/synthetic_10mb"
    preprocessed_dir: str = "datasets/synthetic_10mb_preprocessed"
    model: str = "both"
    device_id: int = 0
    chunk_size: int = 512
    config_hash: str = ""
    stages: Dict[str, StageRecord] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "overall_status": self.overall_status.value,
            "dataset_id": self.dataset_id,
            "dataset_dir": self.dataset_dir,
            "preprocessed_dir": self.preprocessed_dir,
            "model": self.model,
            "device_id": self.device_id,
            "chunk_size": self.chunk_size,
            "config_hash": self.config_hash,
            "stages": {k: v.to_dict() for k, v in self.stages.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PipelineRunState:
        data = dict(data)
        data["overall_status"] = RunStatus(data["overall_status"])
        stages_data = data.pop("stages", {})
        stages = {k: StageRecord.from_dict(v) for k, v in stages_data.items()}
        return cls(stages=stages, **data)


# ==============================================================================
# Utility & Environment Inspection Helpers
# ==============================================================================

def compute_file_sha256(path: Path) -> str:
    """Computes SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, data: Any, indent: int = 2) -> None:
    """Atomically writes JSON file using a hidden temporary file and os.replace."""
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def sanitize_command(cmd: List[str]) -> List[str]:
    """Scrub sensitive secrets (e.g. hex keys) from command lines before logging."""
    sanitized = []
    skip_next = False
    for i, token in enumerate(cmd):
        if skip_next:
            sanitized.append("[REDACTED_SECRET]")
            skip_next = False
            continue
        if token in ("--key-hex", "--key"):
            sanitized.append(token)
            skip_next = True
        elif len(token) == 32 and all(c in "0123456789abcdefABCDEF" for c in token):
            sanitized.append("[REDACTED_HEX_KEY]")
        else:
            sanitized.append(token)
    return sanitized


def find_executable(name: str, extra_dirs: Optional[Sequence[Path]] = None) -> Optional[Path]:
    """Locates a compiled binary in candidate build directories or system PATH."""
    search_dirs = list(extra_dirs or []) + [PROJECT_ROOT / d for d in CANDIDATE_BINARY_DIRS]
    for d in search_dirs:
        cand = d / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    which_path = shutil.which(name)
    if which_path is not None:
        return Path(which_path).resolve()
    return None


def check_python_version() -> dict:
    major, minor, micro = sys.version_info[:3]
    passed = (major, minor) >= (3, 11)
    return {
        "passed": passed,
        "version_str": f"{major}.{minor}.{micro}",
        "executable": sys.executable,
        "detail": "Python 3.11+ required" if not passed else "Compatible",
    }


def check_directories() -> dict:
    missing = []
    for d in REQUIRED_DIRECTORIES:
        p = PROJECT_ROOT / d
        if not p.is_dir():
            missing.append(d)
    return {
        "passed": len(missing) == 0,
        "missing": missing,
    }


def check_writable_paths() -> dict:
    non_writable = []
    for d in ["results", "datasets"]:
        p = PROJECT_ROOT / d
        p.mkdir(parents=True, exist_ok=True)
        test_file = p / ".test_write.tmp"
        try:
            test_file.write_text("test", encoding="utf-8")
            test_file.unlink()
        except Exception:
            non_writable.append(d)
    return {
        "passed": len(non_writable) == 0,
        "non_writable": non_writable,
    }


def check_python_modules() -> dict:
    results = {}
    all_passed = True
    for mod_name, label in REQUIRED_PYTHON_MODULES:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            results[label] = {"available": True, "version": ver}
        except ImportError:
            results[label] = {"available": False, "version": None}
            all_passed = False
    return {"passed": all_passed, "modules": results}


def check_toolchain() -> dict:
    cmake_path = shutil.which("cmake")
    nvcc_path = shutil.which("nvcc")
    if not nvcc_path and Path("/usr/local/cuda/bin/nvcc").is_file():
        nvcc_path = "/usr/local/cuda/bin/nvcc"

    gcc_path = shutil.which("g++") or shutil.which("gcc")
    nvidia_smi_path = shutil.which("nvidia-smi")

    gpu_detected = False
    gpu_name = None
    if nvidia_smi_path:
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0 and res.stdout.strip():
                gpu_detected = True
                gpu_name = res.stdout.strip().split("\n")[0]
        except Exception:
            pass

    return {
        "cmake": cmake_path,
        "gcc": gcc_path,
        "nvcc": nvcc_path,
        "nvidia_smi": nvidia_smi_path,
        "gpu_detected": gpu_detected,
        "gpu_name": gpu_name,
    }


def check_compiled_binaries(extra_dirs: Optional[Sequence[Path]] = None) -> Dict[str, Optional[Path]]:
    """Checks for existence of compiled CUDA binaries."""
    targets = ["device_check", "staging_smoke", "linear_gwas", "logistic_gwas"]
    return {tgt: find_executable(tgt, extra_dirs) for tgt in targets}


def check_config() -> dict:
    cfg_path = PROJECT_ROOT / "configs" / "default.json"
    if not cfg_path.is_file():
        return {"passed": False, "error": f"Config file missing at {cfg_path}"}
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        required_keys = [
            "project_metadata",
            "hardware_targets",
            "dataset_specifications",
            "statistical_models",
            "confidentiality",
            "paths",
        ]
        missing = [k for k in required_keys if k not in data]
        if missing:
            return {"passed": False, "error": f"Missing config keys: {missing}"}
        return {"passed": True, "data": data}
    except Exception as e:
        return {"passed": False, "error": str(e)}


# ==============================================================================
# Subcommand: doctor
# ==============================================================================

def cmd_doctor(args: argparse.Namespace) -> int:
    print("=================================================================")
    print(" Privacy-Aware GPU-Based GWAS Prototype - System Doctor")
    print("=================================================================")
    print(f"Project Root: {PROJECT_ROOT}\n")

    # 1. Platform
    print(f"OS / Platform:         {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python Executable:     {sys.executable}")

    # 2. Python Version
    py_info = check_python_version()
    status_py = "[OK]" if py_info["passed"] else "[FAIL]"
    print(f"Python Version:        {status_py} {py_info['version_str']} ({py_info['detail']})")

    # 3. Project Directories
    dir_info = check_directories()
    status_dir = "[OK]" if dir_info["passed"] else "[FAIL]"
    if dir_info["passed"]:
        print(f"Project Directories:   {status_dir} All {len(REQUIRED_DIRECTORIES)} required directories present")
    else:
        print(f"Project Directories:   {status_dir} Missing: {dir_info['missing']}")

    # 4. Writable Paths
    write_info = check_writable_paths()
    status_write = "[OK]" if write_info["passed"] else "[FAIL]"
    print(f"Output Paths Writable: {status_write} (results/ and datasets/)")

    # 5. Configuration
    cfg_info = check_config()
    status_cfg = "[OK]" if cfg_info["passed"] else "[FAIL]"
    if cfg_info["passed"]:
        print(f"Configuration File:    {status_cfg} Valid JSON at configs/default.json")
    else:
        print(f"Configuration File:    {status_cfg} {cfg_info.get('error')}")

    # 6. Python Modules
    print("\n--- Python Dependencies ---")
    mod_info = check_python_modules()
    for label, details in mod_info["modules"].items():
        if details["available"]:
            print(f"  [OK] {label:<16} {details['version']}")
        else:
            print(f"  [MISSING] {label:<12} (install via pip install -r requirements-dev.txt)")

    # 7. Toolchain & Hardware
    print("\n--- Build Toolchain & GPU Hardware ---")
    tc = check_toolchain()
    print(f"  CMake:               {'[FOUND] ' + tc['cmake'] if tc['cmake'] else '[MISSING]'}")
    print(f"  Host C++ Compiler:   {'[FOUND] ' + tc['gcc'] if tc['gcc'] else '[MISSING]'}")

    if tc["nvcc"]:
        print(f"  CUDA Compiler (nvcc):[FOUND] {tc['nvcc']}")
    else:
        print("  CUDA Compiler (nvcc):[NOT FOUND] (Development Laptop Mode: CPU orchestration active)")

    if tc["gpu_detected"]:
        print(f"  NVIDIA GPU:          [FOUND] {tc['gpu_name']}")
    else:
        print("  NVIDIA GPU:          [NOT FOUND] (Development Laptop Mode: No NVIDIA GPU detected)")

    # 8. Compiled CUDA Binaries
    print("\n--- Compiled Native CUDA Binaries ---")
    bins = check_compiled_binaries()
    for tgt_name, bin_path in bins.items():
        if bin_path:
            print(f"  {tgt_name:<20} [FOUND] {bin_path}")
        else:
            print(f"  {tgt_name:<20} [PENDING] (Compile via: cmake --build cuda/build --target {tgt_name})")

    print("\n=================================================================")
    all_core_ok = (
        py_info["passed"]
        and dir_info["passed"]
        and write_info["passed"]
        and mod_info["passed"]
        and cfg_info["passed"]
    )

    if all_core_ok:
        if tc["nvcc"] and tc["gpu_detected"]:
            print("Status: READY FOR GPU EXECUTION (Lab Workstation Environment)")
        else:
            print("Status: READY FOR HOST ORCHESTRATION (Development Laptop Environment)")
            print("Note:   Absence of CUDA on laptop does not impede Python orchestration & test setup.")
        print("=================================================================\n")
        return 0
    else:
        print("Status: ATTENTION REQUIRED (Foundational dependencies or directories missing)")
        print("=================================================================\n")
        return 1


# ==============================================================================
# Subcommand: smoke
# ==============================================================================

def cmd_smoke(args: argparse.Namespace) -> int:
    print("=================================================================")
    print(" Foundation Smoke Test - Privacy-Aware GPU-Based GWAS Prototype")
    print("=================================================================")
    print("[1/5] Validating configuration load...")
    cfg_info = check_config()
    if not cfg_info["passed"]:
        print(f"[FAIL] Configuration check failed: {cfg_info.get('error')}")
        return 1
    print("      Configuration parsed successfully.")

    print("[2/5] Validating project directory structure...")
    dir_info = check_directories()
    if not dir_info["passed"]:
        print(f"[FAIL] Missing directories: {dir_info['missing']}")
        return 1
    print("      All required directories exist.")

    print("[3/5] Validating output directories permissions...")
    write_info = check_writable_paths()
    if not write_info["passed"]:
        print(f"[FAIL] Non-writable paths: {write_info['non_writable']}")
        return 1
    print("      Output directories are writable.")

    print("[4/5] Validating core Python modules...")
    mod_info = check_python_modules()
    if not mod_info["passed"]:
        missing = [k for k, v in mod_info["modules"].items() if not v["available"]]
        print(f"[FAIL] Missing Python modules: {missing}")
        return 1
    print("      All required Python scientific libraries imported.")

    print("[5/5] Running pytest test suite...")
    test_dir = PROJECT_ROOT / "tests"
    try:
        import pytest
        os.environ["_GWAS_IN_SMOKE"] = "1"
        ret = pytest.main(["-q", "-k", "not test_cli_smoke", str(test_dir)])
        if ret != 0:
            print(f"[FAIL] Pytest exited with code {ret}")
            return int(ret)
        print("      Pytest suite passed.")
    except Exception as e:
        print(f"[FAIL] Failed to execute pytest: {e}")
        return 1

    print("\n=================================================================")
    print("[SUCCESS] Foundation Smoke Test PASSED cleanly.")
    print("Note: This is a foundation validation check. GPU GWAS algorithms have not executed yet.")
    print("=================================================================\n")
    return 0


# ==============================================================================
# Subcommand: status
# ==============================================================================

def cmd_status(args: argparse.Namespace) -> int:
    output_root = Path(args.output_root).resolve()
    print("=================================================================")
    print(" Pipeline Run Status Inspector")
    print("=================================================================")
    print(f"Output Root: {output_root}\n")

    if not output_root.is_dir():
        print(f"No pipeline runs found under {output_root} (directory does not exist).")
        print("=================================================================")
        return 0

    run_dirs = sorted([d for d in output_root.iterdir() if d.is_dir()])
    if not run_dirs:
        print(f"No pipeline runs found under {output_root}.")
        print("=================================================================")
        return 0

    if getattr(args, "run_id", None):
        target_dir = output_root / args.run_id
        state_file = target_dir / "run_state.json"
        if not state_file.is_file():
            print(f"[ERROR] Run state not found for run_id '{args.run_id}' at {state_file}")
            return 1
        with open(state_file, "r", encoding="utf-8") as f:
            state = json.load(f)

        print(f"Run ID:         {state.get('run_id')}")
        print(f"Overall Status: {state.get('overall_status')}")
        print(f"Created:        {state.get('created_at')}")
        print(f"Updated:        {state.get('updated_at')}")
        print(f"Model:          {state.get('model')}")
        print(f"Dataset ID:     {state.get('dataset_id')}")
        print(f"Chunk Size:     {state.get('chunk_size')}")
        print("\nStage Breakdown:")
        print(f"{'Stage':<26} {'Status':<12} {'Duration (s)':<14} {'Exit Code':<10}")
        print("-" * 65)
        for name, st in state.get("stages", {}).items():
            dur = f"{st.get('duration_seconds', 0.0):.2f}"
            ec = str(st.get("exit_code")) if st.get("exit_code") is not None else "-"
            print(f"{name:<26} {st.get('status', 'UNKNOWN'):<12} {dur:<14} {ec:<10}")
            if st.get("error"):
                print(f"  -> Error: {st.get('error')}")
            if st.get("artifacts"):
                print(f"  -> Artifacts: {', '.join(st.get('artifacts'))}")
        print("=================================================================")
        return 0

    print(f"{'Run ID':<30} {'Model':<10} {'Status':<16} {'Stages':<15} {'Created At'}")
    print("-" * 85)
    for r_dir in run_dirs:
        state_file = r_dir / "run_state.json"
        if state_file.is_file():
            try:
                with open(state_file, "r", encoding="utf-8") as f:
                    st = json.load(f)
                run_id = st.get("run_id", r_dir.name)
                model = st.get("model", "unknown")
                overall = st.get("overall_status", "UNKNOWN")
                stages = st.get("stages", {})
                passed_stages = sum(1 for s in stages.values() if s.get("status") == "PASSED")
                stage_str = f"{passed_stages}/{len(stages)} passed"
                created = st.get("created_at", "-")
                print(f"{run_id:<30} {model:<10} {overall:<16} {stage_str:<15} {created}")
            except Exception:
                print(f"{r_dir.name:<30} [UNREADABLE STATE FILE]")
        else:
            print(f"{r_dir.name:<30} [NO RUN STATE JSON]")

    print("=================================================================")
    return 0


# ==============================================================================
# Subcommand: full (Master Orchestrator)
# ==============================================================================

class MasterPipelineOrchestrator:
    """Unified Orchestrator for the Complete GWAS Application Lifecycle."""

    STAGES_ORDER = [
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

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.dataset_dir = Path(args.dataset).resolve()
        self.preprocessed_dir = Path(args.preprocessed).resolve()
        self.model = args.model.lower()
        self.device_id = args.device
        self.chunk_size = args.chunk_size
        self.dry_run = args.dry_run
        self.confirm_gpu_run = args.confirm_gpu_run
        self.with_privacy = args.with_privacy
        self.with_benchmarks = args.with_benchmarks
        self.with_plots = args.with_plots
        self.resume = args.resume
        self.overwrite = args.overwrite
        self.warmup_runs = args.warmup_runs
        self.repetitions = args.repetitions
        self.max_variants = args.max_variants

        self.candidate_bin_dirs = [
            Path(p).resolve() for p in (getattr(args, "candidate_bin_dirs", None) or [])
        ]

        # Generate or reuse Run ID
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        default_run_id = f"run_{now_utc.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        self.run_id = args.run_id if args.run_id else default_run_id
        if not re.match(r"^[a-zA-Z0-9_\-]+$", self.run_id):
            raise ValueError(
                f"Invalid run_id '{self.run_id}': must contain only alphanumeric characters, underscores, and hyphens (no slashes or path traversal)."
            )

        self.output_root = Path(args.output_root).resolve()
        self.run_dir = self.output_root / self.run_id
        self.logs_dir = self.run_dir / "logs"
        self.state_file = self.run_dir / "run_state.json"
        self.commands_log = self.run_dir / "commands.jsonl"

        self.state: Optional[PipelineRunState] = None
        self.dataset_manifest: Dict[str, Any] = {}
        self.preprocessing_manifest: Dict[str, Any] = {}
        self.dataset_id = "synthetic_10mb"

        # Regression result paths
        self.linear_results_path = self.run_dir / "linear" / "linear_results.csv"
        self.logistic_results_path = self.run_dir / "logistic" / "logistic_results.csv"
        self.validation_results_path = self.run_dir / "validation" / "validation_results.csv"
        self.benchmark_results_path = self.run_dir / "benchmarks" / "benchmark_results.csv"
        self.figures_dir = self.run_dir / "figures"
        self.artifacts_manifest_path = self.run_dir / "artifacts_manifest.json"
        self.run_summary_json_path = self.run_dir / "run_summary.json"
        self.run_summary_md_path = self.run_dir / "run_summary.md"

    def initialize_state(self) -> None:
        """Initializes or loads execution state."""
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        cfg_hash = ""
        cfg_path = PROJECT_ROOT / "configs" / "default.json"
        if cfg_path.is_file():
            cfg_hash = compute_file_sha256(cfg_path)

        if self.resume and self.state_file.is_file():
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.state = PipelineRunState.from_dict(data)
                self.state.updated_at = now_iso

                # Integrity verification for checkpoint resumption
                if cfg_hash and self.state.config_hash and self.state.config_hash != cfg_hash:
                    print(f"[INVALIDATE] Config hash changed since checkpoint ({self.state.config_hash[:8]} vs {cfg_hash[:8]}). Invalidating all stages.")
                    for st in self.state.stages.values():
                        st.status = StageStatus.PENDING
                        st.artifacts = []
                elif self.state.dataset_id != self.dataset_id:
                    print(f"[INVALIDATE] Dataset ID mismatch ({self.state.dataset_id} vs {self.dataset_id}). Invalidating all stages.")
                    for st in self.state.stages.values():
                        st.status = StageStatus.PENDING
                        st.artifacts = []
                elif self.state.model != self.model:
                    print(f"[INVALIDATE] Model mismatch ({self.state.model} vs {self.model}). Invalidating all stages.")
                    for st in self.state.stages.values():
                        st.status = StageStatus.PENDING
                        st.artifacts = []
                elif self.state.chunk_size != self.chunk_size:
                    print(f"[INVALIDATE] Chunk size mismatch ({self.state.chunk_size} vs {self.chunk_size}). Invalidating all stages.")
                    for st in self.state.stages.values():
                        st.status = StageStatus.PENDING
                        st.artifacts = []
                else:
                    print(f"[RESUME] Loaded previous state from {self.state_file}")
                return
            except Exception as e:
                print(f"[WARNING] Could not parse existing state ({e}). Creating fresh state.")

        stages = {st: StageRecord(name=st) for st in self.STAGES_ORDER}
        self.state = PipelineRunState(
            run_id=self.run_id,
            created_at=now_iso,
            updated_at=now_iso,
            overall_status=RunStatus.PENDING,
            dataset_id=self.dataset_id,
            dataset_dir=str(self.dataset_dir),
            preprocessed_dir=str(self.preprocessed_dir),
            model=self.model,
            device_id=self.device_id,
            chunk_size=self.chunk_size,
            config_hash=cfg_hash,
            stages=stages,
        )

    def save_state(self) -> None:
        """Atomically persists run state to disk."""
        if self.dry_run or not self.state:
            return
        self.state.updated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        atomic_write_json(self.state_file, self.state.to_dict())

    def log_command(
        self,
        cmd: List[str],
        stage: str,
        exit_code: int,
        duration: float,
        stdout_path: Optional[Path] = None,
        stderr_path: Optional[Path] = None,
    ) -> None:
        """Appends subprocess command metadata to commands.jsonl."""
        if self.dry_run:
            return
        entry = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "stage": stage,
            "command": sanitize_command(cmd),
            "exit_code": exit_code,
            "duration_seconds": duration,
            "stdout_log": str(stdout_path) if stdout_path else None,
            "stderr_log": str(stderr_path) if stderr_path else None,
        }
        self.commands_log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.commands_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def validate_inputs(self) -> Tuple[bool, Optional[str]]:
        """Validates configuration parameters, dataset directories, and path safety."""
        # Path safety & run ID validation
        if not re.match(r"^[a-zA-Z0-9_\-]+$", self.run_id):
            return False, f"Invalid run_id '{self.run_id}': must contain only alphanumeric characters, underscores, and hyphens (no slashes or path traversal)."

        try:
            resolved_run = self.run_dir.resolve()
            resolved_root = self.output_root.resolve()
            if not str(resolved_run).startswith(str(resolved_root)) or resolved_run == resolved_root:
                return False, f"[SECURITY ERROR] Run directory '{self.run_dir}' escapes output root '{self.output_root}'."
        except Exception as e:
            return False, f"[SECURITY ERROR] Path resolution error: {e}"

        if self.run_dir.is_symlink():
            return False, f"[SECURITY ERROR] Run directory '{self.run_dir}' is a symlink. Symlinks are forbidden for safety."

        if self.model not in ("linear", "logistic", "both"):
            return False, f"Invalid model '{self.model}'. Must be one of ['linear', 'logistic', 'both']."

        if self.chunk_size <= 0:
            return False, f"Invalid chunk-size '{self.chunk_size}'. Must be greater than 0."

        if not self.dataset_dir.is_dir():
            msg = (
                f"Dataset directory missing: {self.dataset_dir}\n"
                f"To generate the baseline 10 MB dataset, run:\n"
                f"  python -m data.gen_dataset --config configs/default.json --output-dir datasets/synthetic_10mb"
            )
            return False, msg

        genotypes_bin = self.dataset_dir / "genotypes.bin"
        variants_csv = self.dataset_dir / "variants.csv"
        manifest_json = self.dataset_dir / "dataset_manifest.json"
        if not (genotypes_bin.is_file() and variants_csv.is_file() and manifest_json.is_file()):
            return False, f"Corrupted or incomplete dataset at {self.dataset_dir} (missing genotypes.bin, variants.csv, or manifest)."

        try:
            with open(manifest_json, "r", encoding="utf-8") as f:
                self.dataset_manifest = json.load(f)
            self.dataset_id = self.dataset_manifest.get("dataset_id", "synthetic_10mb")
        except Exception as e:
            return False, f"Corrupted dataset manifest at {manifest_json}: {e}"

        if not self.preprocessed_dir.is_dir():
            msg = (
                f"Preprocessed directory missing: {self.preprocessed_dir}\n"
                f"To preprocess the baseline dataset, run:\n"
                f"  python -m data.preprocess --dataset {self.dataset_dir} --output {self.preprocessed_dir}"
            )
            return False, msg

        covariates_bin = self.preprocessed_dir / "analysis_covariates.bin"
        prep_manifest = self.preprocessed_dir / "preprocessing_manifest.json"
        if not (covariates_bin.is_file() and prep_manifest.is_file()):
            return False, f"Corrupted preprocessed directory at {self.preprocessed_dir} (missing covariates or manifest)."

        try:
            with open(prep_manifest, "r", encoding="utf-8") as f:
                self.preprocessing_manifest = json.load(f)
        except Exception as e:
            return False, f"Corrupted preprocessing manifest at {prep_manifest}: {e}"

        return True, None

    def run_dry_plan(self) -> int:
        """Executes preflight validation and prints execution plan without CUDA invocation."""
        valid, err = self.validate_inputs()
        if not valid:
            print(f"[DRY RUN ERROR] {err}", file=sys.stderr)
            return 1

        tc = check_toolchain()
        bins = check_compiled_binaries(self.candidate_bin_dirs)

        # Estimate disk space
        n_samples = self.dataset_manifest.get("sample_count", 2048)
        n_variants = self.dataset_manifest.get("variant_count", 1221)
        est_mb = 15.0
        if self.model in ("linear", "both"):
            est_mb += 5.0
        if self.model in ("logistic", "both"):
            est_mb += 5.0
        if self.with_privacy:
            est_mb += 12.0
        if self.with_plots:
            est_mb += 10.0

        total_bytes, used_bytes, free_bytes = shutil.disk_usage(self.output_root.parent)
        free_gb = free_bytes / (1024 ** 3)

        print("=================================================================")
        print(" Unified GWAS Pipeline - Execution Plan (Dry Run)")
        print("=================================================================")
        print(f"Run ID:             {self.run_id}")
        print(f"Target Dataset:     {self.dataset_dir} (ID: {self.dataset_id}, N={n_samples}, M={n_variants})")
        print(f"Preprocessed:       {self.preprocessed_dir}")
        print(f"Statistical Model:  {self.model.upper()}")
        print(f"CUDA Device ID:     {self.device_id}")
        print(f"Variant Chunk Size: {self.chunk_size} variants")
        print(f"Output Directory:   {self.run_dir}")
        print(f"Disk Space:         Est. ~{est_mb:.1f} MB required (Available: {free_gb:.2f} GB)")
        print(f"GPU Hardware:       {tc['gpu_name'] if tc['gpu_detected'] else 'None detected (Development Laptop Mode)'}")
        print("CUDA Binaries:")
        for name in ["linear_gwas", "logistic_gwas", "device_check", "staging_smoke"]:
            bp = bins.get(name)
            print(f"  {name:<18} {str(bp) if bp else 'NOT FOUND (Pending CMake build)'}")

        print("Workflow Options:")
        print(f"  Privacy Workflow:  {'ENABLED (--with-privacy)' if self.with_privacy else 'DISABLED'}")
        print(f"  Benchmarking:      {'ENABLED (--with-benchmarks)' if self.with_benchmarks else 'DISABLED'}")
        print(f"  Visualizations:    {'ENABLED (--with-plots)' if self.with_plots else 'DISABLED'}")

        print("\nStage Dependency Plan:")
        print("-" * 65)
        for i, stage_name in enumerate(self.STAGES_ORDER, 1):
            if stage_name == "LINEAR_GWAS" and self.model == "logistic":
                status_desc = "SKIPPED (Model is logistic)"
            elif stage_name == "LOGISTIC_GWAS" and self.model == "linear":
                status_desc = "SKIPPED (Model is linear)"
            elif stage_name == "PRIVACY_WORKFLOW" and not self.with_privacy:
                status_desc = "SKIPPED (Opt-in via --with-privacy)"
            elif stage_name == "BENCHMARKS" and not self.with_benchmarks:
                status_desc = "SKIPPED (Opt-in via --with-benchmarks)"
            elif stage_name in ("STATISTICAL_PLOTS", "PERFORMANCE_PLOTS") and not self.with_plots:
                status_desc = "SKIPPED (Opt-in via --with-plots)"
            else:
                status_desc = "SCHEDULED"
            print(f"[{i:02d}] {stage_name:<26} {status_desc}")

        print("=================================================================")
        print("[DRY RUN COMPLETE] Preflight validation passed successfully.")
        print(" Preflight Configuration & Staged Paths: [PASSED]")
        if not tc["gpu_detected"]:
            print(" Target Workstation Hardware Execution: [BLOCKED (Laptop Mode)]")
            print(" Notice: CUDA compilation and GPU kernel execution were NOT attempted.")
            print(" Real execution is deferred to the NVIDIA workstation environment.")
        else:
            print(" Target Workstation Hardware Execution: [READY FOR HARDWARE RUN]")
        print(" No CUDA kernels executed. No simulated or mock data written.")
        print("=================================================================")
        return 0

    def _verify_gwas_csv_integrity(self, csv_path: Path, expected_rows: Optional[int]) -> bool:
        """Verifies GWAS output CSV exists, is non-empty, has canonical headers, and matching row count."""
        if not csv_path.is_file() or csv_path.stat().st_size == 0:
            return False
        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                header = [h.strip() for h in f.readline().strip().split(",")]
                required_cols = ["variant_id", "chromosome", "position", "beta", "standard_error", "p_value", "status"]
                for col in required_cols:
                    if col not in header:
                        return False
                count = sum(1 for line in f if line.strip())
                if expected_rows is not None and count != expected_rows:
                    return False
                return True
        except Exception:
            return False

    def _invalidate_downstream_stages(self, failed_stage: str) -> None:
        """Invalidates all downstream stages when an upstream checkpoint is broken."""
        try:
            idx = self.STAGES_ORDER.index(failed_stage)
            for downstream in self.STAGES_ORDER[idx + 1:]:
                st = self.state.stages.get(downstream)
                if st and st.status == StageStatus.PASSED:
                    print(f"[INVALIDATE] Downstream stage {downstream} invalidated due to upstream {failed_stage}.")
                    st.status = StageStatus.PENDING
                    st.artifacts = []
        except Exception:
            pass

    def safe_clean_run_dir(self) -> Tuple[bool, Optional[str]]:
        """
        Safely clears disposable artifacts from a verified existing run directory.
        Strictly forbids broad recursive deletion (rm -rf / shutil.rmtree) on arbitrary directories.
        """
        if not self.run_dir.exists():
            return True, None

        if self.run_dir.is_symlink():
            return False, f"Refusing to overwrite symlink at '{self.run_dir}'."

        try:
            resolved_run = self.run_dir.resolve()
            resolved_root = self.output_root.resolve()
            if not str(resolved_run).startswith(str(resolved_root)) or resolved_run == resolved_root:
                return False, f"Refusing to clean directory outside output root: '{self.run_dir}'."
        except Exception as e:
            return False, f"Path resolution error for '{self.run_dir}': {e}"

        state_marker = self.run_dir / "run_state.json"
        if not state_marker.is_file():
            return False, (
                f"Refusing to overwrite '{self.run_dir}': missing 'run_state.json'. "
                f"Directory does not appear to be a prior GWAS run directory. "
                f"Please specify a different --run-id or clean the directory manually."
            )

        known_subdirs = ["logs", "linear", "logistic", "validation", "privacy", "benchmarks", "figures"]
        for s in known_subdirs:
            sub_p = self.run_dir / s
            if sub_p.is_dir() and not sub_p.is_symlink():
                for item in list(sub_p.iterdir()):
                    try:
                        if item.is_file() or item.is_symlink():
                            item.unlink()
                        elif item.is_dir():
                            shutil.rmtree(item, ignore_errors=True)
                    except Exception:
                        pass

        known_files = [
            "run_state.json",
            "commands.jsonl",
            "config_snapshot.json",
            "environment.json",
            "artifacts_manifest.json",
            "run_summary.json",
            "run_summary.md",
        ]
        for f in known_files:
            file_p = self.run_dir / f
            if file_p.is_file():
                try:
                    file_p.unlink()
                except Exception:
                    pass

        return True, None

    def execute_subprocess(
        self,
        cmd: List[str],
        stage_name: str,
        stdout_file: Path,
        stderr_file: Path,
    ) -> int:
        """Executes a subprocess safely with argument arrays and logging."""
        stdout_file.parent.mkdir(parents=True, exist_ok=True)
        stderr_file.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            with open(stdout_file, "w", encoding="utf-8") as out_f, open(
                stderr_file, "w", encoding="utf-8"
            ) as err_f:
                proc = subprocess.run(
                    cmd,
                    stdout=out_f,
                    stderr=err_f,
                    cwd=str(PROJECT_ROOT),
                    text=True,
                )
                rc = proc.returncode
        except Exception as e:
            with open(stderr_file, "a", encoding="utf-8") as err_f:
                err_f.write(f"\nExecution exception: {e}\n")
            rc = 1

        elapsed = time.time() - t0
        self.log_command(cmd, stage_name, rc, elapsed, stdout_file, stderr_file)
        return rc

    def execute_full(self) -> int:
        """Main execution workflow orchestrator."""
        # Safety gate: require explicit confirmation before GPU execution
        if not self.confirm_gpu_run:
            print("=================================================================")
            print(" Execution Halt: Missing GPU Confirmation")
            print("=================================================================")
            print("[ERROR] Full pipeline execution requires explicit confirmation flag:")
            print("  python run_all.py full --confirm-gpu-run")
            print("\nTo inspect the execution plan without running GPU computation, run:")
            print("  python run_all.py full --dry-run")
            print("=================================================================")
            return 1

        valid, err = self.validate_inputs()
        if not valid:
            print(f"[PIPELINE ERROR] {err}", file=sys.stderr)
            return 1

        # Check existing run directory and overwrite policy
        if self.run_dir.exists() and not self.resume:
            if not self.overwrite:
                print(
                    f"[ERROR] Run directory already exists: {self.run_dir}\n"
                    f"Use --resume to resume an interrupted run or --overwrite to replace it.",
                    file=sys.stderr,
                )
                return 1
            else:
                ok, err = self.safe_clean_run_dir()
                if not ok:
                    print(f"[SECURITY ERROR] {err}", file=sys.stderr)
                    return 1

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "linear").mkdir(exist_ok=True)
        (self.run_dir / "logistic").mkdir(exist_ok=True)
        (self.run_dir / "validation").mkdir(exist_ok=True)
        (self.run_dir / "figures").mkdir(exist_ok=True)

        self.initialize_state()
        assert self.state is not None
        self.state.overall_status = RunStatus.RUNNING
        self.save_state()

        # Save config and environment snapshots
        cfg_info = check_config()
        if cfg_info.get("passed"):
            atomic_write_json(self.run_dir / "config_snapshot.json", cfg_info.get("data", {}))

        tc = check_toolchain()
        env_snapshot = {
            "platform": platform.platform(),
            "python": sys.version,
            "toolchain": tc,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        atomic_write_json(self.run_dir / "environment.json", env_snapshot)

        print("=================================================================")
        print(" Unified Privacy-Aware GPU GWAS Pipeline - Execution")
        print("=================================================================")
        print(f"Run ID:     {self.run_id}")
        print(f"Dataset:    {self.dataset_dir} (N={self.dataset_manifest.get('sample_count')}, M={self.dataset_manifest.get('variant_count')})")
        print(f"Model:      {self.model.upper()}")
        print(f"Output:     {self.run_dir}")
        print("=================================================================\n")

        # Sequentially process stages
        overall_ok = True
        for stage_name in self.STAGES_ORDER:
            res = self.process_stage(stage_name, tc)
            if not res:
                overall_ok = False
                break

        # Generate final summary
        self.generate_final_manifest_and_summaries(overall_ok)
        self.save_state()

        print("\n=================================================================")
        print(f" Pipeline Run Execution Finished: {self.state.overall_status.value}")
        print(f" Run artifacts directory: {self.run_dir}")
        print("=================================================================\n")
        return 0 if self.state.overall_status == RunStatus.COMPLETE else 1

    def should_skip_stage(self, stage_name: str) -> Tuple[bool, str]:
        """Determines if a stage should be skipped based on model or opt-in flags."""
        if stage_name == "LINEAR_GWAS" and self.model == "logistic":
            return True, "Model is logistic"
        if stage_name == "LOGISTIC_GWAS" and self.model == "linear":
            return True, "Model is linear"
        if stage_name == "PRIVACY_WORKFLOW" and not self.with_privacy:
            return True, "Opt-in via --with-privacy not selected"
        if stage_name == "BENCHMARKS" and not self.with_benchmarks:
            return True, "Opt-in via --with-benchmarks not selected"
        if stage_name in ("STATISTICAL_PLOTS", "PERFORMANCE_PLOTS") and not self.with_plots:
            return True, "Opt-in via --with-plots not selected"
        return False, ""

    def process_stage(self, stage_name: str, tc: Dict[str, Any]) -> bool:
        """Dispatches and tracks an individual pipeline stage."""
        stage = self.state.stages[stage_name]

        # Check if stage was previously PASSED when resuming
        if self.resume and stage.status == StageStatus.PASSED:
            # Verify artifacts still exist on disk, are non-empty, and meet deep schema & count checks
            all_art_ok = True
            for art in stage.artifacts:
                art_p = self.run_dir / art
                # Path traversal check
                try:
                    art_resolved = art_p.resolve()
                    if not str(art_resolved).startswith(str(self.run_dir.resolve())):
                        all_art_ok = False
                        break
                except Exception:
                    all_art_ok = False
                    break

                if not art_p.is_file() or art_p.stat().st_size == 0:
                    all_art_ok = False
                    break

            # Deep verification per stage
            if all_art_ok:
                retained_m = self.preprocessing_manifest.get("retained_variant_count")
                if stage_name == "LINEAR_GWAS":
                    if not self._verify_gwas_csv_integrity(self.linear_results_path, retained_m):
                        all_art_ok = False
                elif stage_name == "LOGISTIC_GWAS":
                    if not self._verify_gwas_csv_integrity(self.logistic_results_path, retained_m):
                        all_art_ok = False
                elif stage_name == "NUMERICAL_CONCORDANCE":
                    if not self.validation_results_path.is_file() or self.validation_results_path.stat().st_size == 0:
                        all_art_ok = False

            if all_art_ok:
                print(f"[REUSE] Stage {stage_name:<24} [ PASSED ] (Verified from previous checkpoint)")
                return True
            else:
                print(f"[INVALIDATE] Checkpoint for {stage_name} has invalid/empty/corrupted artifacts. Re-running.")
                stage.status = StageStatus.PENDING
                stage.artifacts = []
                self._invalidate_downstream_stages(stage_name)

        # Check skip conditions
        skip, reason = self.should_skip_stage(stage_name)
        if skip:
            stage.status = StageStatus.SKIPPED
            stage.error = reason
            self.save_state()
            print(f"[STAGE] {stage_name:<24} [ SKIPPED ] ({reason})")
            return True

        # Begin stage execution
        stage.status = StageStatus.RUNNING
        stage.start_time = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.save_state()

        t0 = time.time()
        success = False
        error_msg = None

        try:
            if stage_name == "ENVIRONMENT_CHECK":
                success, error_msg = self.run_stage_env_check()
            elif stage_name == "DATASET_VERIFICATION":
                success, error_msg = self.run_stage_dataset_check()
            elif stage_name == "PREPROCESSING_QC":
                success, error_msg = self.run_stage_preprocessing_qc()
            elif stage_name == "CUDA_TOOLCHAIN":
                success, error_msg = self.run_stage_cuda_toolchain(tc)
            elif stage_name == "CUDA_DIAGNOSTICS":
                success, error_msg = self.run_stage_cuda_diagnostics(tc)
            elif stage_name == "LINEAR_GWAS":
                success, error_msg = self.run_stage_linear_gwas(tc)
            elif stage_name == "LOGISTIC_GWAS":
                success, error_msg = self.run_stage_logistic_gwas(tc)
            elif stage_name == "NUMERICAL_CONCORDANCE":
                success, error_msg = self.run_stage_numerical_concordance()
            elif stage_name == "PRIVACY_WORKFLOW":
                success, error_msg = self.run_stage_privacy_workflow()
            elif stage_name == "BENCHMARKS":
                success, error_msg = self.run_stage_benchmarks()
            elif stage_name == "STATISTICAL_PLOTS":
                success, error_msg = self.run_stage_statistical_plots()
            elif stage_name == "PERFORMANCE_PLOTS":
                success, error_msg = self.run_stage_performance_plots()
            elif stage_name == "FINAL_SUMMARY":
                success = True
            else:
                error_msg = f"Unknown stage name {stage_name}"
                success = False

        except Exception as exc:
            success = False
            error_msg = str(exc)

        elapsed = time.time() - t0
        stage.duration_seconds = elapsed
        stage.end_time = datetime.datetime.now(datetime.timezone.utc).isoformat()

        if success:
            stage.status = StageStatus.PASSED
            stage.error = None
            print(f"[STAGE] {stage_name:<24} [  PASS  ] ({elapsed:.2f}s)")
            self.save_state()
            return True
        else:
            # Check if failure was due to missing hardware/binaries (BLOCKED) vs logic error (FAILED)
            is_blocked = "BLOCKED" in (error_msg or "") or "hardware" in (error_msg or "").lower()
            stage.status = StageStatus.BLOCKED if is_blocked else StageStatus.FAILED
            stage.error = error_msg
            status_str = "BLOCKED" if is_blocked else " FAIL "
            print(f"[STAGE] {stage_name:<24} [ {status_str} ] ({elapsed:.2f}s) - {error_msg}")

            # Mark dependent downstream stages as BLOCKED
            idx = self.STAGES_ORDER.index(stage_name)
            for downstream in self.STAGES_ORDER[idx + 1 : -1]:  # Exclude FINAL_SUMMARY
                self.state.stages[downstream].status = StageStatus.BLOCKED
                self.state.stages[downstream].error = f"Blocked by failure in {stage_name}"

            self.save_state()
            return False

    def run_stage_env_check(self) -> Tuple[bool, Optional[str]]:
        py_info = check_python_version()
        if not py_info["passed"]:
            return False, f"Incompatible Python version: {py_info['version_str']}"
        mod_info = check_python_modules()
        if not mod_info["passed"]:
            return False, "Missing required Python dependencies"
        self.state.stages["ENVIRONMENT_CHECK"].artifacts = ["environment.json", "config_snapshot.json"]
        return True, None

    def run_stage_dataset_check(self) -> Tuple[bool, Optional[str]]:
        manifest_p = self.dataset_dir / "dataset_manifest.json"
        if not manifest_p.is_file():
            return False, "Dataset manifest missing"
        try:
            art_str = str(manifest_p.relative_to(PROJECT_ROOT))
        except ValueError:
            art_str = str(manifest_p)
        self.state.stages["DATASET_VERIFICATION"].artifacts = [art_str]
        return True, None

    def run_stage_preprocessing_qc(self) -> Tuple[bool, Optional[str]]:
        cov_p = self.preprocessed_dir / "analysis_covariates.bin"
        if not cov_p.is_file() or cov_p.stat().st_size == 0:
            return False, "Preprocessed analysis covariates missing or empty"
        try:
            art_str = str(cov_p.relative_to(PROJECT_ROOT))
        except ValueError:
            art_str = str(cov_p)
        self.state.stages["PREPROCESSING_QC"].artifacts = [art_str]
        return True, None

    def run_stage_cuda_toolchain(self, tc: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        if not tc["gpu_detected"]:
            return False, "BLOCKED: No NVIDIA GPU detected on this host (Development Laptop Mode)"
        if not tc["nvcc"]:
            return False, "BLOCKED: CUDA compiler nvcc not found in PATH"
        return True, None

    def run_stage_cuda_diagnostics(self, tc: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        dev_check = find_executable("device_check", self.candidate_bin_dirs)
        if not dev_check:
            return False, "BLOCKED: Diagnostic binary 'device_check' not compiled"
        out_log = self.logs_dir / "device_check.stdout.log"
        err_log = self.logs_dir / "device_check.stderr.log"
        rc = self.execute_subprocess([str(dev_check)], "CUDA_DIAGNOSTICS", out_log, err_log)
        if rc != 0:
            return False, f"device_check failed with exit code {rc}"
        return True, None

    def run_stage_linear_gwas(self, tc: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        lin_bin = find_executable("linear_gwas", self.candidate_bin_dirs)
        if not lin_bin:
            return False, "BLOCKED: Native CUDA binary 'linear_gwas' not found"

        cmd = [
            str(lin_bin),
            "--dataset", str(self.dataset_dir),
            "--preprocessed", str(self.preprocessed_dir),
            "--output", str(self.linear_results_path),
            "--chunk-size", str(self.chunk_size),
            "--device", str(self.device_id),
        ]
        if self.max_variants > 0:
            cmd.extend(["--max-variants", str(self.max_variants)])

        out_log = self.logs_dir / "linear_gwas.stdout.log"
        err_log = self.logs_dir / "linear_gwas.stderr.log"
        rc = self.execute_subprocess(cmd, "LINEAR_GWAS", out_log, err_log)
        self.state.stages["LINEAR_GWAS"].command = cmd
        self.state.stages["LINEAR_GWAS"].exit_code = rc

        if rc != 0:
            return False, f"linear_gwas exited with code {rc}. See {err_log}"
        if not self.linear_results_path.is_file() or self.linear_results_path.stat().st_size == 0:
            return False, "linear_gwas did not produce output CSV file"

        self.state.stages["LINEAR_GWAS"].artifacts = [str(self.linear_results_path.relative_to(self.run_dir))]
        return True, None

    def run_stage_logistic_gwas(self, tc: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        log_bin = find_executable("logistic_gwas", self.candidate_bin_dirs)
        if not log_bin:
            return False, "BLOCKED: Native CUDA binary 'logistic_gwas' not found"

        cmd = [
            str(log_bin),
            "--dataset", str(self.dataset_dir),
            "--preprocessed", str(self.preprocessed_dir),
            "--output", str(self.logistic_results_path),
            "--chunk-size", str(self.chunk_size),
            "--device", str(self.device_id),
        ]
        if self.max_variants > 0:
            cmd.extend(["--max-variants", str(self.max_variants)])

        out_log = self.logs_dir / "logistic_gwas.stdout.log"
        err_log = self.logs_dir / "logistic_gwas.stderr.log"
        rc = self.execute_subprocess(cmd, "LOGISTIC_GWAS", out_log, err_log)
        self.state.stages["LOGISTIC_GWAS"].command = cmd
        self.state.stages["LOGISTIC_GWAS"].exit_code = rc

        if rc != 0:
            return False, f"logistic_gwas exited with code {rc}. See {err_log}"
        if not self.logistic_results_path.is_file() or self.logistic_results_path.stat().st_size == 0:
            return False, "logistic_gwas did not produce output CSV file"

        self.state.stages["LOGISTIC_GWAS"].artifacts = [str(self.logistic_results_path.relative_to(self.run_dir))]
        return True, None

    def run_stage_numerical_concordance(self) -> Tuple[bool, Optional[str]]:
        from validation.gpu_concordance import run_concordance_validation

        lin_p = self.linear_results_path if self.model in ("linear", "both") else None
        log_p = self.logistic_results_path if self.model in ("logistic", "both") else None

        if lin_p and not lin_p.is_file():
            return False, f"Linear GWAS results missing at {lin_p}"
        if log_p and not log_p.is_file():
            return False, f"Logistic GWAS results missing at {log_p}"

        val_csv = self.validation_results_path
        concordance_ok = run_concordance_validation(
            dataset_dir=self.dataset_dir,
            preprocessed_dir=self.preprocessed_dir,
            linear_results_path=lin_p,
            logistic_results_path=log_p,
            output_csv_path=val_csv,
            num_noncausal=10,
            seed=42,
        )

        if not concordance_ok:
            self.state.overall_status = RunStatus.NUMERIC_VALIDATION_FAILED
            return False, "Independent numerical concordance validation FAILED against statsmodels reference"

        self.state.stages["NUMERICAL_CONCORDANCE"].artifacts = [str(val_csv.relative_to(self.run_dir))]
        return True, None

    def run_stage_privacy_workflow(self) -> Tuple[bool, Optional[str]]:
        from privacy.crypto_engine import load_key_from_env, validate_key
        from privacy.workflow import create_package, execute_workflow, export_result

        key_hex = os.environ.get("GWAS_AES_KEY_HEX")
        if not key_hex:
            return (
                False,
                "Missing AES encryption key. Export 32-character hexadecimal key to GWAS_AES_KEY_HEX environment variable."
            )
        try:
            clean_key = key_hex.strip()
            if len(clean_key) != 32:
                if len(clean_key) == 64:
                    return False, "Strict security policy: only 128-bit (16-byte) AES keys are permitted; 256-bit keys rejected."
                return False, f"Invalid key length: got {len(clean_key)} hex chars, expected exactly 32 hex chars (128 bits)"
            key_bytes = bytes.fromhex(clean_key)
            if len(key_bytes) != 16:
                return False, f"Key decoded to {len(key_bytes)} bytes, expected exactly 16 bytes (128 bits)"
        except ValueError:
            return False, "Invalid hexadecimal key: contains non-hex characters"

        pkg_dir = self.run_dir / "privacy" / "package"
        res_dir = self.run_dir / "privacy" / "results"
        pkg_dir.mkdir(parents=True, exist_ok=True)
        res_dir.mkdir(parents=True, exist_ok=True)

        create_package(
            dataset_dir=self.dataset_dir,
            preprocessed_dir=self.preprocessed_dir,
            package_dir=pkg_dir,
            key=key_bytes,
            dataset_id=self.dataset_id,
            overwrite=True,
        )

        workflow_res = execute_workflow(
            package_dir=pkg_dir,
            output_dir=res_dir,
            key=key_bytes,
            model=self.model,
            device_id=self.device_id,
            chunk_size=self.chunk_size,
            candidate_bin_dirs=self.candidate_bin_dirs,
            overwrite=True,
        )

        if workflow_res.get("workflow_status") != "COMPLETED":
            return False, f"Privacy workflow did not complete successfully: {workflow_res.get('workflow_status')}"

        self.state.stages["PRIVACY_WORKFLOW"].artifacts = [
            str(res_dir.relative_to(self.run_dir))
        ]
        return True, None

    def run_stage_benchmarks(self) -> Tuple[bool, Optional[str]]:
        # Hard gate: numerical concordance must be passed
        nc_stage = self.state.stages.get("NUMERICAL_CONCORDANCE")
        if not nc_stage or nc_stage.status != StageStatus.PASSED:
            return False, "Benchmark stage blocked: independent numerical concordance must PASS first"

        from benchmarks.benchmark_runner import execute_benchmark_suite

        bench_out = self.benchmark_results_path
        bench_out.parent.mkdir(parents=True, exist_ok=True)
        records = execute_benchmark_suite(
            dataset_dir=self.dataset_dir,
            preprocessed_dir=self.preprocessed_dir,
            model=self.model,
            device_id=self.device_id,
            chunk_size=self.chunk_size,
            warmup_runs=self.warmup_runs,
            repetitions=self.repetitions,
            output_path=bench_out,
            metrics_dir=self.run_dir / "benchmarks" / "metrics",
            max_variants=self.max_variants,
            run_label=self.run_id,
            validate_numerical=False,  # Already independently validated
        )
        self.state.stages["BENCHMARKS"].artifacts = [str(bench_out.relative_to(self.run_dir))]
        return True, None

    def run_stage_statistical_plots(self) -> Tuple[bool, Optional[str]]:
        # Hard gate: numerical concordance must be passed
        nc_stage = self.state.stages.get("NUMERICAL_CONCORDANCE")
        if not nc_stage or nc_stage.status != StageStatus.PASSED:
            return False, "Statistical plots blocked: independent numerical concordance must PASS first"

        from visualizations.generate_plots import generate_visualization_suite

        lin_p = self.linear_results_path if self.model in ("linear", "both") else None
        log_p = self.logistic_results_path if self.model in ("logistic", "both") else None

        res = generate_visualization_suite(
            output_dir=self.figures_dir,
            linear_results_path=lin_p,
            logistic_results_path=log_p,
            dataset_dir=self.dataset_dir,
            tier="10mb",
            overwrite=True,
        )
        self.state.stages["STATISTICAL_PLOTS"].artifacts = [
            str(self.figures_dir.relative_to(self.run_dir))
        ]
        return True, None

    def run_stage_performance_plots(self) -> Tuple[bool, Optional[str]]:
        from visualizations.performance_cli import generate_performance_suite

        bench_csv = self.benchmark_results_path if self.benchmark_results_path.is_file() else None
        perf_dir = self.figures_dir / "performance"
        perf_dir.mkdir(parents=True, exist_ok=True)

        res = generate_performance_suite(
            output_dir=perf_dir,
            benchmark_csv=bench_csv,
            overwrite=True,
        )
        self.state.stages["PERFORMANCE_PLOTS"].artifacts = [
            str(perf_dir.relative_to(self.run_dir))
        ]
        return True, None

    def generate_final_manifest_and_summaries(self, overall_ok: bool) -> None:
        """Generates artifacts_manifest.json, run_summary.json, and run_summary.md."""
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        tc = check_toolchain()

        # Gather generated artifacts
        artifact_list = []
        for stage_name, st in self.state.stages.items():
            for art in st.artifacts:
                art_path = self.run_dir / art
                if art_path.is_file():
                    try:
                        p_str = str(art_path.relative_to(self.run_dir))
                    except ValueError:
                        p_str = str(art_path)
                    artifact_list.append({
                        "path": p_str,
                        "size_bytes": art_path.stat().st_size,
                        "sha256": compute_file_sha256(art_path),
                        "stage": stage_name,
                    })
                elif art_path.is_dir():
                    for item in art_path.rglob("*"):
                        if item.is_file():
                            try:
                                p_str = str(item.relative_to(self.run_dir))
                            except ValueError:
                                p_str = str(item)
                            artifact_list.append({
                                "path": p_str,
                                "size_bytes": item.stat().st_size,
                                "sha256": compute_file_sha256(item),
                                "stage": stage_name,
                            })

        # Collect source hashes for provenance
        source_hashes = {}
        for src in ["cuda/linear_gwas.cu", "cuda/logistic_gwas.cu", "run_all.py"]:
            sp = PROJECT_ROOT / src
            if sp.is_file():
                source_hashes[src] = compute_file_sha256(sp)

        # Dataset manifest sha256
        dataset_manifest_p = self.dataset_dir / "dataset_manifest.json"
        ds_manifest_sha = compute_file_sha256(dataset_manifest_p) if dataset_manifest_p.is_file() else None

        # Determine overall completion classification
        passed_stages = [k for k, v in self.state.stages.items() if v.status == StageStatus.PASSED]
        failed_stages = [k for k, v in self.state.stages.items() if v.status == StageStatus.FAILED]
        blocked_stages = [k for k, v in self.state.stages.items() if v.status == StageStatus.BLOCKED]
        skipped_stages = [k for k, v in self.state.stages.items() if v.status == StageStatus.SKIPPED]

        if failed_stages or self.state.overall_status == RunStatus.NUMERIC_VALIDATION_FAILED:
            overall_status = RunStatus.FAILED
        elif blocked_stages:
            overall_status = RunStatus.BLOCKED
        elif overall_ok and len(passed_stages) + len(skipped_stages) == len(self.state.stages):
            overall_status = RunStatus.COMPLETE
        else:
            overall_status = RunStatus.PARTIALLY_COMPLETE

        self.state.overall_status = overall_status

        # Artifacts Manifest
        manifest = {
            "project": "Privacy-Aware GPU-Based GWAS Prototype",
            "pipeline_version": "0.1.0-phase1",
            "run_id": self.run_id,
            "timestamp": now_iso,
            "dataset_id": self.dataset_id,
            "dataset_manifest_sha256": ds_manifest_sha,
            "config_hash": self.state.config_hash,
            "model": self.model,
            "toolchain": {
                "python": sys.version.split()[0],
                "cmake": tc.get("cmake"),
                "gcc": tc.get("gcc"),
                "nvcc": tc.get("nvcc"),
                "gpu_detected": tc.get("gpu_detected"),
                "gpu_name": tc.get("gpu_name"),
            },
            "overall_status": overall_status.value,
            "artifacts": artifact_list,
            "source_hashes": source_hashes,
            "skipped_or_pending_stages": skipped_stages + blocked_stages,
        }
        atomic_write_json(self.artifacts_manifest_path, manifest)

        # Count plotted figures
        fig_count = 0
        if self.figures_dir.is_dir():
            fig_count = sum(1 for p in self.figures_dir.rglob("*.png"))

        # Benchmark GPU compute time accounting
        total_gpu_kernel_ms: Optional[float] = None
        if self.benchmark_results_path.is_file():
            try:
                import pandas as pd
                b_df = pd.read_csv(self.benchmark_results_path)
                if "kernel_ms" in b_df.columns:
                    total_gpu_kernel_ms = float(b_df["kernel_ms"].sum())
            except Exception:
                pass

        # Run Summary JSON
        summary = {
            "run_id": self.run_id,
            "dataset_tier": "10mb",
            "sample_count": self.dataset_manifest.get("sample_count", 2048),
            "original_variants": self.dataset_manifest.get("variant_count", 1221),
            "retained_variants": self.preprocessing_manifest.get("retained_variants", 1221),
            "covariate_count": self.preprocessing_manifest.get("covariate_count", 3),
            "linear_gwas_completed": self.state.stages["LINEAR_GWAS"].status == StageStatus.PASSED,
            "logistic_gwas_completed": self.state.stages["LOGISTIC_GWAS"].status == StageStatus.PASSED,
            "numerical_validation_status": self.state.stages["NUMERICAL_CONCORDANCE"].status.value,
            "encryption_workflow_status": self.state.stages["PRIVACY_WORKFLOW"].status.value,
            "benchmark_status": self.state.stages["BENCHMARKS"].status.value,
            "plotted_figures_count": fig_count,
            "total_measured_gpu_kernel_time_ms": total_gpu_kernel_ms,
            "known_failures": [f"{k}: {v.error}" for k, v in self.state.stages.items() if v.error],
            "missing_validations": blocked_stages,
            "overall_completion": overall_status.value,
        }
        atomic_write_json(self.run_summary_json_path, summary)

        # Run Summary Markdown
        md_lines = [
            f"# Pipeline Run Summary: `{self.run_id}`",
            "",
            f"- **Execution Timestamp:** {now_iso}",
            f"- **Overall Completion Status:** **{overall_status.value}**",
            f"- **Statistical Model:** {self.model.upper()}",
            f"- **Target Dataset Tier:** 10 MB baseline (N={summary['sample_count']}, M={summary['retained_variants']})",
            f"- **CUDA Device:** {self.device_id}",
            f"- **Variant Chunk Size:** {self.chunk_size}",
            "",
            "## Stage Summary",
            "",
            "| Stage | Status | Duration (s) | Artifacts |",
            "| :--- | :---: | :---: | :--- |",
        ]
        for s_name, st in self.state.stages.items():
            dur_str = f"{st.duration_seconds:.2f}"
            art_str = f"{len(st.artifacts)} items" if st.artifacts else "-"
            md_lines.append(f"| `{s_name}` | `{st.status.value}` | {dur_str} | {art_str} |")

        try:
            manifest_display_path = str(self.artifacts_manifest_path.relative_to(PROJECT_ROOT))
        except ValueError:
            manifest_display_path = str(self.artifacts_manifest_path)

        md_lines.extend([
            "",
            "## Key Scientific Verification Gates",
            "",
            f"- **Linear GWAS Output:** {'Verified' if summary['linear_gwas_completed'] else 'Pending / Skipped'}",
            f"- **Logistic GWAS Output:** {'Verified' if summary['logistic_gwas_completed'] else 'Pending / Skipped'}",
            f"- **Numerical Concordance:** `{summary['numerical_validation_status']}`",
            f"- **Privacy-Preserving Workflow:** `{summary['encryption_workflow_status']}`",
            f"- **Benchmark Measurements:** `{summary['benchmark_status']}`",
            f"- **Visualizations Generated:** {fig_count} publication figures",
            "",
            f"Artifacts manifest committed at: `{manifest_display_path}`",
            "",
        ])
        with open(self.run_summary_md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))


def cmd_full(args: argparse.Namespace) -> int:
    orchestrator = MasterPipelineOrchestrator(args)
    if args.dry_run:
        return orchestrator.run_dry_plan()
    else:
        return orchestrator.execute_full()


# ==============================================================================
# CLI Parser Definition & Entrypoint
# ==============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Privacy-Aware GPU-Based GWAS Research Prototype - Master Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # doctor
    subparsers.add_parser(
        "doctor",
        help="Inspect system toolchain, Python environment, GPU capabilities, and CUDA binaries.",
    )

    # smoke
    subparsers.add_parser(
        "smoke",
        help="Run foundational validation checks and pytest test suite.",
    )

    # status
    status_parser = subparsers.add_parser(
        "status",
        help="Inspect execution state of past or active pipeline runs in results/runs/.",
    )
    status_parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "results" / "runs",
        help="Root directory for pipeline runs [default: results/runs].",
    )
    status_parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional specific Run ID to display detailed stage breakdown.",
    )

    # full
    full_parser = subparsers.add_parser(
        "full",
        help="Execute master end-to-end GWAS scientific pipeline.",
    )
    full_parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "synthetic_10mb",
        help="Path to raw dataset directory [default: datasets/synthetic_10mb].",
    )
    full_parser.add_argument(
        "--preprocessed",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "synthetic_10mb_preprocessed",
        help="Path to preprocessed dataset directory [default: datasets/synthetic_10mb_preprocessed].",
    )
    full_parser.add_argument(
        "--model",
        type=str,
        choices=["linear", "logistic", "both"],
        default="both",
        help="Statistical model to run [default: both].",
    )
    full_parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device index [default: 0].",
    )
    full_parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Streaming chunk size in variants [default: 512].",
    )
    full_parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "results" / "runs",
        help="Root directory for output runs [default: results/runs].",
    )
    full_parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Explicit unique run identifier [default: auto-generated].",
    )
    full_parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted pipeline run from existing run_state.json.",
    )
    full_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration, paths, datasets, and binaries without launching CUDA kernels.",
    )
    full_parser.add_argument(
        "--confirm-gpu-run",
        action="store_true",
        help="Explicit confirmation required to launch native GPU computations.",
    )
    full_parser.add_argument(
        "--with-privacy",
        action="store_true",
        help="Execute privacy-aware encrypted container workflow via privacy.workflow.",
    )
    full_parser.add_argument(
        "--with-benchmarks",
        action="store_true",
        help="Execute benchmark measurements (strictly gated behind numerical concordance).",
    )
    full_parser.add_argument(
        "--with-plots",
        action="store_true",
        help="Generate publication-grade Manhattan, Q-Q, and scaling figures.",
    )
    full_parser.add_argument(
        "--warmup-runs",
        type=int,
        default=1,
        help="Number of warmup iterations for benchmarks [default: 1].",
    )
    full_parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
        help="Number of benchmark repetitions [default: 3].",
    )
    full_parser.add_argument(
        "--max-variants",
        type=int,
        default=0,
        help="Maximum variants to process (0 for all variants) [default: 0].",
    )
    full_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing run directory if already present.",
    )
    full_parser.add_argument(
        "--candidate-bin-dirs",
        type=Path,
        nargs="*",
        default=[],
        help="Additional directories to search for compiled CUDA binaries.",
    )

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "doctor":
        return cmd_doctor(args)
    elif args.command == "smoke":
        return cmd_smoke(args)
    elif args.command == "status":
        return cmd_status(args)
    elif args.command == "full":
        return cmd_full(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
