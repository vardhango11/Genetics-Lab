"""
benchmarks/gpu_monitor.py - Non-Invasive GPU Memory and Utilization Telemetry.

Provides:
  1. Best-effort VRAM observation (device-wide vs process-specific vs unavailable)
  2. Background sampling thread during native CUDA subprocess execution
  3. Utilization, temperature, and power telemetry polling
  4. Explicit labeling of measurement scopes to prevent attribution errors on shared GPUs
  5. Clean, exception-free fallback on non-CUDA hosts (Debian laptop mode)
"""

from __future__ import annotations

import math
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class GpuMemorySnapshot:
    """Observed GPU memory telemetry for a benchmark execution."""

    total_vram_bytes: Optional[int] = None
    free_vram_before: Optional[int] = None
    free_vram_after: Optional[int] = None
    observed_peak_bytes: Optional[int] = None
    vram_measurement_scope: str = "none"  # "process_specific", "device_wide", or "none"
    sampling_interval_s: float = 0.05
    sample_count: int = 0
    missing_observations: bool = False
    notes: str = ""


@dataclass
class GpuUtilizationSnapshot:
    """Observed GPU compute and environmental telemetry during a benchmark run."""

    mean_gpu_utilization_pct: Optional[float] = None
    mean_memory_utilization_pct: Optional[float] = None
    mean_temperature_c: Optional[float] = None
    mean_power_watts: Optional[float] = None
    peak_temperature_c: Optional[float] = None
    peak_power_watts: Optional[float] = None
    sample_count: int = 0
    tool_name: str = "none"


class GpuMonitor:
    """
    Non-invasive background GPU monitor for VRAM and utilization telemetry.

    Supports pynvml (if installed) or nvidia-smi CLI polling.
    Safely degrades to no-op on non-CUDA systems without throwing exceptions.
    """

    def __init__(
        self,
        device_id: int = 0,
        sampling_interval_s: float = 0.05,
        target_pid: Optional[int] = None,
    ):
        self.device_id = device_id
        self.sampling_interval_s = max(0.01, sampling_interval_s)
        self.target_pid = target_pid

        self._has_pynvml = False
        self._nvml_device = None
        self._has_nvidia_smi = False
        self._active = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Telemetry samples
        self._samples_vram_device_wide: List[int] = []
        self._samples_vram_process_specific: List[int] = []
        self._samples_gpu_util: List[float] = []
        self._samples_mem_util: List[float] = []
        self._samples_temp_c: List[float] = []
        self._samples_power_w: List[float] = []

        self._free_vram_before: Optional[int] = None
        self._free_vram_after: Optional[int] = None
        self._total_vram_bytes: Optional[int] = None

        self._detect_backend()

    def _detect_backend(self) -> None:
        """Attempts to initialize NVML or locates nvidia-smi."""
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._nvml_device = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
            self._has_pynvml = True
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_device)
            self._total_vram_bytes = int(mem_info.total)
            return
        except Exception:
            self._has_pynvml = False

        if shutil.which("nvidia-smi") is not None:
            try:
                out = subprocess.run(
                    [
                        "nvidia-smi",
                        f"--id={self.device_id}",
                        "--query-gpu=memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                if out.returncode == 0:
                    val_str = out.stdout.strip()
                    if val_str and val_str.isdigit():
                        # nvidia-smi returns MiB
                        self._total_vram_bytes = int(val_str) * 1024 * 1024
                        self._has_nvidia_smi = True
            except Exception:
                self._has_nvidia_smi = False

    def is_available(self) -> bool:
        """Returns True if live GPU monitoring is available."""
        return self._has_pynvml or self._has_nvidia_smi

    def set_target_pid(self, pid: Optional[int]) -> None:
        """Sets the specific child process PID to monitor for process-specific VRAM."""
        self.target_pid = pid

    def query_instant_memory(self) -> Tuple[Optional[int], Optional[int]]:
        """
        Queries instant (free_bytes, total_bytes) on the GPU.

        Returns (None, None) if unavailable.
        """
        if self._has_pynvml and self._nvml_device is not None:
            try:
                import pynvml

                info = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_device)
                return int(info.free), int(info.total)
            except Exception:
                pass

        if self._has_nvidia_smi:
            try:
                out = subprocess.run(
                    [
                        "nvidia-smi",
                        f"--id={self.device_id}",
                        "--query-gpu=memory.free,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                if out.returncode == 0:
                    parts = [p.strip() for p in out.stdout.strip().split(",")]
                    if len(parts) == 2:
                        free_b = int(parts[0]) * 1024 * 1024
                        total_b = int(parts[1]) * 1024 * 1024
                        return free_b, total_b
            except Exception:
                pass

        return None, None

    def query_process_vram(self, pid: int) -> Optional[int]:
        """Queries process-specific VRAM in bytes for the specified PID."""
        if self._has_pynvml and self._nvml_device is not None:
            try:
                import pynvml

                procs = pynvml.nvmlDeviceGetComputeRunningProcesses(self._nvml_device)
                for p in procs:
                    if p.pid == pid:
                        return int(p.usedGpuMemory)
            except Exception:
                pass

        if self._has_nvidia_smi:
            try:
                out = subprocess.run(
                    [
                        "nvidia-smi",
                        f"--id={self.device_id}",
                        "--query-compute-apps=pid,used_memory",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                if out.returncode == 0:
                    lines = out.stdout.strip().splitlines()
                    for line in lines:
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == pid:
                            return int(parts[1]) * 1024 * 1024
            except Exception:
                pass

        return None

    def start(self) -> None:
        """Starts background sampling thread."""
        if not self.is_available():
            return

        free_b, total_b = self.query_instant_memory()
        self._free_vram_before = free_b
        if total_b:
            self._total_vram_bytes = total_b

        self._samples_vram_device_wide.clear()
        self._samples_vram_process_specific.clear()
        self._samples_gpu_util.clear()
        self._samples_mem_util.clear()
        self._samples_temp_c.clear()
        self._samples_power_w.clear()

        self._stop_event.clear()
        self._active = True
        self._thread = threading.Thread(target=self._sampling_loop, daemon=True)
        self._thread.start()

    def _sampling_loop(self) -> None:
        """Internal sampling loop executed in daemon thread."""
        while not self._stop_event.is_set():
            # 1. Device-wide memory
            free_b, total_b = self.query_instant_memory()
            if free_b is not None and total_b is not None:
                used_b = total_b - free_b
                self._samples_vram_device_wide.append(used_b)

            # 2. Process-specific memory
            if self.target_pid is not None:
                proc_bytes = self.query_process_vram(self.target_pid)
                if proc_bytes is not None:
                    self._samples_vram_process_specific.append(proc_bytes)

            # 3. Utilization and environmental metrics via pynvml
            if self._has_pynvml and self._nvml_device is not None:
                try:
                    import pynvml

                    rates = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_device)
                    self._samples_gpu_util.append(float(rates.gpu))
                    self._samples_mem_util.append(float(rates.memory))

                    temp = pynvml.nvmlDeviceGetTemperature(
                        self._nvml_device, pynvml.NVML_TEMPERATURE_GPU
                    )
                    self._samples_temp_c.append(float(temp))

                    power_mw = pynvml.nvmlDeviceGetPowerUsage(self._nvml_device)
                    self._samples_power_w.append(float(power_mw) / 1000.0)
                except Exception:
                    pass

            self._stop_event.wait(self.sampling_interval_s)

    def stop(self) -> None:
        """Stops background sampling thread."""
        if not self._active:
            return

        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._active = False

        free_b, _ = self.query_instant_memory()
        self._free_vram_after = free_b

    def __enter__(self) -> GpuMonitor:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def get_memory_snapshot(self) -> GpuMemorySnapshot:
        """
        Builds the memory snapshot based on recorded samples.

        Prioritizes process-specific VRAM if available; otherwise labels device-wide observations.
        """
        if not self.is_available():
            return GpuMemorySnapshot(
                total_vram_bytes=None,
                free_vram_before=None,
                free_vram_after=None,
                observed_peak_bytes=None,
                vram_measurement_scope="none",
                sampling_interval_s=self.sampling_interval_s,
                sample_count=0,
                missing_observations=True,
                notes="Host lacks NVIDIA GPU or monitoring tools (Debian development laptop).",
            )

        # Decide scope
        if len(self._samples_vram_process_specific) > 0:
            scope = "process_specific"
            peak = max(self._samples_vram_process_specific)
            n_samples = len(self._samples_vram_process_specific)
            notes = "Process-specific VRAM observed via NVML compute process query."
        elif len(self._samples_vram_device_wide) > 0:
            scope = "device_wide"
            peak = max(self._samples_vram_device_wide)
            n_samples = len(self._samples_vram_device_wide)
            notes = "Device-wide VRAM observed; may include allocations from other users on shared GPU."
        else:
            scope = "none"
            peak = None
            n_samples = 0
            notes = "No valid memory samples captured during execution."

        return GpuMemorySnapshot(
            total_vram_bytes=self._total_vram_bytes,
            free_vram_before=self._free_vram_before,
            free_vram_after=self._free_vram_after,
            observed_peak_bytes=peak,
            vram_measurement_scope=scope,
            sampling_interval_s=self.sampling_interval_s,
            sample_count=n_samples,
            missing_observations=(n_samples == 0),
            notes=notes,
        )

    def get_utilization_snapshot(self) -> GpuUtilizationSnapshot:
        """Builds utilization telemetry snapshot."""
        if not self.is_available() or len(self._samples_gpu_util) == 0:
            tool_name = "pynvml" if self._has_pynvml else ("nvidia-smi" if self._has_nvidia_smi else "none")
            return GpuUtilizationSnapshot(
                mean_gpu_utilization_pct=None,
                mean_memory_utilization_pct=None,
                mean_temperature_c=None,
                mean_power_watts=None,
                peak_temperature_c=None,
                peak_power_watts=None,
                sample_count=0,
                tool_name=tool_name,
            )

        gpu_mean = sum(self._samples_gpu_util) / len(self._samples_gpu_util)
        mem_mean = (
            sum(self._samples_mem_util) / len(self._samples_mem_util)
            if self._samples_mem_util
            else None
        )
        temp_mean = (
            sum(self._samples_temp_c) / len(self._samples_temp_c)
            if self._samples_temp_c
            else None
        )
        temp_peak = max(self._samples_temp_c) if self._samples_temp_c else None
        power_mean = (
            sum(self._samples_power_w) / len(self._samples_power_w)
            if self._samples_power_w
            else None
        )
        power_peak = max(self._samples_power_w) if self._samples_power_w else None

        return GpuUtilizationSnapshot(
            mean_gpu_utilization_pct=gpu_mean,
            mean_memory_utilization_pct=mem_mean,
            mean_temperature_c=temp_mean,
            mean_power_watts=power_mean,
            peak_temperature_c=temp_peak,
            peak_power_watts=power_peak,
            sample_count=len(self._samples_gpu_util),
            tool_name="pynvml" if self._has_pynvml else "nvidia-smi",
        )
