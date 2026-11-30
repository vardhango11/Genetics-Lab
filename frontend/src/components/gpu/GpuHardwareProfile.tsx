/**
 * src/components/gpu/GpuHardwareProfile.tsx
 *
 * Technical hardware profile for NVIDIA RTX 2000 Ada Generation workstation GPU.
 * Displays compute architecture, driver/toolkit stack, thermal TDP, and Phase 1 TEE scope.
 */

import React from 'react';
import { Cpu, Server, ShieldAlert, Zap, Database } from 'lucide-react';
import { Badge } from '@/components/ui/Badge';
import type { DeviceInfo } from '@/lib/data/types';

export interface GpuHardwareProfileProps {
  device?: DeviceInfo | null;
  className?: string;
}

export const GpuHardwareProfile: React.FC<GpuHardwareProfileProps> = ({
  device,
  className = '',
}) => {
  const gpuName = device?.name || 'NVIDIA RTX 2000 Ada Generation';
  const computeCap = device?.compute_capability || 'sm_89';
  const vramTotal = device?.vram_total_mib ? `${device.vram_total_mib.toLocaleString()} MiB` : '16,380 MiB';
  const vramType = device?.vram_type || 'GDDR6 (ECC capable; mode: Off)';
  const driverVer = device?.driver_version || '580.178.04 (lab session) / 570.86.16 (historical)';
  const cudaVer = device?.cuda_version || 'nvcc 12.8.93 (driver compat 13.0)';
  const osInfo = device?.os || 'Ubuntu 24.04.3 LTS (Kernel 7.0.0-43)';
  const hostRam = device?.host_ram_gib ? `${device.host_ram_gib} GiB DDR5 (usable, 64 GB installed)` : '62.4 GiB DDR5 (usable, 64 GB installed)';

  return (
    <div
      className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}
    >
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Cpu className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
            <h3 className="font-mono text-base font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
              Laboratory GPU Hardware & Platform Specification
            </h3>
          </div>
          <p className="mt-1 text-xs text-neutral-600 dark:text-neutral-400">
            NVIDIA Ada Lovelace workstation architecture evaluated in laboratory execution benchmarks.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Badge variant="outline" className="font-mono text-[11px]">
            Compute Capability: {computeCap}
          </Badge>
          <Badge variant="subtle" className="font-mono text-[11px]">
            70W Max TDP
          </Badge>
        </div>
      </div>

      <div className="p-4 md:p-5 space-y-6">
        {/* Specs Grid */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/30 rounded-lg">
            <div className="text-[10px] font-mono uppercase text-neutral-500">GPU Device</div>
            <div className="mt-1 font-mono text-sm font-bold text-neutral-900 dark:text-neutral-100 truncate" title={gpuName}>
              RTX 2000 Ada
            </div>
            <div className="text-[10px] font-mono text-neutral-500 mt-0.5">Workstation PCIe</div>
          </div>

          <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/30 rounded-lg">
            <div className="text-[10px] font-mono uppercase text-neutral-500">Dedicated VRAM</div>
            <div className="mt-1 font-mono text-sm font-bold text-neutral-900 dark:text-neutral-100">
              {vramTotal}
            </div>
            <div className="text-[10px] font-mono text-neutral-500 mt-0.5">{vramType}</div>
          </div>

          <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/30 rounded-lg">
            <div className="text-[10px] font-mono uppercase text-neutral-500">Compute Cores</div>
            <div className="mt-1 font-mono text-sm font-bold text-neutral-900 dark:text-neutral-100">
              2,816 CUDA
            </div>
            <div className="text-[10px] font-mono text-neutral-500 mt-0.5">22 Streaming Multi.</div>
          </div>

          <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/30 rounded-lg">
            <div className="text-[10px] font-mono uppercase text-neutral-500">Graphics Clocks</div>
            <div className="mt-1 font-mono text-sm font-bold text-neutral-900 dark:text-neutral-100">
              2,505–2,535 MHz
            </div>
            <div className="text-[10px] font-mono text-neutral-500 mt-0.5">Idle: 210 MHz</div>
          </div>

          <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/30 rounded-lg">
            <div className="text-[10px] font-mono uppercase text-neutral-500">NVIDIA Driver</div>
            <div className="mt-1 font-mono text-sm font-bold text-neutral-900 dark:text-neutral-100">
              {driverVer}
            </div>
            <div className="text-[10px] font-mono text-neutral-500 mt-0.5">Linux-x86_64</div>
          </div>

          <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-800/30 rounded-lg">
            <div className="text-[10px] font-mono uppercase text-neutral-500">CUDA Compiler</div>
            <div className="mt-1 font-mono text-sm font-bold text-neutral-900 dark:text-neutral-100">
              {cudaVer}
            </div>
            <div className="text-[10px] font-mono text-neutral-500 mt-0.5">Driver compat: 13.0</div>
          </div>
        </div>

        {/* Host Platform Details */}
        <div className="p-3.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-950/30 rounded-lg flex flex-wrap items-center justify-between gap-4 text-xs font-mono">
          <div className="flex items-center gap-2">
            <Server className="w-4 h-4 text-neutral-500" />
            <span className="text-neutral-600 dark:text-neutral-400">Host Workstation:</span>
            <span className="font-semibold text-neutral-900 dark:text-neutral-100">HP Z4 G5 (Intel Xeon w5-2565X, 18C/36T)</span>
          </div>
          <div className="flex items-center gap-2">
            <Server className="w-4 h-4 text-neutral-500" />
            <span className="text-neutral-600 dark:text-neutral-400">OS:</span>
            <span className="font-semibold text-neutral-900 dark:text-neutral-100">{osInfo}</span>
          </div>
          <div className="flex items-center gap-2">
            <Database className="w-4 h-4 text-neutral-500" />
            <span className="text-neutral-600 dark:text-neutral-400">Host RAM:</span>
            <span className="font-semibold text-neutral-900 dark:text-neutral-100">{hostRam}</span>
          </div>
          <div className="flex items-center gap-2">
            <Zap className="w-4 h-4 text-neutral-500" />
            <span className="text-neutral-600 dark:text-neutral-400">ECC Mode / CC State:</span>
            <span className="font-semibold text-neutral-900 dark:text-neutral-100">ECC Off • CC State: OFF</span>
          </div>
        </div>

        {/* TEE Non-Evaluation Disclosure */}
        <div className="p-4 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/40 dark:bg-neutral-950/30 rounded-lg space-y-2">
          <div className="flex items-center gap-2 font-mono text-xs font-bold text-neutral-900 dark:text-neutral-100 uppercase tracking-wider">
            <ShieldAlert className="w-4 h-4 text-neutral-600 dark:text-neutral-400" />
            Hardware Security Scope Disclosure: Trusted Execution Environment (TEE)
          </div>
          <p className="text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
            The NVIDIA RTX 2000 Ada Generation GPU is a workstation-class accelerator that does <strong>not</strong> support hardware-level Trusted Execution Environments (such as NVIDIA Confidential Computing, which requires enterprise Hopper H100/H200 or Blackwell B200 hardware). In this laboratory phase, genomic data confidentiality was enforced at the software layer through authenticated <strong>AES-128-GCM stream encryption</strong> on the host prior to GPU dispatch, rather than within an isolated hardware security enclave.
          </p>
        </div>
      </div>
    </div>
  );
};
