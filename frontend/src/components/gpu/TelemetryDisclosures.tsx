/**
 * src/components/gpu/TelemetryDisclosures.tsx
 *
 * Methodological disclosures and data provenance transparency for GPU hardware telemetry.
 * Discloses the deletion of raw timeseries CSVs and guarantees zero synthetic data fabrication.
 */

import React from 'react';
import { ShieldCheck, AlertCircle, FileText } from 'lucide-react';

export interface TelemetryDisclosuresProps {
  className?: string;
}

export const TelemetryDisclosures: React.FC<TelemetryDisclosuresProps> = ({
  className = '',
}) => {
  return (
    <div
      className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}
    >
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 flex items-center gap-2">
        <ShieldCheck className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
        <div>
          <h3 className="font-mono text-base font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
            Scientific Integrity & Hardware Telemetry Provenance Disclosures
          </h3>
          <p className="mt-0.5 text-xs text-neutral-600 dark:text-neutral-400">
            Adherence to rigorous transparency standards regarding archival data status and sensor distributions.
          </p>
        </div>
      </div>

      <div className="p-4 md:p-5 space-y-4">
        {/* Notice 1: Missing CSV */}
        <div className="p-4 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-800/20 space-y-2">
          <div className="flex items-center gap-2 font-mono text-xs font-bold text-neutral-900 dark:text-neutral-100 uppercase tracking-wider">
            <AlertCircle className="w-4 h-4 text-neutral-500" />
            Raw 5-Second Interval Telemetry CSV Omission
          </div>
          <p className="text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
            During the laboratory execution session, a background <code>TelemetryDaemon</code> sampled GPU hardware registers via NVML every 5.0 seconds, recording 360 timestamped sensor frames. However, before compressing and archiving the laboratory repository, the raw CSV file (<code>results/experiments/sustained_30min/telemetry_timeseries.csv</code>) was deleted alongside intermediate synthetic genotype binaries due to workstation storage quota limits.
          </p>
        </div>

        {/* Notice 2: Zero Fabrication Guarantee */}
        <div className="p-4 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-800/20 space-y-2">
          <div className="flex items-center gap-2 font-mono text-xs font-bold text-neutral-900 dark:text-neutral-100 uppercase tracking-wider">
            <ShieldCheck className="w-4 h-4 text-emerald-600 dark:text-emerald-400" />
            Zero Synthetic Data Fabrication Guarantee
          </div>
          <p className="text-xs font-mono text-neutral-600 dark:text-neutral-400 leading-relaxed">
            In strict compliance with academic research standards, Genetic Lab <strong>refuses to fabricate or simulate</strong> synthetic time-series sensor curves to populate a hypothetical continuous chart. Instead, the interface surfaces:
          </p>
          <ul className="list-disc pl-5 space-y-1 text-xs font-mono text-neutral-600 dark:text-neutral-400">
            <li>
              <strong>Verified Statistical Aggregates:</strong> The empirical minimum, median, mean, and maximum sensor values preserved in <code>data/telemetry/sustained_workload_telemetry.json</code>.
            </li>
            <li>
              <strong>Verified Workload Sequence:</strong> The exact 15-workload execution chronology preserved in the master laboratory runner log (<code>experiments_large_sustained.log</code>).
            </li>
            <li>
              <strong>Documented Operational Headroom:</strong> The 16.0°C thermal margin below 85°C throttle threshold and 17.3W margin below 70W hardware TDP.
            </li>
          </ul>
        </div>

        {/* Notice 3: Reproducibility */}
        <div className="p-3 bg-neutral-50 dark:bg-neutral-950/40 border border-neutral-200 dark:border-neutral-800 rounded-lg text-xs font-mono text-neutral-500 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <FileText className="w-4 h-4 text-neutral-400" />
            <span>Telemetry Provenance: <code>data/telemetry/sustained_workload_telemetry.json</code> (SHA-256 Verified)</span>
          </div>
          <span className="text-[10px] uppercase font-bold text-neutral-600 dark:text-neutral-300">Authoritative Artifact</span>
        </div>
      </div>
    </div>
  );
};
