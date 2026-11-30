/**
 * src/lib/transformations/telemetry.ts
 *
 * Visual transformations for sustained GPU hardware telemetry and workload execution progression.
 * Accurately surfaces aggregate sensor distributions without fabricating unavailable timeseries points.
 */

import type { SustainedTelemetrySummary } from '../data/types';

export interface TelemetryGaugeMetric {
  name: string;
  unit: string;
  min: number | null;
  median: number | null;
  mean: number | null;
  max: number;
  limit?: number;
  description: string;
}

export interface WorkloadProgressionPoint {
  index: number;
  name: string;
  wallTimeS: number;
  kernelTimeMs: number;
  throughputVps: number;
  variants: number;
  datasetSizeGb: number;
}

export interface TelemetryPlotData {
  timeseriesAvailable: boolean;
  totalDurationMin: number;
  totalWorkloads: number;
  totalVariants: number;
  gauges: TelemetryGaugeMetric[];
  workloadProgression: WorkloadProgressionPoint[];
}

/**
 * Transform sustained telemetry summary into chart and gauge ready datasets.
 */
export function prepareTelemetryPlotData(
  summary: SustainedTelemetrySummary
): TelemetryPlotData {
  const hw = summary.aggregate_hardware_telemetry;

  const gauges: TelemetryGaugeMetric[] = [
    {
      name: 'GPU Core Temperature',
      unit: '°C',
      min: hw.gpu_temperature_celsius.min,
      median: hw.gpu_temperature_celsius.median,
      mean: hw.gpu_temperature_celsius.mean,
      max: hw.gpu_temperature_celsius.max,
      limit: hw.gpu_temperature_celsius.throttling_threshold_celsius,
      description: 'Thermal profile over 30 minutes. 16°C headroom below throttling limit.'
    },
    {
      name: 'GPU Board Power Draw',
      unit: 'W',
      min: hw.gpu_power_draw_watts.min,
      median: hw.gpu_power_draw_watts.median,
      mean: hw.gpu_power_draw_watts.mean,
      max: hw.gpu_power_draw_watts.max,
      limit: hw.gpu_power_draw_watts.hardware_tdp_limit_watts,
      description: 'Board power consumption during active execution vs 70W hardware TDP.'
    },
    {
      name: 'GPU Compute Utilization',
      unit: '%',
      min: hw.gpu_utilization_pct.min,
      median: hw.gpu_utilization_pct.median,
      mean: hw.gpu_utilization_pct.mean,
      max: hw.gpu_utilization_pct.max,
      description: 'Hardware SM core utilization during active CUDA execution phases.'
    },
    {
      name: 'GPU Dedicated VRAM',
      unit: 'MiB',
      min: hw.gpu_vram_allocation_mib.min,
      median: hw.gpu_vram_allocation_mib.median,
      mean: hw.gpu_vram_allocation_mib.mean,
      max: hw.gpu_vram_allocation_mib.max,
      limit: hw.gpu_vram_allocation_mib.vram_total_mib,
      description: 'Flat VRAM footprint maintained through streaming variant chunking.'
    }
  ];

  const workloadProgression: WorkloadProgressionPoint[] = summary.workload_execution_sequence.map(w => ({
    index: w.id,
    name: w.workload_name,
    wallTimeS: w.wall_time_s,
    kernelTimeMs: w.kernel_time_ms,
    throughputVps: w.throughput_vps,
    variants: w.variants,
    datasetSizeGb: w.dataset_size_gb
  }));

  return {
    timeseriesAvailable: summary.timeseries_data_status.timeseries_file_available,
    totalDurationMin: summary.actual_duration_min,
    totalWorkloads: summary.total_workloads_executed,
    totalVariants: summary.total_variants_processed,
    gauges,
    workloadProgression
  };
}
