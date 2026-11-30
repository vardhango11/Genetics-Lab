/**
 * src/lib/calculations/calculator.ts
 *
 * Mathematical and research calculation foundations for the future Statistics Lab.
 * Includes storage matrix sizing, piecewise-linear benchmark interpolation, and multiple-testing corrections.
 * Strictly adheres to empirical boundaries without training ML models or predicting phenotypes.
 */

import { computeBonferroniThreshold, computeBenjaminiHochberg } from '../statistics/gwas';

export interface GenotypeStorageEstimate {
  samplesN: number;
  variantsM: number;
  totalObservations: number;
  dosageFormat: 'float32' | 'int8' | '2bit_packed';
  bytesPerObservation: number;
  rawStorageBytes: number;
  formattedSizeMB: string;
  formattedSizeGB: string;
}

/**
 * Calculate genomic matrix storage dimensions and observation counts.
 */
export function calculateGenotypeStorage(
  samplesN: number,
  variantsM: number,
  format: 'float32' | 'int8' | '2bit_packed' = 'float32'
): GenotypeStorageEstimate {
  const safeN = Math.max(0, Math.round(samplesN));
  const safeM = Math.max(0, Math.round(variantsM));
  const totalObservations = safeN * safeM;

  let bytesPerObservation = 4; // float32 dosage
  if (format === 'int8') bytesPerObservation = 1;
  else if (format === '2bit_packed') bytesPerObservation = 0.25;

  const rawStorageBytes = Math.ceil(totalObservations * bytesPerObservation);

  return {
    samplesN: safeN,
    variantsM: safeM,
    totalObservations,
    dosageFormat: format,
    bytesPerObservation,
    rawStorageBytes,
    formattedSizeMB: (rawStorageBytes / (1000 * 1000)).toFixed(2) + ' MB',
    formattedSizeGB: (rawStorageBytes / (1000 * 1000 * 1000)).toFixed(3) + ' GB'
  };
}

// Measured reference anchor points on NVIDIA RTX 2000 Ada (N=2048)
const MEASURED_ANCHOR_POINTS = {
  linear: [
    { variantsM: 1221, kernelMs: 1.63, throughputVps: 756528 },
    { variantsM: 12207, kernelMs: 14.79, throughputVps: 828093 },
    { variantsM: 30518, kernelMs: 31.90, throughputVps: 958416 },
    { variantsM: 122070, kernelMs: 137.16, throughputVps: 899854 },
    { variantsM: 250000, kernelMs: 269.30, throughputVps: 928212 },
    { variantsM: 500000, kernelMs: 503.60, throughputVps: 992790 },
    { variantsM: 1000000, kernelMs: 992.70, throughputVps: 1007397 },
    { variantsM: 1220703, kernelMs: 1207.60, throughputVps: 1010886 },
    { variantsM: 6103516, kernelMs: 6029.60, throughputVps: 1012266 }
  ],
  logistic: [
    { variantsM: 1221, kernelMs: 28.56, throughputVps: 42812 },
    { variantsM: 12207, kernelMs: 327.77, throughputVps: 37275 },
    { variantsM: 30518, kernelMs: 640.16, throughputVps: 47706 },
    { variantsM: 122070, kernelMs: 2622.86, throughputVps: 46544 },
    { variantsM: 250000, kernelMs: 5113.80, throughputVps: 48887 },
    { variantsM: 500000, kernelMs: 13968.30, throughputVps: 35795 },
    { variantsM: 1000000, kernelMs: 27244.80, throughputVps: 36704 },
    { variantsM: 1220703, kernelMs: 32953.70, throughputVps: 37043 },
    { variantsM: 6103516, kernelMs: 143492.50, throughputVps: 42536 }
  ]
};

export interface InterpolationEstimate {
  variantsM: number;
  model: 'linear' | 'logistic';
  estimatedKernelMs: number;
  estimatedThroughputVps: number;
  supportingAnchors: [
    { variantsM: number; kernelMs: number },
    { variantsM: number; kernelMs: number }
  ];
  isExtrapolation: boolean;
  limitations: string;
}

/**
 * Piecewise-linear benchmark runtime interpolation.
 * Strictly anchored to verified laboratory execution measurements on NVIDIA RTX 2000 Ada (sm_89).
 */
export function interpolateKernelRuntime(
  variantsM: number,
  model: 'linear' | 'logistic' = 'linear'
): InterpolationEstimate {
  const safeM = Math.max(1, Math.round(variantsM));
  const anchors = MEASURED_ANCHOR_POINTS[model];

  // Check lower extrapolation
  if (safeM <= anchors[0].variantsM) {
    const a0 = anchors[0];
    const a1 = anchors[1];
    const slope = (a1.kernelMs - a0.kernelMs) / (a1.variantsM - a0.variantsM);
    const estimated = Math.max(0.1, a0.kernelMs - slope * (a0.variantsM - safeM));
    return {
      variantsM: safeM,
      model,
      estimatedKernelMs: estimated,
      estimatedThroughputVps: (safeM / (estimated / 1000)),
      supportingAnchors: [a0, a1],
      isExtrapolation: true,
      limitations: 'Variants below minimum tested 10MB workload (1,221 SNPs). Constant hardware initialization overhead dominates.'
    };
  }

  // Check upper extrapolation
  if (safeM >= anchors[anchors.length - 1].variantsM) {
    const aLast = anchors[anchors.length - 1];
    const aPrev = anchors[anchors.length - 2];
    const slope = (aLast.kernelMs - aPrev.kernelMs) / (aLast.variantsM - aPrev.variantsM);
    const estimated = aLast.kernelMs + slope * (safeM - aLast.variantsM);
    return {
      variantsM: safeM,
      model,
      estimatedKernelMs: estimated,
      estimatedThroughputVps: (safeM / (estimated / 1000)),
      supportingAnchors: [aPrev, aLast],
      isExtrapolation: true,
      limitations: 'Variants exceed maximum tested 50GB workload (6,103,516 SNPs). Hardware PCIe transfer or system memory limits may apply.'
    };
  }

  // Piecewise linear interpolation between adjacent brackets
  let lowerAnchor = anchors[0];
  let upperAnchor = anchors[1];

  for (let i = 0; i < anchors.length - 1; i++) {
    if (safeM >= anchors[i].variantsM && safeM <= anchors[i + 1].variantsM) {
      lowerAnchor = anchors[i];
      upperAnchor = anchors[i + 1];
      break;
    }
  }

  const fraction = (safeM - lowerAnchor.variantsM) / (upperAnchor.variantsM - lowerAnchor.variantsM);
  const estimatedKernelMs = lowerAnchor.kernelMs + fraction * (upperAnchor.kernelMs - lowerAnchor.kernelMs);
  const estimatedThroughputVps = safeM / (estimatedKernelMs / 1000.0);

  return {
    variantsM: safeM,
    model,
    estimatedKernelMs,
    estimatedThroughputVps,
    supportingAnchors: [lowerAnchor, upperAnchor],
    isExtrapolation: false,
    limitations: `Interpolated within verified empirical bracket: [${lowerAnchor.variantsM} to ${upperAnchor.variantsM} SNPs]. Assumes fixed cohort size N=2,048 on RTX 2000 Ada.`
  };
}

/**
 * Multiple-testing correction comparison helper.
 */
export function compareMultipleTesting(
  pValues: number[],
  alpha = 0.05
) {
  const bonf = computeBonferroniThreshold(pValues.length, alpha);
  const bh = computeBenjaminiHochberg(pValues, alpha);

  const bonfSignificantCount = pValues.filter(p => p <= bonf.thresholdP).length;
  const bhSignificantCount = bh.isSignificant.filter(Boolean).length;

  return {
    totalTests: pValues.length,
    nominalAlpha: alpha,
    bonferroni: {
      thresholdP: bonf.thresholdP,
      negLog10Threshold: bonf.negLog10Threshold,
      significantCount: bonfSignificantCount
    },
    benjaminiHochberg: {
      fdr: alpha,
      significantCount: bhSignificantCount,
      adjustedPValues: bh.adjustedPValues
    }
  };
}
