/**
 * src/lib/calculations/interpolation.ts
 *
 * Piecewise-linear benchmark runtime interpolation utility.
 * Strictly anchored to verified laboratory execution measurements on NVIDIA RTX 2000 Ada (sm_89).
 * Extrapolation outside measured bounds is strictly disabled.
 */

export type ScalingSeries = 'four_tier' | 'nine_tier' | 'cohort_scaling' | 'variant_scaling';
export type RegressionModel = 'linear' | 'logistic';
export type TimingMetric = 'kernel' | 'wall';

export interface AnchorPoint {
  x: number; // variants (M) or samples (N)
  kernelMs: number;
  wallMs: number;
}

export interface InterpolationResult {
  series: ScalingSeries;
  model: RegressionModel;
  metric: TimingMetric;
  targetX: number;
  isValid: boolean;
  estimatedMs: number | null;
  lowerAnchor: AnchorPoint | null;
  upperAnchor: AnchorPoint | null;
  validRange: { min: number; max: number; label: string; unit: string };
  message: string;
}

// 1. Four-Tier Repeated Benchmarks (Fixed N = 2,048 samples, scaling M variants: 10MB–1GB)
export const FOUR_TIER_ANCHORS: Record<RegressionModel, AnchorPoint[]> = {
  linear: [
    { x: 1221, kernelMs: 1.63, wallMs: 435.18 },
    { x: 12207, kernelMs: 14.79, wallMs: 535.52 },
    { x: 30518, kernelMs: 31.90, wallMs: 513.68 },
    { x: 122070, kernelMs: 137.16, wallMs: 1107.92 },
  ],
  logistic: [
    { x: 1221, kernelMs: 28.56, wallMs: 331.95 },
    { x: 12207, kernelMs: 327.77, wallMs: 652.63 },
    { x: 30518, kernelMs: 640.16, wallMs: 1138.01 },
    { x: 122070, kernelMs: 2622.86, wallMs: 3427.14 },
  ],
};

// 2. Full Fixed-Cohort Scaling Series (Fixed N = 2,048 samples, 9 tiers: 10MB to 50GB, M = 1,221 to 6,103,516)
export const NINE_TIER_ANCHORS: Record<RegressionModel, AnchorPoint[]> = {
  linear: [
    { x: 1221, kernelMs: 1.625, wallMs: 435.2 },
    { x: 12207, kernelMs: 14.794, wallMs: 535.5 },
    { x: 30518, kernelMs: 31.897, wallMs: 513.7 },
    { x: 122070, kernelMs: 137.161, wallMs: 1107.9 },
    { x: 488281, kernelMs: 482.476, wallMs: 2845.1 },
    { x: 1220703, kernelMs: 1207.590, wallMs: 6750.0 },
    { x: 1953125, kernelMs: 2051.571, wallMs: 10524.2 },
    { x: 3906250, kernelMs: 4097.636, wallMs: 22583.2 },
    { x: 6103516, kernelMs: 6029.597, wallMs: 32040.0 },
  ],
  logistic: [
    { x: 1221, kernelMs: 28.561, wallMs: 331.9 },
    { x: 12207, kernelMs: 327.767, wallMs: 652.6 },
    { x: 30518, kernelMs: 640.163, wallMs: 1138.0 },
    { x: 122070, kernelMs: 2622.865, wallMs: 3427.1 },
    { x: 488281, kernelMs: 8851.884, wallMs: 11197.5 },
    { x: 1220703, kernelMs: 32953.680, wallMs: 38493.3 },
    { x: 1953125, kernelMs: 55460.059, wallMs: 64106.7 },
    { x: 3906250, kernelMs: 86773.122, wallMs: 105558.8 },
    { x: 6103516, kernelMs: 143492.527, wallMs: 170966.7 },
  ],
};

// 2. Experiment A: Cohort Scaling (Fixed M = 122,070 variants, scaling N samples)
export const COHORT_SCALING_ANCHORS: Record<RegressionModel, AnchorPoint[]> = {
  linear: [
    { x: 4096, kernelMs: 196.4, wallMs: 1470.0 },
    { x: 8192, kernelMs: 293.5, wallMs: 2040.0 },
    { x: 16384, kernelMs: 488.6, wallMs: 3510.0 },
  ],
  logistic: [
    { x: 4096, kernelMs: 5956.0, wallMs: 7000.0 },
    { x: 8192, kernelMs: 10491.2, wallMs: 12100.0 },
    { x: 16384, kernelMs: 15042.0, wallMs: 18100.0 },
  ],
};

// 3. Experiment B: Variant Scaling (Fixed N = 2,048 samples, scaling M variants)
export const VARIANT_SCALING_ANCHORS: Record<RegressionModel, AnchorPoint[]> = {
  linear: [
    { x: 250000, kernelMs: 269.3, wallMs: 1660.0 },
    { x: 500000, kernelMs: 503.6, wallMs: 2910.0 },
    { x: 1000000, kernelMs: 992.7, wallMs: 5430.0 },
  ],
  logistic: [
    { x: 250000, kernelMs: 5113.8, wallMs: 6390.0 },
    { x: 500000, kernelMs: 13968.3, wallMs: 16340.0 },
    { x: 1000000, kernelMs: 27244.8, wallMs: 31810.0 },
  ],
};

/**
 * Perform piecewise-linear interpolation between supporting measured laboratory benchmark anchors.
 * Extrapolation outside the measured range is strictly prohibited and returns isValid = false.
 */
export function interpolateBenchmarkRuntime(
  series: ScalingSeries,
  model: RegressionModel,
  metric: TimingMetric,
  targetX: number
): InterpolationResult {
  let anchors: AnchorPoint[];
  let rangeLabel: string;
  let unit: string;

  if (series === 'cohort_scaling') {
    anchors = COHORT_SCALING_ANCHORS[model];
    rangeLabel = 'Cohort Size (N)';
    unit = 'samples';
  } else if (series === 'variant_scaling') {
    anchors = VARIANT_SCALING_ANCHORS[model];
    rangeLabel = 'Variant Count (M)';
    unit = 'variants';
  } else if (series === 'nine_tier') {
    anchors = NINE_TIER_ANCHORS[model];
    rangeLabel = 'Variant Count (M)';
    unit = 'variants';
  } else {
    anchors = FOUR_TIER_ANCHORS[model];
    rangeLabel = 'Variant Count (M)';
    unit = 'variants';
  }

  const minX = anchors[0].x;
  const maxX = anchors[anchors.length - 1].x;

  const validRange = {
    min: minX,
    max: maxX,
    label: rangeLabel,
    unit,
  };

  // Disallow extrapolation outside measured laboratory range
  if (targetX < minX || targetX > maxX) {
    return {
      series,
      model,
      metric,
      targetX,
      isValid: false,
      estimatedMs: null,
      lowerAnchor: null,
      upperAnchor: null,
      validRange,
      message: `Target ${targetX.toLocaleString()} ${unit} is outside the measured range [${minX.toLocaleString()}, ${maxX.toLocaleString()}]. Extrapolation is strictly disabled to avoid speculative estimates.`,
    };
  }

  // Exact anchor match
  const exactMatch = anchors.find((a) => a.x === targetX);
  if (exactMatch) {
    const val = metric === 'kernel' ? exactMatch.kernelMs : exactMatch.wallMs;
    return {
      series,
      model,
      metric,
      targetX,
      isValid: true,
      estimatedMs: val,
      lowerAnchor: exactMatch,
      upperAnchor: exactMatch,
      validRange,
      message: `Target ${targetX.toLocaleString()} ${unit} matches an exact measured experimental anchor point.`,
    };
  }

  // Find supporting bounding anchors
  let lower = anchors[0];
  let upper = anchors[anchors.length - 1];

  for (let i = 0; i < anchors.length - 1; i++) {
    if (targetX >= anchors[i].x && targetX <= anchors[i + 1].x) {
      lower = anchors[i];
      upper = anchors[i + 1];
      break;
    }
  }

  const y0 = metric === 'kernel' ? lower.kernelMs : lower.wallMs;
  const y1 = metric === 'kernel' ? upper.kernelMs : upper.wallMs;

  const slope = (y1 - y0) / (upper.x - lower.x);
  const estimated = y0 + slope * (targetX - lower.x);

  return {
    series,
    model,
    metric,
    targetX,
    isValid: true,
    estimatedMs: estimated,
    lowerAnchor: lower,
    upperAnchor: upper,
    validRange,
    message: `Interpolated linearly between supporting anchors ${lower.x.toLocaleString()} and ${upper.x.toLocaleString()} ${unit}.`,
  };
}
