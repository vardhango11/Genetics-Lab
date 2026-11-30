/**
 * src/lib/statistics/descriptive.ts
 *
 * Pure TypeScript descriptive statistical utilities.
 * Handles edge cases (empty arrays, single values, NaNs) robustly.
 * Returns null for undefined statistics (e.g., sample std dev with N < 2).
 */

export interface HistogramBin {
  binIndex: number;
  min: number;
  max: number;
  count: number;
  frequency: number;
}

export interface SummaryStatistics {
  count: number;
  min: number | null;
  max: number | null;
  mean: number | null;
  median: number | null;
  varianceSample: number | null;
  stdDevSample: number | null;
  stdDevPopulation: number | null;
  q1: number | null;
  q3: number | null;
  iqr: number | null;
}

/**
 * Filter and sort an array of numbers, removing null, undefined, and non-finite values.
 */
export function cleanAndSortNumbers(arr: (number | null | undefined)[]): number[] {
  return arr
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
    .sort((a, b) => a - b);
}

/**
 * Arithmetic mean. Returns null for empty array.
 */
export function computeMean(arr: number[]): number | null {
  if (arr.length === 0) return null;
  const sum = arr.reduce((acc, v) => acc + v, 0);
  return sum / arr.length;
}

/**
 * Quantile calculation using Hyndman & Fan Type 7 convention (standard in R, NumPy, Python).
 * Linearly interpolates between adjacent values:
 * h = (N - 1) * p
 * i = floor(h)
 * q = x[i] + (h - i) * (x[i+1] - x[i])
 */
export function computeQuantile(sortedArr: number[], p: number): number | null {
  if (sortedArr.length === 0) return null;
  if (sortedArr.length === 1) return sortedArr[0];
  if (p <= 0) return sortedArr[0];
  if (p >= 1) return sortedArr[sortedArr.length - 1];

  const index = (sortedArr.length - 1) * p;
  const lower = Math.floor(index);
  const upper = Math.ceil(index);
  const weight = index - lower;

  if (lower === upper) return sortedArr[lower];
  return sortedArr[lower] * (1 - weight) + sortedArr[upper] * weight;
}

/**
 * Median of an array. Returns null for empty array.
 */
export function computeMedian(arr: number[]): number | null {
  const sorted = cleanAndSortNumbers(arr);
  if (sorted.length === 0) return null;
  return computeQuantile(sorted, 0.5);
}

/**
 * Sample standard deviation (N - 1 degrees of freedom).
 * Returns null for arrays with < 2 elements (undefined degrees of freedom).
 */
export function computeSampleStdDev(arr: number[]): number | null {
  if (arr.length < 2) return null;
  const mean = computeMean(arr);
  if (mean === null) return null;
  const sumSqDiff = arr.reduce((acc, v) => acc + Math.pow(v - mean, 2), 0);
  return Math.sqrt(sumSqDiff / (arr.length - 1));
}

/**
 * Population standard deviation (N degrees of freedom).
 * Returns null for empty array.
 */
export function computePopulationStdDev(arr: number[]): number | null {
  if (arr.length === 0) return null;
  const mean = computeMean(arr);
  if (mean === null) return null;
  const sumSqDiff = arr.reduce((acc, v) => acc + Math.pow(v - mean, 2), 0);
  return Math.sqrt(sumSqDiff / arr.length);
}

/**
 * Compute full 5-number summary and dispersion metrics.
 */
export function computeSummaryStatistics(rawValues: (number | null | undefined)[]): SummaryStatistics {
  const sorted = cleanAndSortNumbers(rawValues);
  const count = sorted.length;

  if (count === 0) {
    return {
      count: 0,
      min: null,
      max: null,
      mean: null,
      median: null,
      varianceSample: null,
      stdDevSample: null,
      stdDevPopulation: null,
      q1: null,
      q3: null,
      iqr: null,
    };
  }

  const min = sorted[0];
  const max = sorted[count - 1];
  const mean = computeMean(sorted);
  const median = computeQuantile(sorted, 0.5);
  const q1 = computeQuantile(sorted, 0.25);
  const q3 = computeQuantile(sorted, 0.75);
  const iqr = (q3 !== null && q1 !== null) ? q3 - q1 : null;

  const stdSample = computeSampleStdDev(sorted);
  const stdPop = computePopulationStdDev(sorted);

  return {
    count,
    min,
    max,
    mean,
    median,
    varianceSample: stdSample !== null ? Math.pow(stdSample, 2) : null,
    stdDevSample: stdSample,
    stdDevPopulation: stdPop,
    q1,
    q3,
    iqr,
  };
}

/**
 * Compute equal-width histogram bins.
 */
export function computeHistogram(
  rawValues: (number | null | undefined)[],
  numBins = 20
): HistogramBin[] {
  const sorted = cleanAndSortNumbers(rawValues);
  if (sorted.length === 0) return [];

  const min = sorted[0];
  const max = sorted[sorted.length - 1];

  if (min === max || numBins <= 1) {
    return [
      {
        binIndex: 0,
        min,
        max,
        count: sorted.length,
        frequency: 1.0,
      },
    ];
  }

  const binWidth = (max - min) / numBins;
  const bins: HistogramBin[] = Array.from({ length: numBins }, (_, i) => ({
    binIndex: i,
    min: min + i * binWidth,
    max: min + (i + 1) * binWidth,
    count: 0,
    frequency: 0,
  }));

  for (const val of sorted) {
    let index = Math.floor((val - min) / binWidth);
    if (index >= numBins) index = numBins - 1; // inclusive upper bound
    if (index < 0) index = 0;
    bins[index].count++;
  }

  for (const b of bins) {
    b.frequency = b.count / sorted.length;
  }

  return bins;
}
