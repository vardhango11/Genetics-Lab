/**
 * src/lib/transformations/manhattan.ts
 *
 * Visualization transformation for GWAS Manhattan plots.
 * Calculates cumulative chromosome offsets, chromosome midpoints for tick labels,
 * alternating color indicators, and threshold lines.
 */

import { toNegLog10P } from '../data/parsers';
import type { BaseVariantResult } from '../data/types';

export interface ManhattanPoint {
  variantId: string;
  chromosome: string;
  position: number;
  globalX: number;
  negLog10P: number;
  pValue: number;
  effectBeta: number;
  standardError: number;
  isCausal: boolean;
  colorGroup: 0 | 1;
}

export interface ChromosomeTick {
  chromosome: string;
  tickX: number;
  startX: number;
  endX: number;
}

export interface ThresholdLine {
  label: string;
  pValue: number;
  negLog10P: number;
  dash: 'dash' | 'dot' | 'solid';
  color: string;
}

export interface ManhattanPlotData {
  points: ManhattanPoint[];
  causalPoints: ManhattanPoint[];
  ticks: ChromosomeTick[];
  thresholdLines: ThresholdLine[];
  maxNegLog10P: number;
  totalVariants: number;
  bonferroniThresholdP: number;
}

function parseChrOrder(chr: string): number {
  const num = parseInt(chr, 10);
  if (!isNaN(num)) return num;
  if (chr.toUpperCase() === 'X') return 23;
  if (chr.toUpperCase() === 'Y') return 24;
  return 99;
}

/**
 * Transform GWAS variant results into cumulative-axis Manhattan plot coordinates.
 */
export function prepareManhattanPlotData(
  variants: BaseVariantResult[],
  causalIds: Set<string> = new Set()
): ManhattanPlotData {
  if (variants.length === 0) {
    return {
      points: [],
      causalPoints: [],
      ticks: [],
      thresholdLines: [],
      maxNegLog10P: 0,
      totalVariants: 0,
      bonferroniThresholdP: 0.05
    };
  }

  // Group by chromosome and compute max position per chromosome
  const chrGroups = new Map<string, BaseVariantResult[]>();
  for (const v of variants) {
    if (!chrGroups.has(v.chromosome)) {
      chrGroups.set(v.chromosome, []);
    }
    chrGroups.get(v.chromosome)!.push(v);
  }

  // Sort chromosomes in standard genomic order
  const sortedChromosomes = Array.from(chrGroups.keys()).sort((a, b) => parseChrOrder(a) - parseChrOrder(b));

  const ticks: ChromosomeTick[] = [];
  const points: ManhattanPoint[] = [];
  const causalPoints: ManhattanPoint[] = [];

  let currentOffset = 0;
  const CHR_PADDING = 10_000; // Visual gap between chromosomes

  for (let chrIdx = 0; chrIdx < sortedChromosomes.length; chrIdx++) {
    const chr = sortedChromosomes[chrIdx];
    const chrVariants = chrGroups.get(chr)!;
    chrVariants.sort((a, b) => a.position - b.position);

    const startX = currentOffset;
    let maxPos = 0;

    const colorGroup = (chrIdx % 2 === 0 ? 0 : 1) as 0 | 1;

    for (const v of chrVariants) {
      const globalX = currentOffset + v.position;
      maxPos = Math.max(maxPos, v.position);
      const isCausal = causalIds.has(v.variant_id);

      const point: ManhattanPoint = {
        variantId: v.variant_id,
        chromosome: v.chromosome,
        position: v.position,
        globalX,
        negLog10P: v.neg_log10_p,
        pValue: v.p_value,
        effectBeta: v.effect_beta,
        standardError: v.standard_error,
        isCausal,
        colorGroup
      };

      points.push(point);
      if (isCausal) {
        causalPoints.push(point);
      }
    }

    const endX = currentOffset + maxPos;
    const tickX = startX + (endX - startX) / 2;

    ticks.push({
      chromosome: chr,
      tickX,
      startX,
      endX
    });

    currentOffset = endX + CHR_PADDING;
  }

  const maxNegLog10P = Math.max(...points.map(p => p.negLog10P), 10.0);
  const totalVariants = variants.length;
  const bonferroniP = 0.05 / totalVariants;

  const thresholdLines: ThresholdLine[] = [
    {
      label: 'Genome-wide Significance (p = 5e-8)',
      pValue: 5e-8,
      negLog10P: -Math.log10(5e-8), // 7.301
      dash: 'dash',
      color: '#e4e4e7'
    },
    {
      label: 'Suggestive Significance (p = 1e-5)',
      pValue: 1e-5,
      negLog10P: 5.0,
      dash: 'dot',
      color: '#71717a'
    },
    {
      label: `Bonferroni Adjusted (alpha = 0.05, p = ${bonferroniP.toExponential(2)})`,
      pValue: bonferroniP,
      negLog10P: toNegLog10P(bonferroniP),
      dash: 'dot',
      color: '#a1a1aa'
    }
  ];

  return {
    points,
    causalPoints,
    ticks,
    thresholdLines,
    maxNegLog10P,
    totalVariants,
    bonferroniThresholdP: bonferroniP
  };
}
