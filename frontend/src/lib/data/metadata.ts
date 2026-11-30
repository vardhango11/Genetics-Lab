/**
 * src/lib/data/metadata.ts
 *
 * Scientific presentation metadata utilities.
 * Prepares labels, tooltips, source attributions, and disclaimers for future UI components.
 */

import type { DataClassification, ExperimentalContext } from './types';

export interface ScientificBadge {
  label: string;
  classification: DataClassification;
  description: string;
  colorClass: string;
}

export function getClassificationBadge(classification: DataClassification): ScientificBadge {
  switch (classification) {
    case 'measured':
      return {
        label: 'MEASURED',
        classification,
        description: 'Empirical hardware measurement recorded on NVIDIA RTX 2000 Ada Generation GPU.',
        colorClass: 'text-neutral-100 bg-neutral-800 border-neutral-700'
      };
    case 'calculated':
      return {
        label: 'CALCULATED',
        classification,
        description: 'Statistically derived value computed directly from empirical measurements or reference equations.',
        colorClass: 'text-neutral-300 bg-neutral-900 border-neutral-800'
      };
    case 'metadata':
      return {
        label: 'METADATA',
        classification,
        description: 'Static configuration parameter, genomic coordinate, or experiment manifest record.',
        colorClass: 'text-neutral-400 bg-neutral-950 border-neutral-800'
      };
    case 'simulation_ground_truth':
      return {
        label: 'SIMULATION GROUND TRUTH',
        classification,
        description: 'Planted causal effect size or parameter from the synthetic genotype simulation design.',
        colorClass: 'text-neutral-200 bg-neutral-900 border-neutral-700'
      };
    case 'estimated':
      return {
        label: 'ESTIMATED',
        classification,
        description: 'Interpolated or modelled estimate based on empirical benchmark points.',
        colorClass: 'text-amber-400 bg-amber-950/40 border-amber-800/60'
      };
    case 'educational_demonstration':
      return {
        label: 'EDUCATIONAL DEMO',
        classification,
        description: 'Interactive client-side simulation for pedagogical demonstration only.',
        colorClass: 'text-neutral-300 bg-neutral-900 border-neutral-800'
      };
    case 'unavailable':
    default:
      return {
        label: 'UNAVAILABLE',
        classification: 'unavailable',
        description: 'Artifact was not retained or is not available in the laboratory run archive.',
        colorClass: 'text-neutral-500 bg-neutral-950 border-neutral-900'
      };
  }
}

export function getContextDisclaimer(context: ExperimentalContext): string {
  switch (context) {
    case 'laboratory_execution':
      return 'Measured during formal laboratory GPU evaluation on NVIDIA RTX 2000 Ada (sm_89, 16GB VRAM, CUDA 13.3).';
    case 'laboratory_summary':
      return 'Summary statistic derived from full laboratory GPU execution runs.';
    case 'development_prototype':
      return 'Development-stage prototype specification (N=1,024). Laboratory run evaluated expanded cohort N=2,048.';
    case 'simulation_ground_truth':
      return 'Synthetic genomic simulation ground truth. Does not contain real patient or human biological data.';
    case 'experimental_plan':
      return 'Experimental target specification designed prior to laboratory execution.';
    case 'runtime_configuration':
      return 'CUDA kernel hardware launch configuration snapshot.';
  }
}
