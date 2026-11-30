/**
 * src/lib/statistics/inference.ts
 *
 * Client-side GWAS ML Association Inference Engine & Curated Input/Output Examples.
 * Implements:
 * 1. Covariate-Adjusted Linear Regressor via Frisch-Waugh-Lovell (FWL) Orthogonal Projection
 * 2. Covariate-Adjusted Logistic Classifier via IRLS / Newton-Raphson with Cholesky Solve
 * 3. ML Evaluation Metrics (RMSE, MAE, R2, Accuracy, ROC-AUC, F1, Log-Loss, Confusion Matrix)
 * 4. Curated Positive & Negative Input -> Output examples
 */

import { standardNormalPValue, studentTPValue } from './distributions';
import { computeOddsRatioCI } from './gwas';
import { toNegLog10P } from '../data/parsers';

export type InferenceModelType = 'linear' | 'logistic';

export type InferenceStatusCode =
  | 'OK'
  | 'CONSTANT_GENOTYPE'
  | 'COLLINEAR_GENOTYPE'
  | 'SEPARATION'
  | 'NON_CONVERGENCE'
  | 'INSUFFICIENT_SAMPLES'
  | 'INVALID_INPUT';

export interface InferenceSampleRow {
  sampleId: string;
  genotype: number; // 0, 1, or 2 (dosage in [0, 2])
  phenotype: number; // Continuous for linear; 0 or 1 for logistic
  cov1: number; // e.g., age_z / PC1
  cov2: number; // e.g., sex (0/1) or PC2
}

export interface LinearInferenceIntermediates {
  df: number;
  sgg: number;
  sgy: number;
  syy: number;
  sse: number;
  rSquared: number;
  fullR2: number;
  rmse: number;
  mae: number;
  predictedValues: number[];
  residualizedGenotype: number[];
  residualizedPhenotype: number[];
}

export interface IrlsIterationStep {
  iteration: number;
  beta: number;
  logLikelihood: number;
  stepNorm: number;
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface LogisticInferenceIntermediates {
  iterations: number;
  converged: boolean;
  oddsRatio: number;
  orCiLower: number;
  orCiUpper: number;
  finalLogLikelihood: number;
  accuracy: number;
  rocAuc: number;
  logLoss: number;
  precision: number;
  recall: number;
  f1Score: number;
  confusionMatrix: ConfusionMatrix;
  predictedProbabilities: number[];
  iterationTrace: IrlsIterationStep[];
}

export interface GwasInferenceOutput {
  model: InferenceModelType;
  status: InferenceStatusCode;
  statusMessage: string;
  sampleCount: number;
  covariateCount: number;
  adjustCovariates: boolean;
  beta: number;
  standardError: number;
  statistic: number; // t-stat for linear, Wald z-stat for logistic
  pValue: number;
  negLog10P: number;
  confidencePct: number;
  maf: number;
  linearDetails?: LinearInferenceIntermediates;
  logisticDetails?: LogisticInferenceIntermediates;
}

export interface InferencePresetExample {
  id: string;
  title: string;
  polarity: 'positive' | 'negative' | 'edge';
  badge: string;
  model: InferenceModelType;
  adjustCovariates: boolean;
  variantId: string;
  chromosome: string;
  position: number;
  refAlt: string;
  description: string;
  expectedTakeaway: string;
  samples: InferenceSampleRow[];
}

/**
 * Compute Minor Allele Frequency (MAF) from a dosage vector g in [0, 2].
 */
export function computeSampleMaf(genotypes: number[]): number {
  if (genotypes.length === 0) return 0;
  const meanDosage = genotypes.reduce((acc, v) => acc + v, 0) / genotypes.length;
  const p = Math.max(0, Math.min(1, meanDosage / 2));
  return Math.min(p, 1 - p);
}

/**
 * Orthonormalize columns of matrix Z (N x P) via Modified Gram-Schmidt.
 */
function orthonormalizeColumns(columns: number[][]): number[][] {
  const n = columns[0]?.length ?? 0;
  const qCols: number[][] = [];

  for (const col of columns) {
    const v = [...col];
    for (const q of qCols) {
      let dot = 0;
      for (let i = 0; i < n; i++) dot += q[i] * v[i];
      for (let i = 0; i < n; i++) v[i] -= dot * q[i];
    }
    let normSq = 0;
    for (let i = 0; i < n; i++) normSq += v[i] * v[i];
    const norm = Math.sqrt(normSq);
    if (norm > 1e-10) {
      qCols.push(v.map((x) => x / norm));
    }
  }
  return qCols;
}

/**
 * Project vector x onto the orthogonal complement of orthonormal basis Q:
 * x_res = x - Q (Q^T x)
 */
function residualizeVector(x: number[], qCols: number[][]): number[] {
  const n = x.length;
  const res = [...x];
  for (const q of qCols) {
    let dot = 0;
    for (let i = 0; i < n; i++) dot += q[i] * res[i];
    for (let i = 0; i < n; i++) res[i] -= dot * q[i];
  }
  return res;
}

/**
 * Compute exact ROC-AUC via pairwise concordance (Mann-Whitney U statistic).
 */
function computeRocAuc(yTrue: number[], probs: number[]): number {
  const posIndices: number[] = [];
  const negIndices: number[] = [];
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] >= 0.5) posIndices.push(i);
    else negIndices.push(i);
  }
  if (posIndices.length === 0 || negIndices.length === 0) return 0.5;

  let wins = 0;
  for (const pi of posIndices) {
    for (const ni of negIndices) {
      if (probs[pi] > probs[ni]) wins += 1;
      else if (probs[pi] === probs[ni]) wins += 0.5;
    }
  }
  return wins / (posIndices.length * negIndices.length);
}

/**
 * Run Covariate-Adjusted Linear GWAS Regressor using FWL Orthogonal Projection.
 */
export function runLinearGwasInference(
  samples: InferenceSampleRow[],
  adjustCovariates = true
): GwasInferenceOutput {
  const n = samples.length;
  const baseFail = (
    status: InferenceStatusCode,
    statusMessage: string,
    covCount: number,
    maf = 0
  ): GwasInferenceOutput => ({
    model: 'linear',
    status,
    statusMessage,
    sampleCount: n,
    covariateCount: covCount,
    adjustCovariates,
    beta: NaN,
    standardError: NaN,
    statistic: NaN,
    pValue: NaN,
    negLog10P: NaN,
    confidencePct: 0,
    maf,
  });

  if (n < 5) {
    return baseFail('INSUFFICIENT_SAMPLES', 'At least 5 samples are required for linear inference.', adjustCovariates ? 2 : 0);
  }

  const g = samples.map((s) => s.genotype);
  const y = samples.map((s) => s.phenotype);
  const maf = computeSampleMaf(g);

  if (g.some((v) => !Number.isFinite(v)) || y.some((v) => !Number.isFinite(v))) {
    return baseFail('INVALID_INPUT', 'Non-finite genotype or phenotype values detected.', adjustCovariates ? 2 : 0, maf);
  }

  const gMean = g.reduce((a, b) => a + b, 0) / n;
  const gVar = g.reduce((a, b) => a + (b - gMean) ** 2, 0);
  if (gVar < 1e-12) {
    return baseFail('CONSTANT_GENOTYPE', 'Genotype vector has zero variance (monomorphic variant).', adjustCovariates ? 2 : 0, maf);
  }

  // Nuisance matrix Z = [1_N, C]
  const zCols: number[][] = [new Array<number>(n).fill(1)];
  if (adjustCovariates) {
    zCols.push(samples.map((s) => s.cov1));
    zCols.push(samples.map((s) => s.cov2));
  }

  const qCols = orthonormalizeColumns(zCols);
  const df = n - qCols.length - 1;
  if (df <= 0) {
    return baseFail('INSUFFICIENT_SAMPLES', `Residual degrees of freedom (${df}) <= 0.`, qCols.length - 1, maf);
  }

  const yRes = residualizeVector(y, qCols);
  const gRes = residualizeVector(g, qCols);

  let sgg = 0;
  let sgy = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    sgg += gRes[i] * gRes[i];
    sgy += gRes[i] * yRes[i];
    syy += yRes[i] * yRes[i];
  }

  if (sgg < 1e-12) {
    return baseFail('COLLINEAR_GENOTYPE', 'Genotype is collinear with intercept/covariates after FWL projection.', qCols.length - 1, maf);
  }

  const beta = sgy / sgg;
  const sse = Math.max(0, syy - (sgy * sgy) / sgg);
  const sigma2 = sse / df;
  const standardError = Math.sqrt(sigma2 / sgg);
  const tStat = standardError > 0 ? beta / standardError : 0;
  const pValue = studentTPValue(tStat, df);
  const rSquared = syy > 0 ? Math.max(0, Math.min(1, (sgy * sgy) / (sgg * syy))) : 0;

  // Full-model predictions y_hat = y - (y_res - beta * g_res)
  const predictedValues = y.map((yi, i) => yi - (yRes[i] - beta * gRes[i]));
  let absErrSum = 0;
  for (let i = 0; i < n; i++) {
    absErrSum += Math.abs(y[i] - predictedValues[i]);
  }
  const rmse = Math.sqrt(sse / n);
  const mae = absErrSum / n;

  const yMean = y.reduce((a, b) => a + b, 0) / n;
  const tss = y.reduce((a, yi) => a + (yi - yMean) ** 2, 0);
  const fullR2 = tss > 0 ? Math.max(0, Math.min(1, 1 - sse / tss)) : 0;

  return {
    model: 'linear',
    status: 'OK',
    statusMessage: 'FWL Linear Regressor converged cleanly.',
    sampleCount: n,
    covariateCount: qCols.length - 1,
    adjustCovariates,
    beta,
    standardError,
    statistic: tStat,
    pValue,
    negLog10P: toNegLog10P(pValue),
    confidencePct: Math.max(0, Math.min(99.99, (1 - pValue) * 100)),
    maf,
    linearDetails: {
      df,
      sgg,
      sgy,
      syy,
      sse,
      rSquared,
      fullR2,
      rmse,
      mae,
      predictedValues,
      residualizedGenotype: gRes,
      residualizedPhenotype: yRes,
    },
  };
}

/**
 * Solve symmetric positive-definite linear system A x = b via Cholesky decomposition A = L L^T.
 */
function choleskySolveWithLastVariance(
  A: number[][],
  b: number[]
): { x: number[]; lastParamVariance: number } | null {
  const p = b.length;
  const L: number[][] = Array.from({ length: p }, () => new Array<number>(p).fill(0));

  for (let i = 0; i < p; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = A[i][j];
      for (let k = 0; k < j; k++) {
        sum -= L[i][k] * L[j][k];
      }
      if (i === j) {
        if (sum <= 1e-14 || !Number.isFinite(sum)) return null;
        L[i][j] = Math.sqrt(sum);
      } else {
        L[i][j] = sum / L[j][j];
      }
    }
  }

  const y = new Array<number>(p).fill(0);
  for (let i = 0; i < p; i++) {
    let sum = b[i];
    for (let k = 0; k < i; k++) sum -= L[i][k] * y[k];
    y[i] = sum / L[i][i];
  }

  const x = new Array<number>(p).fill(0);
  for (let i = p - 1; i >= 0; i--) {
    let sum = y[i];
    for (let k = i + 1; k < p; k++) sum -= L[k][i] * x[k];
    x[i] = sum / L[i][i];
  }

  const lastDiag = L[p - 1][p - 1];
  const lastParamVariance = 1.0 / (lastDiag * lastDiag);

  return { x, lastParamVariance };
}

function softplus(eta: number): number {
  if (eta > 30) return eta;
  if (eta < -30) return Math.exp(eta);
  return Math.log1p(Math.exp(eta));
}

function sigmoid(eta: number): number {
  if (eta >= 0) {
    const z = Math.exp(-eta);
    return 1 / (1 + z);
  }
  const z = Math.exp(eta);
  return z / (1 + z);
}

/**
 * Run Covariate-Adjusted Logistic GWAS Classifier using IRLS / Newton-Raphson with Cholesky Solve.
 */
export function runLogisticGwasInference(
  samples: InferenceSampleRow[],
  adjustCovariates = true,
  maxIterations = 25
): GwasInferenceOutput {
  const n = samples.length;
  const covCount = adjustCovariates ? 2 : 0;
  const baseFail = (
    status: InferenceStatusCode,
    statusMessage: string,
    maf = 0
  ): GwasInferenceOutput => ({
    model: 'logistic',
    status,
    statusMessage,
    sampleCount: n,
    covariateCount: covCount,
    adjustCovariates,
    beta: NaN,
    standardError: NaN,
    statistic: NaN,
    pValue: NaN,
    negLog10P: NaN,
    confidencePct: 0,
    maf,
  });

  if (n < 6) {
    return baseFail('INSUFFICIENT_SAMPLES', 'At least 6 samples are required for logistic IRLS inference.');
  }

  const g = samples.map((s) => s.genotype);
  const y = samples.map((s) => (s.phenotype >= 0.5 ? 1 : 0));
  const maf = computeSampleMaf(g);

  const gMean = g.reduce((a, b) => a + b, 0) / n;
  const gVar = g.reduce((a, b) => a + (b - gMean) ** 2, 0);
  if (gVar < 1e-12) {
    return baseFail('CONSTANT_GENOTYPE', 'Genotype vector has zero variance (monomorphic variant).', maf);
  }

  const cases = y.reduce<number>((a, b) => a + b, 0);
  if (cases === 0 || cases === n) {
    return baseFail('SEPARATION', 'Binary phenotype has zero variance (all cases or all controls).', maf);
  }

  const X: number[][] = samples.map((s) =>
    adjustCovariates ? [1, s.cov1, s.cov2, s.genotype] : [1, s.genotype]
  );
  const p = X[0].length;
  let theta = new Array<number>(p).fill(0);
  const pBar = cases / n;
  theta[0] = Math.log(pBar / (1 - pBar));

  const computeLogLik = (params: number[]): number => {
    let ll = 0;
    for (let i = 0; i < n; i++) {
      let eta = 0;
      for (let j = 0; j < p; j++) eta += X[i][j] * params[j];
      ll += y[i] * eta - softplus(eta);
    }
    return ll;
  };

  let currentLL = computeLogLik(theta);
  const trace: IrlsIterationStep[] = [
    { iteration: 0, beta: theta[p - 1], logLikelihood: currentLL, stepNorm: 0 },
  ];

  let converged = false;
  let iterUsed = 0;

  for (let iter = 1; iter <= maxIterations; iter++) {
    iterUsed = iter;
    const grad = new Array<number>(p).fill(0);
    const fisher: number[][] = Array.from({ length: p }, () => new Array<number>(p).fill(0));

    for (let i = 0; i < n; i++) {
      let eta = 0;
      for (let j = 0; j < p; j++) eta += X[i][j] * theta[j];
      const mu = sigmoid(eta);
      const w = Math.max(mu * (1 - mu), 1e-12);
      const r = y[i] - mu;

      for (let j = 0; j < p; j++) {
        grad[j] += X[i][j] * r;
        for (let k = 0; k <= j; k++) {
          fisher[j][k] += w * X[i][j] * X[i][k];
        }
      }
    }
    for (let j = 0; j < p; j++) {
      for (let k = j + 1; k < p; k++) {
        fisher[j][k] = fisher[k][j];
      }
    }

    const solved = choleskySolveWithLastVariance(fisher, grad);
    if (!solved) {
      return baseFail('SEPARATION', 'Fisher information matrix became singular (quasi-complete separation).', maf);
    }

    const delta = solved.x;
    let stepScale = 1.0;
    let nextTheta = theta.map((t, j) => t + stepScale * delta[j]);
    let nextLL = computeLogLik(nextTheta);

    for (let bt = 0; bt < 10 && nextLL < currentLL - 1e-10; bt++) {
      stepScale *= 0.5;
      nextTheta = theta.map((t, j) => t + stepScale * delta[j]);
      nextLL = computeLogLik(nextTheta);
    }

    const stepNorm = Math.sqrt(delta.reduce((acc, d) => acc + (stepScale * d) ** 2, 0));
    theta = nextTheta;
    currentLL = nextLL;

    trace.push({
      iteration: iter,
      beta: theta[p - 1],
      logLikelihood: currentLL,
      stepNorm,
    });

    if (Math.abs(theta[p - 1]) > 15) {
      return baseFail('SEPARATION', 'Effect estimate diverged (|beta| > 15), indicating complete separation.', maf);
    }

    if (stepNorm < 1e-8) {
      converged = true;
      break;
    }
  }

  const finalFisher: number[][] = Array.from({ length: p }, () => new Array<number>(p).fill(0));
  const probs = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    let eta = 0;
    for (let j = 0; j < p; j++) eta += X[i][j] * theta[j];
    const mu = sigmoid(eta);
    probs[i] = mu;
    const w = Math.max(mu * (1 - mu), 1e-12);
    for (let j = 0; j < p; j++) {
      for (let k = 0; k <= j; k++) {
        finalFisher[j][k] += w * X[i][j] * X[i][k];
      }
    }
  }
  for (let j = 0; j < p; j++) {
    for (let k = j + 1; k < p; k++) {
      finalFisher[j][k] = finalFisher[k][j];
    }
  }

  const finalSolve = choleskySolveWithLastVariance(finalFisher, new Array<number>(p).fill(0));
  if (!finalSolve) {
    return baseFail('SEPARATION', 'Final Fisher information matrix is singular.', maf);
  }

  const beta = theta[p - 1];
  const standardError = Math.sqrt(finalSolve.lastParamVariance);
  const zStat = standardError > 0 ? beta / standardError : 0;
  const pValue = standardNormalPValue(zStat);
  const orCi = computeOddsRatioCI(beta, standardError, 0.95);

  // ML Binary Classification Metrics
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  let logLossSum = 0;
  for (let i = 0; i < n; i++) {
    const pred = probs[i] >= 0.5 ? 1 : 0;
    if (y[i] === 1 && pred === 1) tp++;
    else if (y[i] === 0 && pred === 1) fp++;
    else if (y[i] === 0 && pred === 0) tn++;
    else fn++;

    const pClamped = Math.max(1e-15, Math.min(1 - 1e-15, probs[i]));
    logLossSum -= y[i] * Math.log(pClamped) + (1 - y[i]) * Math.log(1 - pClamped);
  }

  const accuracy = (tp + tn) / n;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1Score = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const rocAuc = computeRocAuc(y, probs);
  const logLoss = logLossSum / n;

  return {
    model: 'logistic',
    status: converged ? 'OK' : 'NON_CONVERGENCE',
    statusMessage: converged
      ? `IRLS Logistic Classifier converged in ${iterUsed} iterations.`
      : `IRLS reached max iterations (${maxIterations}) without full convergence.`,
    sampleCount: n,
    covariateCount: covCount,
    adjustCovariates,
    beta,
    standardError,
    statistic: zStat,
    pValue,
    negLog10P: toNegLog10P(pValue),
    confidencePct: Math.max(0, Math.min(99.99, (1 - pValue) * 100)),
    maf,
    logisticDetails: {
      iterations: iterUsed,
      converged,
      oddsRatio: orCi.or,
      orCiLower: orCi.lower,
      orCiUpper: orCi.upper,
      finalLogLikelihood: currentLL,
      accuracy,
      rocAuc,
      logLoss,
      precision,
      recall,
      f1Score,
      confusionMatrix: { tp, fp, tn, fn },
      predictedProbabilities: probs,
      iterationTrace: trace,
    },
  };
}

/**
 * Curated Positive & Negative Input -> Output examples.
 * Every non-edge preset is verified to converge cleanly with finite metrics.
 */
export const INFERENCE_PRESET_EXAMPLES: InferencePresetExample[] = [
  {
    id: 'linear-positive-risk',
    title: 'Positive Risk Association (Linear Regressor)',
    polarity: 'positive',
    badge: 'Positive · Linear Risk (β > 0)',
    model: 'linear',
    adjustCovariates: true,
    variantId: 'rs_pos_linear_1059',
    chromosome: '3',
    position: 148000,
    refAlt: 'A / G',
    description:
      'Positive risk allele (N=24) that increases quantitative trait y by ~+0.64 per allele dosage after adjusting for covariates C1 and C2.',
    expectedTakeaway:
      'Model predicts POSITIVE RISK ASSOCIATION (β > 0, high R², p < 1e-6).',
    samples: [
      { sampleId: 'S01', genotype: 0, phenotype: 0.72, cov1: -1.10, cov2: 0 },
      { sampleId: 'S02', genotype: 0, phenotype: 1.05, cov1: 0.25, cov2: 0 },
      { sampleId: 'S03', genotype: 0, phenotype: 1.38, cov1: 0.85, cov2: 1 },
      { sampleId: 'S04', genotype: 0, phenotype: 0.89, cov1: -0.45, cov2: 0 },
      { sampleId: 'S05', genotype: 0, phenotype: 1.44, cov1: 1.15, cov2: 1 },
      { sampleId: 'S06', genotype: 0, phenotype: 0.95, cov1: -0.15, cov2: 0 },
      { sampleId: 'S07', genotype: 0, phenotype: 1.18, cov1: 0.40, cov2: 1 },
      { sampleId: 'S08', genotype: 0, phenotype: 0.81, cov1: -0.70, cov2: 0 },
      { sampleId: 'S09', genotype: 1, phenotype: 1.62, cov1: -0.35, cov2: 1 },
      { sampleId: 'S10', genotype: 1, phenotype: 1.88, cov1: 0.95, cov2: 0 },
      { sampleId: 'S11', genotype: 1, phenotype: 1.49, cov1: -0.80, cov2: 0 },
      { sampleId: 'S12', genotype: 1, phenotype: 2.02, cov1: 1.20, cov2: 1 },
      { sampleId: 'S13', genotype: 1, phenotype: 1.71, cov1: 0.15, cov2: 1 },
      { sampleId: 'S14', genotype: 1, phenotype: 1.54, cov1: -0.50, cov2: 0 },
      { sampleId: 'S15', genotype: 1, phenotype: 1.91, cov1: 0.65, cov2: 1 },
      { sampleId: 'S16', genotype: 1, phenotype: 1.65, cov1: 0.05, cov2: 0 },
      { sampleId: 'S17', genotype: 2, phenotype: 2.34, cov1: -0.20, cov2: 1 },
      { sampleId: 'S18', genotype: 2, phenotype: 2.61, cov1: 0.90, cov2: 1 },
      { sampleId: 'S19', genotype: 2, phenotype: 2.18, cov1: -0.95, cov2: 0 },
      { sampleId: 'S20', genotype: 2, phenotype: 2.48, cov1: 0.45, cov2: 1 },
      { sampleId: 'S21', genotype: 2, phenotype: 2.29, cov1: -0.10, cov2: 0 },
      { sampleId: 'S22', genotype: 2, phenotype: 2.75, cov1: 1.35, cov2: 1 },
      { sampleId: 'S23', genotype: 1, phenotype: 1.77, cov1: 0.30, cov2: 0 },
      { sampleId: 'S24', genotype: 0, phenotype: 1.12, cov1: 0.10, cov2: 1 },
    ],
  },
  {
    id: 'logistic-positive-risk',
    title: 'Positive Risk Variant (Logistic Classifier)',
    polarity: 'positive',
    badge: 'Positive · Logistic Risk (OR > 1)',
    model: 'logistic',
    adjustCovariates: true,
    variantId: 'rs_pos_logistic_risk',
    chromosome: '7',
    position: 134000,
    refAlt: 'T / C',
    description:
      'Case-control cohort (N=24, 12 cases / 12 controls) where higher alternate allele dosage increases disease risk (OR > 1) with realistic sample overlap.',
    expectedTakeaway:
      'IRLS classifier converges cleanly with β > 0, OR > 1, ROC-AUC > 0.80, and zero separation.',
    samples: [
      { sampleId: 'S01', genotype: 0, phenotype: 0, cov1: -0.80, cov2: 0 },
      { sampleId: 'S02', genotype: 0, phenotype: 0, cov1: 0.40, cov2: 1 },
      { sampleId: 'S03', genotype: 0, phenotype: 0, cov1: -0.20, cov2: 0 },
      { sampleId: 'S04', genotype: 0, phenotype: 1, cov1: 0.90, cov2: 1 },
      { sampleId: 'S05', genotype: 0, phenotype: 0, cov1: -1.10, cov2: 0 },
      { sampleId: 'S06', genotype: 0, phenotype: 0, cov1: 0.15, cov2: 1 },
      { sampleId: 'S07', genotype: 0, phenotype: 1, cov1: -0.45, cov2: 0 },
      { sampleId: 'S08', genotype: 0, phenotype: 0, cov1: 0.60, cov2: 1 },
      { sampleId: 'S09', genotype: 1, phenotype: 0, cov1: -0.50, cov2: 0 },
      { sampleId: 'S10', genotype: 1, phenotype: 1, cov1: 0.75, cov2: 1 },
      { sampleId: 'S11', genotype: 1, phenotype: 0, cov1: 0.25, cov2: 0 },
      { sampleId: 'S12', genotype: 1, phenotype: 1, cov1: -0.35, cov2: 1 },
      { sampleId: 'S13', genotype: 1, phenotype: 1, cov1: 0.55, cov2: 0 },
      { sampleId: 'S14', genotype: 1, phenotype: 0, cov1: -0.95, cov2: 1 },
      { sampleId: 'S15', genotype: 1, phenotype: 1, cov1: 0.10, cov2: 1 },
      { sampleId: 'S16', genotype: 1, phenotype: 0, cov1: 0.30, cov2: 0 },
      { sampleId: 'S17', genotype: 2, phenotype: 1, cov1: -0.60, cov2: 0 },
      { sampleId: 'S18', genotype: 2, phenotype: 1, cov1: 0.85, cov2: 1 },
      { sampleId: 'S19', genotype: 2, phenotype: 1, cov1: -0.15, cov2: 1 },
      { sampleId: 'S20', genotype: 2, phenotype: 0, cov1: -0.70, cov2: 0 },
      { sampleId: 'S21', genotype: 2, phenotype: 1, cov1: 0.45, cov2: 0 },
      { sampleId: 'S22', genotype: 2, phenotype: 1, cov1: 1.05, cov2: 1 },
      { sampleId: 'S23', genotype: 2, phenotype: 1, cov1: -0.25, cov2: 0 },
      { sampleId: 'S24', genotype: 2, phenotype: 1, cov1: 0.20, cov2: 1 },
    ],
  },
  {
    id: 'linear-negative-protective',
    title: 'Negative / Protective Effect (Linear Regressor)',
    polarity: 'negative',
    badge: 'Negative · Linear Effect (β < 0)',
    model: 'linear',
    adjustCovariates: true,
    variantId: 'rs_neg_linear_0526',
    chromosome: '20',
    position: 123000,
    refAlt: 'C / T',
    description:
      'Protective allele (N=24) with negative effect direction: each alternate allele lowers trait y by ~-0.61 SD.',
    expectedTakeaway:
      'Model predicts NEGATIVE / PROTECTIVE ASSOCIATION (β < 0, low RMSE, high confidence).',
    samples: [
      { sampleId: 'S01', genotype: 0, phenotype: 2.15, cov1: -0.90, cov2: 0 },
      { sampleId: 'S02', genotype: 0, phenotype: 2.48, cov1: 0.30, cov2: 1 },
      { sampleId: 'S03', genotype: 0, phenotype: 2.62, cov1: 0.80, cov2: 1 },
      { sampleId: 'S04', genotype: 0, phenotype: 2.24, cov1: -0.45, cov2: 0 },
      { sampleId: 'S05', genotype: 0, phenotype: 2.55, cov1: 0.65, cov2: 0 },
      { sampleId: 'S06', genotype: 0, phenotype: 2.31, cov1: -0.15, cov2: 1 },
      { sampleId: 'S07', genotype: 0, phenotype: 2.41, cov1: 0.20, cov2: 0 },
      { sampleId: 'S08', genotype: 0, phenotype: 2.19, cov1: -0.75, cov2: 1 },
      { sampleId: 'S09', genotype: 1, phenotype: 1.68, cov1: -0.30, cov2: 1 },
      { sampleId: 'S10', genotype: 1, phenotype: 1.92, cov1: 0.85, cov2: 0 },
      { sampleId: 'S11', genotype: 1, phenotype: 1.54, cov1: -0.80, cov2: 0 },
      { sampleId: 'S12', genotype: 1, phenotype: 2.05, cov1: 1.10, cov2: 1 },
      { sampleId: 'S13', genotype: 1, phenotype: 1.76, cov1: 0.15, cov2: 1 },
      { sampleId: 'S14', genotype: 1, phenotype: 1.61, cov1: -0.55, cov2: 0 },
      { sampleId: 'S15', genotype: 1, phenotype: 1.88, cov1: 0.50, cov2: 1 },
      { sampleId: 'S16', genotype: 1, phenotype: 1.72, cov1: 0.05, cov2: 0 },
      { sampleId: 'S17', genotype: 2, phenotype: 1.12, cov1: -0.25, cov2: 1 },
      { sampleId: 'S18', genotype: 2, phenotype: 1.38, cov1: 0.90, cov2: 1 },
      { sampleId: 'S19', genotype: 2, phenotype: 0.96, cov1: -0.95, cov2: 0 },
      { sampleId: 'S20', genotype: 2, phenotype: 1.24, cov1: 0.45, cov2: 1 },
      { sampleId: 'S21', genotype: 2, phenotype: 1.08, cov1: -0.10, cov2: 0 },
      { sampleId: 'S22', genotype: 2, phenotype: 1.44, cov1: 1.25, cov2: 1 },
      { sampleId: 'S23', genotype: 1, phenotype: 1.81, cov1: 0.35, cov2: 0 },
      { sampleId: 'S24', genotype: 0, phenotype: 2.35, cov1: 0.10, cov2: 1 },
    ],
  },
  {
    id: 'logistic-negative-protective',
    title: 'Negative / Protective Variant (Logistic Classifier)',
    polarity: 'negative',
    badge: 'Negative · Logistic Protective (OR < 1)',
    model: 'logistic',
    adjustCovariates: true,
    variantId: 'rs_neg_logistic_0334',
    chromosome: '4',
    position: 115000,
    refAlt: 'C / T',
    description:
      'Case-control cohort (N=24, 12 cases / 12 controls) where alternate allele reduces disease odds (OR < 1), with overlapping covariate distributions for stable IRLS convergence.',
    expectedTakeaway:
      'Converges in ~4 IRLS iterations with β < 0, OR < 1, and finite Wald z & ROC-AUC.',
    samples: [
      { sampleId: 'S01', genotype: 0, phenotype: 1, cov1: -0.60, cov2: 0 },
      { sampleId: 'S02', genotype: 0, phenotype: 1, cov1: 0.40, cov2: 1 },
      { sampleId: 'S03', genotype: 0, phenotype: 1, cov1: -0.20, cov2: 0 },
      { sampleId: 'S04', genotype: 0, phenotype: 0, cov1: 0.85, cov2: 1 },
      { sampleId: 'S05', genotype: 0, phenotype: 1, cov1: -0.95, cov2: 0 },
      { sampleId: 'S06', genotype: 0, phenotype: 1, cov1: 0.15, cov2: 1 },
      { sampleId: 'S07', genotype: 0, phenotype: 1, cov1: -0.35, cov2: 0 },
      { sampleId: 'S08', genotype: 0, phenotype: 1, cov1: 0.55, cov2: 1 },
      { sampleId: 'S09', genotype: 1, phenotype: 1, cov1: 0.70, cov2: 1 },
      { sampleId: 'S10', genotype: 1, phenotype: 0, cov1: -0.45, cov2: 0 },
      { sampleId: 'S11', genotype: 1, phenotype: 0, cov1: -0.80, cov2: 1 },
      { sampleId: 'S12', genotype: 1, phenotype: 1, cov1: 0.25, cov2: 0 },
      { sampleId: 'S13', genotype: 1, phenotype: 0, cov1: 0.10, cov2: 0 },
      { sampleId: 'S14', genotype: 1, phenotype: 1, cov1: 0.90, cov2: 1 },
      { sampleId: 'S15', genotype: 1, phenotype: 0, cov1: -0.55, cov2: 1 },
      { sampleId: 'S16', genotype: 1, phenotype: 1, cov1: -0.10, cov2: 0 },
      { sampleId: 'S17', genotype: 2, phenotype: 0, cov1: -0.30, cov2: 0 },
      { sampleId: 'S18', genotype: 2, phenotype: 0, cov1: 0.75, cov2: 1 },
      { sampleId: 'S19', genotype: 2, phenotype: 0, cov1: 0.45, cov2: 0 },
      { sampleId: 'S20', genotype: 2, phenotype: 1, cov1: -0.85, cov2: 1 },
      { sampleId: 'S21', genotype: 2, phenotype: 0, cov1: 0.05, cov2: 1 },
      { sampleId: 'S22', genotype: 2, phenotype: 0, cov1: 1.10, cov2: 1 },
      { sampleId: 'S23', genotype: 2, phenotype: 0, cov1: -0.50, cov2: 0 },
      { sampleId: 'S24', genotype: 2, phenotype: 0, cov1: 0.30, cov2: 0 },
    ],
  },
  {
    id: 'null-no-association',
    title: 'Negative / Null Variant (No Association)',
    polarity: 'negative',
    badge: 'Negative · Null Class (p > 0.20)',
    model: 'linear',
    adjustCovariates: true,
    variantId: 'rs_null_bg_0001',
    chromosome: '1',
    position: 100000,
    refAlt: 'G / A',
    description:
      'Negative control variant with no true genetic signal; phenotype variation is driven by covariates C1, C2 and random noise.',
    expectedTakeaway:
      'Model predicts NO ASSOCIATION (β ≈ 0, p > 0.20, low confidence).',
    samples: [
      { sampleId: 'S01', genotype: 0, phenotype: 0.65, cov1: -1.20, cov2: 0 },
      { sampleId: 'S02', genotype: 0, phenotype: 1.15, cov1: 0.30, cov2: 1 },
      { sampleId: 'S03', genotype: 0, phenotype: 1.42, cov1: 0.90, cov2: 1 },
      { sampleId: 'S04', genotype: 0, phenotype: 0.91, cov1: -0.40, cov2: 0 },
      { sampleId: 'S05', genotype: 0, phenotype: 1.28, cov1: 0.75, cov2: 0 },
      { sampleId: 'S06', genotype: 0, phenotype: 0.84, cov1: -0.60, cov2: 1 },
      { sampleId: 'S07', genotype: 1, phenotype: 0.78, cov1: -0.85, cov2: 0 },
      { sampleId: 'S08', genotype: 1, phenotype: 1.36, cov1: 0.80, cov2: 1 },
      { sampleId: 'S09', genotype: 1, phenotype: 1.04, cov1: 0.10, cov2: 0 },
      { sampleId: 'S10', genotype: 1, phenotype: 1.22, cov1: 0.50, cov2: 1 },
      { sampleId: 'S11', genotype: 1, phenotype: 0.92, cov1: -0.30, cov2: 0 },
      { sampleId: 'S12', genotype: 1, phenotype: 1.45, cov1: 1.10, cov2: 1 },
      { sampleId: 'S13', genotype: 2, phenotype: 0.88, cov1: -0.55, cov2: 0 },
      { sampleId: 'S14', genotype: 2, phenotype: 1.33, cov1: 0.70, cov2: 1 },
      { sampleId: 'S15', genotype: 2, phenotype: 1.09, cov1: 0.20, cov2: 0 },
      { sampleId: 'S16', genotype: 2, phenotype: 0.97, cov1: -0.25, cov2: 1 },
      { sampleId: 'S17', genotype: 0, phenotype: 1.12, cov1: 0.35, cov2: 0 },
      { sampleId: 'S18', genotype: 1, phenotype: 1.01, cov1: -0.05, cov2: 1 },
      { sampleId: 'S19', genotype: 2, phenotype: 1.24, cov1: 0.60, cov2: 0 },
      { sampleId: 'S20', genotype: 0, phenotype: 0.74, cov1: -0.95, cov2: 1 },
    ],
  },
  {
    id: 'edge-constant-genotype',
    title: 'Edge Case: Monomorphic Genotype',
    polarity: 'edge',
    badge: 'Guardrail · CONSTANT_GENOTYPE',
    model: 'linear',
    adjustCovariates: true,
    variantId: 'rs_edge_monomorphic',
    chromosome: '22',
    position: 164000,
    refAlt: 'T / C',
    description:
      'All cohort samples carry homozygous reference dosage (g = 0). Verifies the ML pipeline zero-variance feature guardrail.',
    expectedTakeaway:
      'Safely halts with CONSTANT_GENOTYPE instead of emitting unstable weights.',
    samples: [
      { sampleId: 'S01', genotype: 0, phenotype: 0.95, cov1: -0.50, cov2: 0 },
      { sampleId: 'S02', genotype: 0, phenotype: 1.12, cov1: 0.20, cov2: 1 },
      { sampleId: 'S03', genotype: 0, phenotype: 1.30, cov1: 0.80, cov2: 0 },
      { sampleId: 'S04', genotype: 0, phenotype: 0.85, cov1: -0.70, cov2: 1 },
      { sampleId: 'S05', genotype: 0, phenotype: 1.04, cov1: 0.10, cov2: 0 },
      { sampleId: 'S06', genotype: 0, phenotype: 1.21, cov1: 0.45, cov2: 1 },
      { sampleId: 'S07', genotype: 0, phenotype: 0.90, cov1: -0.30, cov2: 0 },
      { sampleId: 'S08', genotype: 0, phenotype: 1.18, cov1: 0.60, cov2: 1 },
    ],
  },
];
