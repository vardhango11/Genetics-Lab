/**
 * src/pages/InferencePage.tsx
 *
 * Interactive GWAS ML Model Inference & Input/Output Examples Page.
 * Combines:
 * 1. Live client-side Linear Regressor (FWL) & Logistic Classifier (IRLS) inference
 *    with ML evaluation metrics (Accuracy, ROC-AUC, F1, Log-Loss, R2, RMSE, MAE, Confusion Matrix)
 * 2. Curated Positive & Negative Input -> Output examples
 * 3. Verified project-level Input -> Output examples from the N=2,048, M=1,221 dataset
 */

import React, { useState, useMemo } from 'react';
import { PageContainer, PageHeader, SectionHeading } from '@/components/layout/Primitives';
import { Card } from '@/components/ui/Card';
import { Badge } from '@/components/ui/Badge';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { getChartPalette } from '@/lib/charts/theme';
import { useTheme } from '@/lib/theme';
import { formatScientific } from '@/lib/statistics/formatting';
import {
  INFERENCE_PRESET_EXAMPLES,
  runLinearGwasInference,
  runLogisticGwasInference,
  type InferenceModelType,
  type InferenceSampleRow,
  type GwasInferenceOutput,
} from '@/lib/statistics/inference';
import {
  useLinearGWAS,
  useLogisticGWAS,
  useVariantsMetadata,
  useCausalVariants,
  useVariantQC,
} from '@/hooks/useData';
import {
  Play,
  RotateCcw,
  Sparkles,
  CheckCircle2,
  AlertTriangle,
  Search,
  ArrowRight,
  Database,
  FileCode2,
  Cpu,
} from 'lucide-react';

function samplesToCsv(samples: InferenceSampleRow[]): string {
  const header = 'sample_id,genotype,phenotype,cov1,cov2';
  const rows = samples.map(
    (s) => `${s.sampleId},${s.genotype},${s.phenotype},${s.cov1},${s.cov2}`
  );
  return [header, ...rows].join('\n');
}

function parseSamplesFromText(text: string): { samples: InferenceSampleRow[]; error: string | null } {
  const trimmed = text.trim();
  if (!trimmed) {
    return { samples: [], error: 'Input cannot be empty.' };
  }

  if (trimmed.startsWith('[')) {
    try {
      const parsed = JSON.parse(trimmed) as Array<Record<string, unknown>>;
      if (!Array.isArray(parsed) || parsed.length === 0) {
        return { samples: [], error: 'JSON must be a non-empty array of sample objects.' };
      }
      const rows: InferenceSampleRow[] = parsed.map((item, idx) => ({
        sampleId: String(item.sampleId ?? item.sample_id ?? `S${String(idx + 1).padStart(2, '0')}`),
        genotype: Number(item.genotype ?? item.g ?? 0),
        phenotype: Number(item.phenotype ?? item.y ?? 0),
        cov1: Number(item.cov1 ?? item.c1 ?? 0),
        cov2: Number(item.cov2 ?? item.c2 ?? 0),
      }));
      if (rows.some((r) => [r.genotype, r.phenotype, r.cov1, r.cov2].some((v) => !Number.isFinite(v)))) {
        return { samples: [], error: 'All numeric fields (genotype, phenotype, cov1, cov2) must be finite numbers.' };
      }
      return { samples: rows, error: null };
    } catch {
      return { samples: [], error: 'Invalid JSON syntax.' };
    }
  }

  const lines = trimmed
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  if (lines.length < 2) {
    return { samples: [], error: 'Provide a header row and at least 1 sample row.' };
  }

  const startIdx = lines[0].toLowerCase().includes('genotype') ? 1 : 0;
  const rows: InferenceSampleRow[] = [];

  for (let i = startIdx; i < lines.length; i++) {
    const parts = lines[i].split(',').map((p) => p.trim());
    if (parts.length < 3) {
      return { samples: [], error: `Line ${i + 1} must have at least 3 columns: sample_id,genotype,phenotype[,cov1,cov2]` };
    }
    const sampleId = parts[0] || `S${String(i + 1).padStart(2, '0')}`;
    const genotype = Number(parts[1]);
    const phenotype = Number(parts[2]);
    const cov1 = parts.length > 3 ? Number(parts[3]) : 0;
    const cov2 = parts.length > 4 ? Number(parts[4]) : 0;

    if ([genotype, phenotype, cov1, cov2].some((v) => !Number.isFinite(v))) {
      return { samples: [], error: `Line ${i + 1} contains non-numeric values.` };
    }
    rows.push({ sampleId, genotype, phenotype, cov1, cov2 });
  }

  return { samples: rows, error: null };
}

function getStatusBadgeVariant(status: string): 'emerald' | 'amber' | 'rose' | 'default' {
  if (status === 'OK') return 'emerald';
  if (status === 'NON_CONVERGENCE') return 'amber';
  return 'rose';
}

function getPredictionVerdict(result: GwasInferenceOutput): {
  label: string;
  variant: 'emerald' | 'amber' | 'subtle' | 'rose';
  detail: string;
} {
  if (result.status !== 'OK') {
    return {
      label: `HALTED (${result.status})`,
      variant: 'rose',
      detail: result.statusMessage,
    };
  }
  if (result.pValue < 0.05 && result.beta > 0) {
    return {
      label: 'POSITIVE RISK ASSOCIATION',
      variant: 'emerald',
      detail:
        result.model === 'logistic'
          ? `Model predicts elevated case risk per allele (OR = ${result.logisticDetails?.oddsRatio.toFixed(2)}).`
          : `Model predicts positive trait shift (+${result.beta.toFixed(3)} per allele).`,
    };
  }
  if (result.pValue < 0.05 && result.beta < 0) {
    return {
      label: 'NEGATIVE / PROTECTIVE ASSOCIATION',
      variant: 'amber',
      detail:
        result.model === 'logistic'
          ? `Model predicts protective effect per allele (OR = ${result.logisticDetails?.oddsRatio.toFixed(2)}).`
          : `Model predicts negative trait shift (${result.beta.toFixed(3)} per allele).`,
    };
  }
  return {
    label: 'NEGATIVE / NO ASSOCIATION',
    variant: 'subtle',
    detail: 'Signal is indistinguishable from covariate/noise baseline (p ≥ 0.05).',
  };
}

export function InferencePage(): React.JSX.Element {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);

  const [selectedPresetId, setSelectedPresetId] = useState<string>(INFERENCE_PRESET_EXAMPLES[0].id);
  const [modelType, setModelType] = useState<InferenceModelType>(INFERENCE_PRESET_EXAMPLES[0].model);
  const [adjustCovariates, setAdjustCovariates] = useState<boolean>(INFERENCE_PRESET_EXAMPLES[0].adjustCovariates);
  const [samples, setSamples] = useState<InferenceSampleRow[]>(INFERENCE_PRESET_EXAMPLES[0].samples);
  const [inputMode, setInputMode] = useState<'table' | 'raw'>('table');
  const [rawText, setRawText] = useState<string>(() => samplesToCsv(INFERENCE_PRESET_EXAMPLES[0].samples));
  const [parseError, setParseError] = useState<string | null>(null);
  const [outputTab, setOutputTab] = useState<'chart' | 'predictions'>('chart');
  const [outputFormat, setOutputFormat] = useState<'json' | 'csv'>('json');

  const activePreset = useMemo(
    () => INFERENCE_PRESET_EXAMPLES.find((p) => p.id === selectedPresetId) ?? INFERENCE_PRESET_EXAMPLES[0],
    [selectedPresetId]
  );

  const inferenceResult: GwasInferenceOutput = useMemo(() => {
    return modelType === 'linear'
      ? runLinearGwasInference(samples, adjustCovariates)
      : runLogisticGwasInference(samples, adjustCovariates);
  }, [samples, modelType, adjustCovariates]);

  const verdict = useMemo(() => getPredictionVerdict(inferenceResult), [inferenceResult]);

  const handleSelectPreset = (presetId: string) => {
    const preset = INFERENCE_PRESET_EXAMPLES.find((p) => p.id === presetId);
    if (!preset) return;
    setSelectedPresetId(preset.id);
    setModelType(preset.model);
    setAdjustCovariates(preset.adjustCovariates);
    setSamples(preset.samples);
    setRawText(samplesToCsv(preset.samples));
    setParseError(null);
  };

  const handleSampleFieldChange = (
    idx: number,
    field: keyof Omit<InferenceSampleRow, 'sampleId'>,
    value: string
  ) => {
    const num = Number(value);
    if (!Number.isFinite(num)) return;
    const updated = samples.map((row, i) => (i === idx ? { ...row, [field]: num } : row));
    setSamples(updated);
    setRawText(samplesToCsv(updated));
    setParseError(null);
  };

  const handleApplyRawText = () => {
    const { samples: parsed, error } = parseSamplesFromText(rawText);
    if (error) {
      setParseError(error);
      return;
    }
    setParseError(null);
    setSamples(parsed);
  };

  // ML Prediction Chart
  const inferenceChart = useMemo(() => {
    if (inferenceResult.status !== 'OK') return null;

    if (inferenceResult.model === 'linear' && inferenceResult.linearDetails) {
      const { predictedValues, fullR2, rmse } = inferenceResult.linearDetails;
      const actuals = samples.map((s) => s.phenotype);
      const minVal = Math.min(...actuals, ...predictedValues);
      const maxVal = Math.max(...actuals, ...predictedValues);

      return {
        data: [
          {
            x: actuals,
            y: predictedValues,
            mode: 'markers',
            type: 'scatter',
            name: 'Sample Predictions (ŷ vs y)',
            text: samples.map((s, i) => `${s.sampleId}: actual=${s.phenotype.toFixed(2)}, pred=${predictedValues[i].toFixed(2)}`),
            marker: {
              size: 8,
              color: palette.primary,
              opacity: 0.85,
              line: { width: 1, color: palette.hoverBg },
            },
          },
          {
            x: [minVal, maxVal],
            y: [minVal, maxVal],
            mode: 'lines',
            type: 'scatter',
            name: 'Ideal Fit (y = ŷ)',
            line: { color: palette.emerald, width: 2, dash: 'dash' },
          },
        ],
        layout: {
          title: { text: `Predicted vs Actual Trait (R² = ${fullR2.toFixed(3)}, RMSE = ${rmse.toFixed(3)})`, font: { size: 12 } },
          xaxis: { title: 'Actual Phenotype (y)' },
          yaxis: { title: 'Predicted Phenotype (ŷ)' },
          height: 290,
          margin: { t: 40, r: 20, b: 45, l: 55 },
        },
      };
    }

    if (inferenceResult.model === 'logistic' && inferenceResult.logisticDetails) {
      const { predictedProbabilities, rocAuc, accuracy } = inferenceResult.logisticDetails;
      const sorted = samples
        .map((s, i) => ({
          id: s.sampleId,
          actual: s.phenotype >= 0.5 ? 1 : 0,
          prob: predictedProbabilities[i],
        }))
        .sort((a, b) => a.prob - b.prob);

      return {
        data: [
          {
            x: sorted.map((d) => d.id),
            y: sorted.map((d) => d.prob),
            mode: 'lines+markers',
            type: 'scatter',
            name: 'Predicted Probability P(Y=1)',
            marker: { size: 7, color: palette.emerald },
            line: { color: palette.emerald, width: 2 },
          },
          {
            x: sorted.map((d) => d.id),
            y: sorted.map((d) => d.actual),
            mode: 'markers',
            type: 'scatter',
            name: 'Actual Class (0 / 1)',
            marker: { size: 8, symbol: 'diamond-open', color: palette.primary },
          },
        ],
        layout: {
          title: {
            text: `Classifier Score Calibration (AUC = ${rocAuc.toFixed(3)}, Acc = ${(accuracy * 100).toFixed(1)}%)`,
            font: { size: 12 },
          },
          xaxis: { title: 'Samples (sorted by predicted risk)' },
          yaxis: { title: 'Probability / Class', range: [-0.08, 1.08] },
          shapes: [
            {
              type: 'line',
              x0: 0,
              x1: 1,
              xref: 'paper',
              y0: 0.5,
              y1: 0.5,
              line: { color: palette.muted, width: 1, dash: 'dot' },
            },
          ],
          height: 290,
          margin: { t: 40, r: 20, b: 45, l: 55 },
        },
      };
    }

    return null;
  }, [inferenceResult, samples, palette]);

  // Serialized ML Output Payload
  const rawOutputText = useMemo(() => {
    if (outputFormat === 'json') {
      const payload: Record<string, unknown> = {
        model_architecture: inferenceResult.model === 'linear' ? 'FWL_Linear_Regressor' : 'IRLS_Logistic_Classifier',
        variant_id: activePreset.variantId,
        locus: `chr${activePreset.chromosome}:${activePreset.position}`,
        prediction_verdict: verdict.label,
        confidence_pct: Number(inferenceResult.confidencePct.toFixed(2)),
        status: inferenceResult.status,
        n_samples: inferenceResult.sampleCount,
        n_covariates: inferenceResult.adjustCovariates ? inferenceResult.covariateCount : 0,
        parameters: {
          feature_weight_beta: Number.isFinite(inferenceResult.beta) ? Number(inferenceResult.beta.toFixed(6)) : null,
          std_error: Number.isFinite(inferenceResult.standardError)
            ? Number(inferenceResult.standardError.toFixed(6))
            : null,
          p_value: Number.isFinite(inferenceResult.pValue) ? Number(inferenceResult.pValue.toExponential(4)) : null,
        },
      };
      if (inferenceResult.linearDetails) {
        payload.ml_metrics = {
          r2_score: Number(inferenceResult.linearDetails.fullR2.toFixed(4)),
          rmse: Number(inferenceResult.linearDetails.rmse.toFixed(4)),
          mae: Number(inferenceResult.linearDetails.mae.toFixed(4)),
        };
      }
      if (inferenceResult.logisticDetails) {
        payload.ml_metrics = {
          accuracy: Number(inferenceResult.logisticDetails.accuracy.toFixed(4)),
          roc_auc: Number(inferenceResult.logisticDetails.rocAuc.toFixed(4)),
          f1_score: Number(inferenceResult.logisticDetails.f1Score.toFixed(4)),
          log_loss: Number(inferenceResult.logisticDetails.logLoss.toFixed(4)),
          odds_ratio: Number(inferenceResult.logisticDetails.oddsRatio.toFixed(4)),
          confusion_matrix: inferenceResult.logisticDetails.confusionMatrix,
        };
      }
      return JSON.stringify(payload, null, 2);
    }

    if (inferenceResult.model === 'linear') {
      return [
        'variant_id,model,verdict,beta,se,p_value,r2,rmse,mae,status',
        `${activePreset.variantId},linear,${verdict.label},${inferenceResult.beta},${inferenceResult.standardError},${inferenceResult.pValue},${inferenceResult.linearDetails?.fullR2 ?? ''},${inferenceResult.linearDetails?.rmse ?? ''},${inferenceResult.linearDetails?.mae ?? ''},${inferenceResult.status}`,
      ].join('\n');
    }

    return [
      'variant_id,model,verdict,beta,odds_ratio,p_value,accuracy,roc_auc,f1,log_loss,status',
      `${activePreset.variantId},logistic,${verdict.label},${inferenceResult.beta},${inferenceResult.logisticDetails?.oddsRatio ?? ''},${inferenceResult.pValue},${inferenceResult.logisticDetails?.accuracy ?? ''},${inferenceResult.logisticDetails?.rocAuc ?? ''},${inferenceResult.logisticDetails?.f1Score ?? ''},${inferenceResult.logisticDetails?.logLoss ?? ''},${inferenceResult.status}`,
    ].join('\n');
  }, [outputFormat, activePreset, inferenceResult, verdict.label]);

  // =========================================================================
  // Section 2: Real Project Dataset Examples (N=2,048, M=1,221)
  // =========================================================================
  const { data: linearResults } = useLinearGWAS();
  const { data: logisticResults } = useLogisticGWAS();
  const { data: variantsMeta } = useVariantsMetadata();
  const { data: causalVariants } = useCausalVariants();
  const { data: variantQc } = useVariantQC();

  const [selectedVariantId, setSelectedVariantId] = useState<string>('rs00000526');
  const [variantSearch, setVariantSearch] = useState<string>('');

  const featuredVariantIds = useMemo(
    () => ['rs00000526', 'rs00001059', 'rs00000334', 'rs00000830', 'rs00000663', 'rs00000001', 'rs00000007'],
    []
  );

  const filteredVariants = useMemo(() => {
    if (!linearResults) return [];
    const q = variantSearch.trim().toLowerCase();
    if (!q) return linearResults.slice(0, 25);
    return linearResults
      .filter((v) => v.variant_id.toLowerCase().includes(q) || String(v.chromosome).toLowerCase() === q)
      .slice(0, 25);
  }, [linearResults, variantSearch]);

  const selectedDatasetRecord = useMemo(() => {
    const lin = linearResults?.find((v) => v.variant_id === selectedVariantId);
    const log = logisticResults?.find((v) => v.variant_id === selectedVariantId);
    const meta = variantsMeta?.find((v) => v.variant_id === selectedVariantId);
    const qc = variantQc?.find((v) => v.variant_id === selectedVariantId);
    const causal = causalVariants?.find((v) => v.variant_id === selectedVariantId);
    return { lin, log, meta, qc, causal };
  }, [selectedVariantId, linearResults, logisticResults, variantsMeta, variantQc, causalVariants]);

  const bonferroniAlpha = 0.05 / 1221;

  return (
    <PageContainer>
      <PageHeader
        category="ML Inference Workbench"
        title="Genomic Model Inference"
        description="Run live client-side ML inference with Positive and Negative input/output examples. Evaluate Linear Regressor (FWL) and Logistic Classifier (IRLS) predictions, confidence scores, ROC-AUC, confusion matrices, and sample-level outputs."
      />

      {/* =================================================================== */}
      {/* 1. LIVE INTERACTIVE ML INFERENCE WORKBENCH                         */}
      {/* =================================================================== */}
      <section className="space-y-4">
        <SectionHeading
          title="1. Positive & Negative Input → Output Examples"
          description="Choose a Positive (risk/causal), Negative (protective/null), or Edge-Case input cohort, or edit features directly."
          badge={<Badge variant="outline">Live ML Inference</Badge>}
        />

        {/* Preset Example Cards (6 cards: 2 rows of 3) */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {INFERENCE_PRESET_EXAMPLES.map((preset) => {
            const isActive = preset.id === selectedPresetId;
            const polarityBadgeVariant =
              preset.polarity === 'positive'
                ? 'emerald'
                : preset.polarity === 'negative'
                ? 'amber'
                : 'rose';
            return (
              <button
                key={preset.id}
                onClick={() => handleSelectPreset(preset.id)}
                className={`text-left p-3.5 border transition-colors ${
                  isActive
                    ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-100 dark:bg-neutral-900'
                    : 'border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950 hover:border-neutral-400 dark:hover:border-neutral-700'
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-1.5">
                  <Badge variant={polarityBadgeVariant}>{preset.badge}</Badge>
                  {isActive && <Sparkles className="w-3.5 h-3.5 text-neutral-900 dark:text-neutral-100 shrink-0" />}
                </div>
                <div className="text-xs font-medium text-neutral-900 dark:text-neutral-100 leading-snug mt-1">
                  {preset.title}
                </div>
              </button>
            );
          })}
        </div>

        {/* Preset Context & Model Controls */}
        <Card className="p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="space-y-1 max-w-2xl">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-xs font-mono font-semibold text-neutral-900 dark:text-neutral-100">
                {activePreset.variantId}
              </span>
              <Badge variant="subtle">
                Chr {activePreset.chromosome}:{activePreset.position.toLocaleString()} ({activePreset.refAlt})
              </Badge>
            </div>
            <p className="text-xs text-neutral-600 dark:text-neutral-400 leading-relaxed">
              {activePreset.description}
            </p>
            <p className="text-[11px] font-mono text-neutral-500">
              Expected: {activePreset.expectedTakeaway}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <div className="flex items-center p-1 border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-900 text-xs font-mono">
              <button
                onClick={() => setModelType('linear')}
                className={`px-2.5 py-1 transition-colors ${
                  modelType === 'linear'
                    ? 'bg-white dark:bg-neutral-800 text-neutral-950 dark:text-neutral-50 font-semibold'
                    : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-200'
                }`}
              >
                Linear Regressor
              </button>
              <button
                onClick={() => setModelType('logistic')}
                className={`px-2.5 py-1 transition-colors ${
                  modelType === 'logistic'
                    ? 'bg-white dark:bg-neutral-800 text-neutral-950 dark:text-neutral-50 font-semibold'
                    : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-200'
                }`}
              >
                Logistic Classifier
              </button>
            </div>

            <button
              onClick={() => setAdjustCovariates((v) => !v)}
              className={`px-3 py-1.5 text-xs font-mono border transition-colors ${
                adjustCovariates
                  ? 'border-neutral-900 dark:border-neutral-200 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950'
                  : 'border-neutral-300 dark:border-neutral-700 text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Covariates: {adjustCovariates ? 'ON (C1, C2)' : 'OFF'}
            </button>

            <button
              onClick={() => handleSelectPreset(selectedPresetId)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-mono border border-neutral-300 dark:border-neutral-700 hover:bg-neutral-100 dark:hover:bg-neutral-800 text-neutral-700 dark:text-neutral-300"
              title="Reset preset input"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset
            </button>
          </div>
        </Card>

        {/* Side-by-Side INPUT and ML MODEL OUTPUT */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* LEFT: INPUT FEATURE MATRIX (5 cols) */}
          <Card className="lg:col-span-5 p-5 flex flex-col gap-4">
            <div className="flex flex-row items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-medium text-neutral-900 dark:text-neutral-100">Input Feature Matrix</h3>
                <p className="text-[11px] font-mono text-neutral-500 mt-0.5">
                  N = {samples.length} samples · Features: [g, C1, C2] · MAF = {inferenceResult.maf.toFixed(3)}
                </p>
              </div>
              <div className="flex items-center gap-1 text-[11px] font-mono border border-neutral-200 dark:border-neutral-800 p-0.5">
                <button
                  onClick={() => setInputMode('table')}
                  className={`px-2 py-0.5 ${
                    inputMode === 'table'
                      ? 'bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950'
                      : 'text-neutral-500'
                  }`}
                >
                  Table
                </button>
                <button
                  onClick={() => {
                    setRawText(samplesToCsv(samples));
                    setInputMode('raw');
                  }}
                  className={`px-2 py-0.5 ${
                    inputMode === 'raw'
                      ? 'bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950'
                      : 'text-neutral-500'
                  }`}
                >
                  CSV / JSON
                </button>
              </div>
            </div>

            <div className="flex-1 flex flex-col gap-3">
              {inputMode === 'table' ? (
                <div className="overflow-x-auto max-h-[470px] overflow-y-auto border border-neutral-200 dark:border-neutral-800">
                  <table className="w-full text-xs font-mono">
                    <thead className="bg-neutral-100 dark:bg-neutral-900 sticky top-0 border-b border-neutral-200 dark:border-neutral-800">
                      <tr>
                        <th className="text-left px-2.5 py-2 text-neutral-500">ID</th>
                        <th className="text-right px-2 py-2 text-neutral-500">g ∈ {'{0,1,2}'}</th>
                        <th className="text-right px-2 py-2 text-neutral-500">Target y</th>
                        <th className="text-right px-2 py-2 text-neutral-500">C1</th>
                        <th className="text-right px-2 py-2 text-neutral-500">C2</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-neutral-200 dark:divide-neutral-800">
                      {samples.map((row, idx) => (
                        <tr key={row.sampleId} className="hover:bg-neutral-50 dark:hover:bg-neutral-900/50">
                          <td className="px-2.5 py-1 text-neutral-600 dark:text-neutral-400">{row.sampleId}</td>
                          <td className="px-1.5 py-1 text-right">
                            <input
                              type="number"
                              min={0}
                              max={2}
                              step={1}
                              value={row.genotype}
                              onChange={(e) => handleSampleFieldChange(idx, 'genotype', e.target.value)}
                              className="w-14 text-right bg-transparent border border-neutral-200 dark:border-neutral-800 px-1.5 py-0.5 focus:outline-none focus:border-neutral-500"
                            />
                          </td>
                          <td className="px-1.5 py-1 text-right">
                            <input
                              type="number"
                              step={modelType === 'logistic' ? 1 : 0.1}
                              value={row.phenotype}
                              onChange={(e) => handleSampleFieldChange(idx, 'phenotype', e.target.value)}
                              className="w-16 text-right bg-transparent border border-neutral-200 dark:border-neutral-800 px-1.5 py-0.5 focus:outline-none focus:border-neutral-500"
                            />
                          </td>
                          <td className="px-1.5 py-1 text-right">
                            <input
                              type="number"
                              step={0.1}
                              value={row.cov1}
                              onChange={(e) => handleSampleFieldChange(idx, 'cov1', e.target.value)}
                              className="w-16 text-right bg-transparent border border-neutral-200 dark:border-neutral-800 px-1.5 py-0.5 focus:outline-none focus:border-neutral-500"
                            />
                          </td>
                          <td className="px-1.5 py-1 text-right">
                            <input
                              type="number"
                              step={1}
                              value={row.cov2}
                              onChange={(e) => handleSampleFieldChange(idx, 'cov2', e.target.value)}
                              className="w-12 text-right bg-transparent border border-neutral-200 dark:border-neutral-800 px-1.5 py-0.5 focus:outline-none focus:border-neutral-500"
                            />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="flex flex-col gap-2.5 flex-1">
                  <textarea
                    value={rawText}
                    onChange={(e) => setRawText(e.target.value)}
                    rows={16}
                    className="w-full flex-1 font-mono text-xs p-3 bg-neutral-50 dark:bg-neutral-900 border border-neutral-200 dark:border-neutral-800 focus:outline-none focus:border-neutral-500"
                    placeholder="sample_id,genotype,phenotype,cov1,cov2"
                  />
                  {parseError && (
                    <p className="text-xs font-mono text-rose-600 dark:text-rose-400">{parseError}</p>
                  )}
                  <button
                    onClick={handleApplyRawText}
                    className="inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-mono bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950 hover:opacity-90"
                  >
                    <Play className="w-3.5 h-3.5" />
                    Parse &amp; Run Inference
                  </button>
                </div>
              )}
              <p className="text-[11px] text-neutral-500 font-sans">
                Modify any feature value or target label above to re-run model inference in real time.
              </p>
            </div>
          </Card>

          {/* RIGHT: ML MODEL OUTPUT PANEL (7 cols) */}
          <Card className="lg:col-span-7 p-5 flex flex-col gap-4">
            <div className="flex flex-row items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-medium text-neutral-900 dark:text-neutral-100 flex items-center gap-1.5">
                  <Cpu className="w-4 h-4 text-neutral-500" />
                  ML Model Output
                </h3>
                <p className="text-[11px] font-mono text-neutral-500 mt-0.5">
                  {inferenceResult.statusMessage}
                </p>
              </div>
              <Badge variant={getStatusBadgeVariant(inferenceResult.status)}>
                {inferenceResult.status}
              </Badge>
            </div>

            <div className="space-y-4">
              {/* Prediction Verdict Banner */}
              <div className="p-3.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-900/60 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div className="space-y-1">
                  <div className="text-[10px] font-mono uppercase tracking-wider text-neutral-500">
                    Model Prediction Verdict
                  </div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <Badge variant={verdict.variant}>{verdict.label}</Badge>
                    <span className="text-xs text-neutral-600 dark:text-neutral-400">
                      {verdict.detail}
                    </span>
                  </div>
                </div>
                <div className="text-left sm:text-right shrink-0">
                  <div className="text-[10px] font-mono uppercase text-neutral-500">Confidence</div>
                  <div className="text-lg font-mono font-semibold text-neutral-900 dark:text-neutral-100">
                    {inferenceResult.status === 'OK' ? `${inferenceResult.confidencePct.toFixed(2)}%` : '0.00%'}
                  </div>
                </div>
              </div>

              {/* Primary ML Evaluation Metrics */}
              {inferenceResult.status === 'OK' && inferenceResult.linearDetails && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/40">
                    <div className="text-[10px] font-mono uppercase text-neutral-500">R² Score</div>
                    <div className="text-base font-mono font-semibold text-neutral-900 dark:text-neutral-100 mt-1">
                      {inferenceResult.linearDetails.fullR2.toFixed(4)}
                    </div>
                  </div>
                  <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/40">
                    <div className="text-[10px] font-mono uppercase text-neutral-500">RMSE</div>
                    <div className="text-base font-mono font-semibold text-neutral-900 dark:text-neutral-100 mt-1">
                      {inferenceResult.linearDetails.rmse.toFixed(4)}
                    </div>
                  </div>
                  <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/40">
                    <div className="text-[10px] font-mono uppercase text-neutral-500">MAE</div>
                    <div className="text-base font-mono font-semibold text-neutral-900 dark:text-neutral-100 mt-1">
                      {inferenceResult.linearDetails.mae.toFixed(4)}
                    </div>
                  </div>
                  <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/40">
                    <div className="text-[10px] font-mono uppercase text-neutral-500">Weight (β)</div>
                    <div className="text-base font-mono font-semibold text-neutral-900 dark:text-neutral-100 mt-1">
                      {inferenceResult.beta.toFixed(4)}
                    </div>
                  </div>
                </div>
              )}

              {inferenceResult.status === 'OK' && inferenceResult.logisticDetails && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/40">
                    <div className="text-[10px] font-mono uppercase text-neutral-500">Accuracy</div>
                    <div className="text-base font-mono font-semibold text-neutral-900 dark:text-neutral-100 mt-1">
                      {(inferenceResult.logisticDetails.accuracy * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/40">
                    <div className="text-[10px] font-mono uppercase text-neutral-500">ROC-AUC</div>
                    <div className="text-base font-mono font-semibold text-neutral-900 dark:text-neutral-100 mt-1">
                      {inferenceResult.logisticDetails.rocAuc.toFixed(4)}
                    </div>
                  </div>
                  <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/40">
                    <div className="text-[10px] font-mono uppercase text-neutral-500">F1-Score</div>
                    <div className="text-base font-mono font-semibold text-neutral-900 dark:text-neutral-100 mt-1">
                      {inferenceResult.logisticDetails.f1Score.toFixed(4)}
                    </div>
                  </div>
                  <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/40">
                    <div className="text-[10px] font-mono uppercase text-neutral-500">Log-Loss</div>
                    <div className="text-base font-mono font-semibold text-neutral-900 dark:text-neutral-100 mt-1">
                      {inferenceResult.logisticDetails.logLoss.toFixed(4)}
                    </div>
                  </div>
                </div>
              )}

              {/* Learned Feature Parameters & Confusion Matrix */}
              {inferenceResult.status === 'OK' && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono border-t border-b border-neutral-200 dark:border-neutral-800 py-3">
                  <div>
                    <span className="text-neutral-500 block text-[10px]">LEARNED WEIGHT (β)</span>
                    <span>{inferenceResult.beta.toFixed(4)}</span>
                  </div>
                  <div>
                    <span className="text-neutral-500 block text-[10px]">STD ERROR</span>
                    <span>{inferenceResult.standardError.toFixed(4)}</span>
                  </div>
                  <div>
                    <span className="text-neutral-500 block text-[10px]">
                      {inferenceResult.model === 'logistic' ? 'ODDS RATIO (95% CI)' : 'RESIDUAL DF'}
                    </span>
                    <span>
                      {inferenceResult.logisticDetails
                        ? `${inferenceResult.logisticDetails.oddsRatio.toFixed(2)} [${inferenceResult.logisticDetails.orCiLower.toFixed(2)}, ${inferenceResult.logisticDetails.orCiUpper.toFixed(2)}]`
                        : inferenceResult.linearDetails?.df}
                    </span>
                  </div>
                  <div>
                    <span className="text-neutral-500 block text-[10px]">P-VALUE</span>
                    <span>{formatScientific(inferenceResult.pValue, 3)}</span>
                  </div>
                </div>
              )}

              {/* Confusion Matrix for Logistic Classifier */}
              {inferenceResult.status === 'OK' && inferenceResult.logisticDetails && (
                <div className="grid grid-cols-4 gap-2 text-center font-mono text-xs">
                  <div className="p-2 border border-emerald-200 dark:border-emerald-900/50 bg-emerald-50/40 dark:bg-emerald-950/20">
                    <div className="text-[10px] text-neutral-500">TP (Case→1)</div>
                    <div className="font-semibold text-emerald-700 dark:text-emerald-300">
                      {inferenceResult.logisticDetails.confusionMatrix.tp}
                    </div>
                  </div>
                  <div className="p-2 border border-rose-200 dark:border-rose-900/50 bg-rose-50/40 dark:bg-rose-950/20">
                    <div className="text-[10px] text-neutral-500">FP (Ctrl→1)</div>
                    <div className="font-semibold text-rose-700 dark:text-rose-300">
                      {inferenceResult.logisticDetails.confusionMatrix.fp}
                    </div>
                  </div>
                  <div className="p-2 border border-rose-200 dark:border-rose-900/50 bg-rose-50/40 dark:bg-rose-950/20">
                    <div className="text-[10px] text-neutral-500">FN (Case→0)</div>
                    <div className="font-semibold text-rose-700 dark:text-rose-300">
                      {inferenceResult.logisticDetails.confusionMatrix.fn}
                    </div>
                  </div>
                  <div className="p-2 border border-emerald-200 dark:border-emerald-900/50 bg-emerald-50/40 dark:bg-emerald-950/20">
                    <div className="text-[10px] text-neutral-500">TN (Ctrl→0)</div>
                    <div className="font-semibold text-emerald-700 dark:text-emerald-300">
                      {inferenceResult.logisticDetails.confusionMatrix.tn}
                    </div>
                  </div>
                </div>
              )}

              {/* Chart vs Sample Predictions Tab */}
              {inferenceResult.status === 'OK' ? (
                <div className="space-y-2">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-1 text-[11px] font-mono border border-neutral-200 dark:border-neutral-800 p-0.5">
                      <button
                        onClick={() => setOutputTab('chart')}
                        className={`px-2.5 py-0.5 ${
                          outputTab === 'chart'
                            ? 'bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950'
                            : 'text-neutral-500'
                        }`}
                      >
                        Model Fit Plot
                      </button>
                      <button
                        onClick={() => setOutputTab('predictions')}
                        className={`px-2.5 py-0.5 ${
                          outputTab === 'predictions'
                            ? 'bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950'
                            : 'text-neutral-500'
                        }`}
                      >
                        Sample Predictions ({samples.length})
                      </button>
                    </div>
                  </div>

                  {outputTab === 'chart' && inferenceChart ? (
                    <div className="border border-neutral-200 dark:border-neutral-800 p-2">
                      <LazyPlotlyChart data={inferenceChart.data} layout={inferenceChart.layout} />
                    </div>
                  ) : (
                    <div className="max-h-[290px] overflow-y-auto border border-neutral-200 dark:border-neutral-800">
                      <table className="w-full text-xs font-mono">
                        <thead className="bg-neutral-100 dark:bg-neutral-900 sticky top-0 border-b border-neutral-200 dark:border-neutral-800">
                          <tr>
                            <th className="text-left px-3 py-2 text-neutral-500">Sample</th>
                            <th className="text-right px-3 py-2 text-neutral-500">g</th>
                            <th className="text-right px-3 py-2 text-neutral-500">Actual y</th>
                            <th className="text-right px-3 py-2 text-neutral-500">
                              {inferenceResult.model === 'logistic' ? 'Pred P(Y=1)' : 'Predicted ŷ'}
                            </th>
                            <th className="text-right px-3 py-2 text-neutral-500">
                              {inferenceResult.model === 'logistic' ? 'Pred Class' : 'Error |y - ŷ|'}
                            </th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-neutral-200 dark:divide-neutral-800">
                          {samples.map((s, idx) => {
                            if (inferenceResult.model === 'logistic' && inferenceResult.logisticDetails) {
                              const prob = inferenceResult.logisticDetails.predictedProbabilities[idx];
                              const predClass = prob >= 0.5 ? 1 : 0;
                              const actualClass = s.phenotype >= 0.5 ? 1 : 0;
                              const isCorrect = predClass === actualClass;
                              return (
                                <tr key={s.sampleId}>
                                  <td className="px-3 py-1.5">{s.sampleId}</td>
                                  <td className="px-3 py-1.5 text-right">{s.genotype}</td>
                                  <td className="px-3 py-1.5 text-right">{actualClass}</td>
                                  <td className="px-3 py-1.5 text-right">{(prob * 100).toFixed(1)}%</td>
                                  <td
                                    className={`px-3 py-1.5 text-right font-semibold ${
                                      isCorrect ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'
                                    }`}
                                  >
                                    {predClass} {isCorrect ? '✓' : '✗'}
                                  </td>
                                </tr>
                              );
                            }
                            const yHat = inferenceResult.linearDetails?.predictedValues[idx] ?? NaN;
                            const err = Math.abs(s.phenotype - yHat);
                            return (
                              <tr key={s.sampleId}>
                                <td className="px-3 py-1.5">{s.sampleId}</td>
                                <td className="px-3 py-1.5 text-right">{s.genotype}</td>
                                <td className="px-3 py-1.5 text-right">{s.phenotype.toFixed(2)}</td>
                                <td className="px-3 py-1.5 text-right">{yHat.toFixed(3)}</td>
                                <td className="px-3 py-1.5 text-right text-neutral-500">{err.toFixed(3)}</td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              ) : (
                <div className="p-4 border border-rose-200 dark:border-rose-900/50 bg-rose-50/50 dark:bg-rose-950/20 flex items-start gap-3">
                  <AlertTriangle className="w-4 h-4 text-rose-600 dark:text-rose-400 shrink-0 mt-0.5" />
                  <div className="space-y-1 text-xs">
                    <div className="font-mono font-semibold text-rose-700 dark:text-rose-300">
                      Guardrail Triggered: {inferenceResult.status}
                    </div>
                    <p className="text-neutral-600 dark:text-neutral-400">
                      {inferenceResult.statusMessage} No numerical model weights are emitted for degenerate inputs.
                    </p>
                  </div>
                </div>
              )}

              {/* Serialized ML Output Payload */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-mono uppercase tracking-wider text-neutral-500 flex items-center gap-1.5">
                    <FileCode2 className="w-3.5 h-3.5" />
                    Serialized Model Output
                  </span>
                  <div className="flex items-center gap-1 text-[11px] font-mono border border-neutral-200 dark:border-neutral-800 p-0.5">
                    <button
                      onClick={() => setOutputFormat('json')}
                      className={`px-2 py-0.5 ${
                        outputFormat === 'json'
                          ? 'bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950'
                          : 'text-neutral-500'
                      }`}
                    >
                      JSON
                    </button>
                    <button
                      onClick={() => setOutputFormat('csv')}
                      className={`px-2 py-0.5 ${
                        outputFormat === 'csv'
                          ? 'bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950'
                          : 'text-neutral-500'
                      }`}
                    >
                      CSV
                    </button>
                  </div>
                </div>
                <pre className="p-3 bg-neutral-100 dark:bg-neutral-900 border border-neutral-200 dark:border-neutral-800 text-[11px] font-mono overflow-x-auto text-neutral-800 dark:text-neutral-200">
                  {rawOutputText}
                </pre>
              </div>
            </div>
          </Card>
        </div>
      </section>

      {/* =================================================================== */}
      {/* 2. VERIFIED PROJECT DATASET EXAMPLES (N=2,048, M=1,221)             */}
      {/* =================================================================== */}
      <section className="space-y-4 pt-4">
        <SectionHeading
          title="2. Verified Project Dataset Examples (N=2,048, M=1,221)"
          description="Inspect real Input Profiles and GPU/Statsmodels Inference Outputs from the baseline 10MB GWAS run."
          badge={<Badge variant="outline">Empirical Lab Data</Badge>}
        />

        <Card className="p-4 space-y-4">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-1.5">
              {featuredVariantIds.map((vid) => {
                const isCausal = causalVariants?.some((c) => c.variant_id === vid);
                const active = selectedVariantId === vid;
                return (
                  <button
                    key={vid}
                    onClick={() => setSelectedVariantId(vid)}
                    className={`px-2.5 py-1 text-xs font-mono border transition-colors ${
                      active
                        ? 'border-neutral-900 dark:border-neutral-100 bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950 font-semibold'
                        : 'border-neutral-200 dark:border-neutral-800 hover:border-neutral-400 dark:hover:border-neutral-600 text-neutral-700 dark:text-neutral-300'
                    }`}
                  >
                    {vid} {isCausal ? '★' : ''}
                  </button>
                );
              })}
            </div>

            <div className="relative w-full md:w-64">
              <Search className="w-3.5 h-3.5 text-neutral-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={variantSearch}
                onChange={(e) => setVariantSearch(e.target.value)}
                placeholder="Search rsID or Chr (e.g. rs00000526)..."
                className="w-full pl-8 pr-3 py-1.5 text-xs font-mono bg-transparent border border-neutral-200 dark:border-neutral-800 focus:outline-none focus:border-neutral-500"
              />
            </div>
          </div>

          {variantSearch.trim() && filteredVariants.length > 0 && (
            <div className="flex flex-wrap gap-1.5 pt-2 border-t border-neutral-200 dark:border-neutral-800">
              {filteredVariants.map((v) => (
                <button
                  key={v.variant_id}
                  onClick={() => {
                    setSelectedVariantId(v.variant_id);
                    setVariantSearch('');
                  }}
                  className="px-2 py-0.5 text-[11px] font-mono border border-neutral-200 dark:border-neutral-800 hover:bg-neutral-100 dark:hover:bg-neutral-800"
                >
                  {v.variant_id} (Chr {v.chromosome})
                </button>
              ))}
            </div>
          )}

          {selectedDatasetRecord.lin && selectedDatasetRecord.log ? (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 pt-2">
              <div className="lg:col-span-4 p-4 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-mono uppercase tracking-wider text-neutral-500 flex items-center gap-1.5">
                    <Database className="w-3.5 h-3.5" />
                    Input Variant Profile
                  </span>
                  {selectedDatasetRecord.causal ? (
                    <Badge variant="emerald">Positive (Causal)</Badge>
                  ) : (
                    <Badge variant="subtle">Negative (Background)</Badge>
                  )}
                </div>

                <div className="space-y-2 text-xs font-mono">
                  <div className="flex justify-between">
                    <span className="text-neutral-500">Variant ID</span>
                    <span className="font-semibold">{selectedDatasetRecord.lin.variant_id}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-neutral-500">Locus</span>
                    <span>
                      Chr {selectedDatasetRecord.lin.chromosome}:{selectedDatasetRecord.lin.position.toLocaleString()}
                    </span>
                  </div>
                  {selectedDatasetRecord.meta && (
                    <>
                      <div className="flex justify-between">
                        <span className="text-neutral-500">Alleles (Ref / Alt)</span>
                        <span>
                          {selectedDatasetRecord.meta.ref} / {selectedDatasetRecord.meta.alt}
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-neutral-500">Target MAF</span>
                        <span>{selectedDatasetRecord.meta.maf_target.toFixed(4)}</span>
                      </div>
                    </>
                  )}
                  {selectedDatasetRecord.qc && (
                    <>
                      <div className="flex justify-between">
                        <span className="text-neutral-500">Observed MAF</span>
                        <span>{selectedDatasetRecord.qc.maf.toFixed(4)}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-neutral-500">Call Rate</span>
                        <span>{(selectedDatasetRecord.qc.call_rate * 100).toFixed(2)}%</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-neutral-500">QC Status</span>
                        <span>{selectedDatasetRecord.qc.passed_qc ? 'PASSED' : 'REJECTED'}</span>
                      </div>
                    </>
                  )}
                  <div className="flex justify-between">
                    <span className="text-neutral-500">Cohort / Covariates</span>
                    <span>N=2,048 · K=3</span>
                  </div>
                  {selectedDatasetRecord.causal && (
                    <div className="pt-2 border-t border-neutral-200 dark:border-neutral-800 space-y-1">
                      <div className="flex justify-between text-emerald-700 dark:text-emerald-400">
                        <span>Ground-Truth β (Lin)</span>
                        <span>{selectedDatasetRecord.causal.continuous_effect.toFixed(4)}</span>
                      </div>
                      <div className="flex justify-between text-emerald-700 dark:text-emerald-400">
                        <span>Ground-Truth β (Log)</span>
                        <span>{selectedDatasetRecord.causal.binary_effect.toFixed(4)}</span>
                      </div>
                    </div>
                  )}
                </div>
              </div>

              <div className="lg:col-span-8 grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="p-4 border border-neutral-200 dark:border-neutral-800 space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-mono uppercase tracking-wider text-neutral-500 flex items-center gap-1.5">
                      <ArrowRight className="w-3.5 h-3.5" />
                      Linear Regressor Output
                    </span>
                    {selectedDatasetRecord.lin.p_value <= bonferroniAlpha ? (
                      <Badge variant="emerald">
                        <CheckCircle2 className="w-3 h-3" /> Positive Hit
                      </Badge>
                    ) : (
                      <Badge variant="subtle">Negative / Null</Badge>
                    )}
                  </div>
                  <div className="space-y-2 text-xs font-mono">
                    <div className="flex justify-between">
                      <span className="text-neutral-500">Weight (β)</span>
                      <span className="font-semibold">
                        {selectedDatasetRecord.lin.effect_beta.toFixed(5)}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-neutral-500">Standard Error</span>
                      <span>{selectedDatasetRecord.lin.standard_error.toFixed(5)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-neutral-500">t-Statistic</span>
                      <span>{selectedDatasetRecord.lin.statistic.toFixed(4)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-neutral-500">p-Value</span>
                      <span className="font-semibold">{formatScientific(selectedDatasetRecord.lin.p_value, 3)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-neutral-500">-log10(p)</span>
                      <span>{selectedDatasetRecord.lin.neg_log10_p.toFixed(2)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-neutral-500">Status</span>
                      <span>{selectedDatasetRecord.lin.status}</span>
                    </div>
                  </div>
                </div>

                <div className="p-4 border border-neutral-200 dark:border-neutral-800 space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-mono uppercase tracking-wider text-neutral-500 flex items-center gap-1.5">
                      <ArrowRight className="w-3.5 h-3.5" />
                      Logistic Classifier Output
                    </span>
                    {selectedDatasetRecord.log.p_value <= bonferroniAlpha ? (
                      <Badge variant="emerald">
                        <CheckCircle2 className="w-3 h-3" /> Positive Hit
                      </Badge>
                    ) : (
                      <Badge variant="subtle">Negative / Null</Badge>
                    )}
                  </div>
                  <div className="space-y-2 text-xs font-mono">
                    <div className="flex justify-between">
                      <span className="text-neutral-500">Log-Odds Weight (β)</span>
                      <span className="font-semibold">
                        {selectedDatasetRecord.log.effect_beta.toFixed(5)}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-neutral-500">Odds Ratio (exp β)</span>
                      <span className="font-semibold">
                        {selectedDatasetRecord.log.odds_ratio.toFixed(4)}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-neutral-500">Standard Error</span>
                      <span>{selectedDatasetRecord.log.standard_error.toFixed(5)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-neutral-500">Wald z-Statistic</span>
                      <span>{selectedDatasetRecord.log.statistic.toFixed(4)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-neutral-500">p-Value</span>
                      <span className="font-semibold">{formatScientific(selectedDatasetRecord.log.p_value, 3)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-neutral-500">IRLS Iterations</span>
                      <span>
                        {selectedDatasetRecord.log.iterations} (
                        {selectedDatasetRecord.log.converged ? 'Converged' : 'Stopped'})
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="text-xs font-mono text-neutral-500 py-4">
              Loading cohort variant records...
            </div>
          )}
        </Card>
      </section>
    </PageContainer>
  );
}
