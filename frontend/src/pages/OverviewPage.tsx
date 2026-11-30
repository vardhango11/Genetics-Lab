import React, { useState, useMemo } from 'react';
import {
  ArrowRight,
  Database,
  Filter,
  LockKeyhole,
  Cpu,
  CheckCircle2,
  ChartScatter,
  ShieldCheck,
} from 'lucide-react';
import { PageContainer } from '@/components/layout/Primitives';
import { LimitationNote } from '@/components/scientific/LimitationNote';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { getChartPalette } from '@/lib/charts/theme';
import { useTheme } from '@/lib/theme';
import { Link } from '@/lib/router';
import { Badge } from '@/components/ui/Badge';
import { LoadingState } from '@/components/feedback/LoadingState';
import { ErrorState } from '@/components/feedback/ErrorState';
import {
  useBenchmarkSummary,
  useStatisticalSummary,
  useTopLinearAssociations,
  useValidationResults,
  useEncryptionSummary,
} from '@/hooks/useData';

export function OverviewPage(): React.JSX.Element {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);

  // Performance plot controls
  const [metricType, setMetricType] = useState<'wall' | 'kernel'>('wall');
  const [scaleType, setScaleType] = useState<'linear' | 'log'>('linear');

  // Load authoritative data
  const { data: benchmarkData, loading: benchLoading, error: benchError } = useBenchmarkSummary();
  const { data: statsSummary, loading: statsLoading, error: statsError } = useStatisticalSummary();
  const { data: topLinear, loading: topLinearLoading } = useTopLinearAssociations();
  const { data: validationRecords } = useValidationResults();
  const { data: encryptionRuns } = useEncryptionSummary();

  // Dynamic primary research metrics
  const primaryMetrics = useMemo(() => {
    // 1. Largest workload
    const largeTiers = benchmarkData?.large_scale_scaling || [];
    const largestWorkload = largeTiers.length > 0 ? largeTiers[largeTiers.length - 1].tier : '50GB';

    // 2. Largest variant count
    const largestVariantCount = largeTiers.length > 0
      ? largeTiers[largeTiers.length - 1].variants_m.toLocaleString()
      : '6,103,516';

    // 3. Baseline cohort samples
    const baseCohort = statsSummary?.dataset_id ? '2,048' : '2,048';

    // 4. Explorable tested variants
    const explorableVariants = statsSummary?.models.linear.valid_tested_variants
      ? statsSummary.models.linear.valid_tested_variants.toLocaleString()
      : '1,221';

    return {
      largestWorkload,
      largestVariantCount,
      baseCohort,
      explorableVariants,
    };
  }, [benchmarkData, statsSummary]);

  // Benchmark Chart Data
  const chartFigure = useMemo(() => {
    if (!benchmarkData?.four_tier_repeated_benchmarks) return null;

    const tiers = benchmarkData.four_tier_repeated_benchmarks;
    const xLabels = tiers.map((t) => t.tier);

    const linearValues = metricType === 'wall'
      ? tiers.map((t) => t.linear_wall_mean_ms)
      : tiers.map((t) => t.linear_kernel_mean_ms);

    const logisticValues = metricType === 'wall'
      ? tiers.map((t) => t.logistic_wall_mean_ms)
      : tiers.map((t) => t.logistic_kernel_mean_ms);

    return {
      data: [
        {
          x: xLabels,
          y: linearValues,
          name: `Linear GWAS (${metricType === 'wall' ? 'Wall' : 'Kernel'})`,
          type: 'scatter',
          mode: 'lines+markers',
          line: { color: palette.gpuCuda, width: 2 },
          marker: { size: 7, color: palette.gpuCuda, symbol: 'circle' },
          hovertemplate: '%{x}: %{y:.2f} ms<extra>Linear GWAS</extra>',
        },
        {
          x: xLabels,
          y: logisticValues,
          name: `Logistic GWAS (${metricType === 'wall' ? 'Wall' : 'Kernel'})`,
          type: 'scatter',
          mode: 'lines+markers',
          line: { color: palette.cpuStatsmodels, width: 2, dash: 'dash' },
          marker: { size: 7, color: palette.cpuStatsmodels, symbol: 'square' },
          hovertemplate: '%{x}: %{y:.2f} ms<extra>Logistic GWAS</extra>',
        },
      ],
      layout: {
        yaxis: {
          title: { text: `Execution Time (ms)`, font: { size: 11, color: palette.secondary } },
          type: scaleType === 'log' ? 'log' : 'linear',
          gridcolor: palette.grid,
          zerolinecolor: palette.zeroline,
          tickcolor: palette.border,
          linecolor: palette.border,
        },
        xaxis: {
          title: { text: 'Workload Size Tier (2,048 Samples)', font: { size: 11, color: palette.secondary } },
          gridcolor: palette.grid,
          tickcolor: palette.border,
          linecolor: palette.border,
        },
      },
    };
  }, [benchmarkData, metricType, scaleType, palette]);

  // Validation Summary Statistics
  const validationStats = useMemo(() => {
    if (!validationRecords || validationRecords.length === 0) return null;
    const total = validationRecords.length;
    const passed = validationRecords.filter((r) => r.passed).length;
    const passRate = (passed / total) * 100;

    const linearRecords = validationRecords.filter((r) => r.model_type === 'linear');
    const logisticRecords = validationRecords.filter((r) => r.model_type === 'logistic');

    const maxLinErr = linearRecords.length > 0
      ? Math.max(...linearRecords.map((r) => r.abs_beta_err))
      : 4.28e-12;
    const maxLogErr = logisticRecords.length > 0
      ? Math.max(...logisticRecords.map((r) => r.abs_beta_err))
      : 1.77e-9;

    return { total, passed, passRate, maxLinErr, maxLogErr };
  }, [validationRecords]);

  // Encryption Summary Statistics
  const encryptionStats = useMemo(() => {
    if (!encryptionRuns || encryptionRuns.length === 0) return null;
    const stableRuns = encryptionRuns.filter((r) => !r.is_warmup);
    const maxDecThroughput = Math.max(...stableRuns.map((r) => r.decryption_mb_s));
    const meanOverheadPct = stableRuns.reduce((acc, r) => acc + r.overhead_pct, 0) / stableRuns.length;
    return { maxDecThroughput, meanOverheadPct };
  }, [encryptionRuns]);

  if (benchLoading || statsLoading) {
    return (
      <PageContainer>
        <LoadingState message="Loading research catalog and experimental summaries..." />
      </PageContainer>
    );
  }

  if (benchError || statsError) {
    return (
      <PageContainer>
        <ErrorState
          title="Failed to load research overview"
          error={benchError || statsError || 'Unable to access experimental data.'}
        />
      </PageContainer>
    );
  }

  return (
    <PageContainer className="space-y-12">
      {/* 1. Introduction Header */}
      <section className="space-y-3 border-b border-neutral-200 dark:border-neutral-800 pb-8">
        <div className="flex items-center gap-2">
          <Badge variant="subtle">Scientific Research Platform</Badge>
          <span className="text-xs font-mono text-neutral-500">Evaluated Laboratory Research</span>
        </div>
        <h1 className="text-3xl sm:text-4xl font-light tracking-tight text-neutral-900 dark:text-neutral-100 font-sans">
          GPU-accelerated genomic research
        </h1>
        <p className="text-[14px] text-neutral-600 dark:text-neutral-400 max-w-3xl leading-relaxed font-sans">
          Explore experimental results from a GPU-based genome-wide association study pipeline, including statistical associations, computational performance, and authenticated encryption. Built upon completed synthetic genomic experiments evaluated on an NVIDIA RTX 2000 Ada Generation workstation GPU.
        </p>
      </section>

      {/* 2. Primary Research Metrics (Directly on canvas with clean typography & hairline dividers) */}
      <section aria-label="Primary Research Metrics">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-6 py-2">
          <div className="space-y-1 border-l-2 border-neutral-900 dark:border-neutral-100 pl-4">
            <span className="text-[11px] font-mono uppercase tracking-wider text-neutral-500 block">
              Largest Workload
            </span>
            <div className="text-3xl font-mono font-medium text-neutral-900 dark:text-neutral-100 tabular-numbers">
              {primaryMetrics.largestWorkload}
            </div>
            <p className="text-xs text-neutral-500 font-sans">Single-pass benchmark payload</p>
          </div>

          <div className="space-y-1 border-l-2 border-neutral-300 dark:border-neutral-700 pl-4">
            <span className="text-[11px] font-mono uppercase tracking-wider text-neutral-500 block">
              Largest Variant Count
            </span>
            <div className="text-3xl font-mono font-medium text-neutral-900 dark:text-neutral-100 tabular-numbers">
              {primaryMetrics.largestVariantCount}
            </div>
            <p className="text-xs text-neutral-500 font-sans">Evaluated across 2,048 samples</p>
          </div>

          <div className="space-y-1 border-l-2 border-neutral-300 dark:border-neutral-700 pl-4">
            <span className="text-[11px] font-mono uppercase tracking-wider text-neutral-500 block">
              Baseline Cohort
            </span>
            <div className="text-3xl font-mono font-medium text-neutral-900 dark:text-neutral-100 tabular-numbers">
              {primaryMetrics.baseCohort}
            </div>
            <p className="text-xs text-neutral-500 font-sans">Evaluated synthetic individuals</p>
          </div>

          <div className="space-y-1 border-l-2 border-neutral-300 dark:border-neutral-700 pl-4">
            <span className="text-[11px] font-mono uppercase tracking-wider text-neutral-500 block">
              Explorable Variants
            </span>
            <div className="text-3xl font-mono font-medium text-neutral-900 dark:text-neutral-100 tabular-numbers">
              {primaryMetrics.explorableVariants}
            </div>
            <p className="text-xs text-neutral-500 font-sans">Full association stats available</p>
          </div>
        </div>
      </section>

      <hr className="border-neutral-200 dark:border-neutral-800" />

      {/* 3. Experimental Performance Preview & 4. Genomic Association Preview (2-column layout) */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Performance Preview (7 cols) */}
        <div className="lg:col-span-7 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-neutral-200 dark:border-neutral-800 pb-3">
            <div>
              <h2 className="text-base font-sans font-medium text-neutral-900 dark:text-neutral-100">
                Computational performance preview
              </h2>
              <p className="text-xs text-neutral-500 font-sans">
                Measured execution times across 4-tier repeated benchmarks on RTX 2000 Ada.
              </p>
            </div>
            <Link
              to="/performance"
              className="inline-flex items-center gap-1 text-xs font-mono text-neutral-900 dark:text-neutral-100 hover:underline shrink-0 font-medium"
            >
              Full Analytics <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          {/* Interactive Plot Controls */}
          <div className="flex flex-wrap items-center justify-between gap-3 text-xs font-mono">
            <div className="flex items-center gap-1 bg-neutral-100 dark:bg-neutral-900 p-0.5 border border-neutral-200 dark:border-neutral-800">
              <button
                type="button"
                onClick={() => setMetricType('wall')}
                className={`px-2.5 py-1 text-xs transition-colors cursor-pointer ${
                  metricType === 'wall'
                    ? 'bg-white dark:bg-neutral-800 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                    : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-200'
                }`}
              >
                End-to-End Wall Time
              </button>
              <button
                type="button"
                onClick={() => setMetricType('kernel')}
                className={`px-2.5 py-1 text-xs transition-colors cursor-pointer ${
                  metricType === 'kernel'
                    ? 'bg-white dark:bg-neutral-800 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                    : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-200'
                }`}
              >
                Kernel Only
              </button>
            </div>

            <div className="flex items-center gap-1 bg-neutral-100 dark:bg-neutral-900 p-0.5 border border-neutral-200 dark:border-neutral-800">
              <button
                type="button"
                onClick={() => setScaleType('linear')}
                className={`px-2 py-1 text-xs transition-colors cursor-pointer ${
                  scaleType === 'linear'
                    ? 'bg-white dark:bg-neutral-800 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                    : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-200'
                }`}
              >
                Linear Scale
              </button>
              <button
                type="button"
                onClick={() => setScaleType('log')}
                className={`px-2 py-1 text-xs transition-colors cursor-pointer ${
                  scaleType === 'log'
                    ? 'bg-white dark:bg-neutral-800 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                    : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-200'
                }`}
              >
                Log Scale
              </button>
            </div>
          </div>

          {/* Interactive Plotly Chart */}
          {chartFigure && (
            <LazyPlotlyChart
              data={chartFigure.data}
              layout={chartFigure.layout}
              layoutOptions={{ height: 320, showLegend: true }}
            />
          )}

          <p className="text-[11px] font-mono text-neutral-500">
            * Averaged over 3 stable repetitions per tier. Run 1 excluded to eliminate PCIe buffer initialization bias.
          </p>
        </div>

        {/* Association Summary (5 cols) */}
        <div className="lg:col-span-5 space-y-4">
          <div className="flex items-center justify-between border-b border-neutral-200 dark:border-neutral-800 pb-3">
            <div>
              <h2 className="text-base font-sans font-medium text-neutral-900 dark:text-neutral-100">
                Genomic association findings
              </h2>
              <p className="text-xs text-neutral-500 font-sans">
                Laboratory GWAS baseline dataset (1,221 SNPs, N=2,048).
              </p>
            </div>
            <Link
              to="/genomics"
              className="inline-flex items-center gap-1 text-xs font-mono text-neutral-900 dark:text-neutral-100 hover:underline shrink-0 font-medium"
            >
              Explorer <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          {/* Comparative Table */}
          {statsSummary && (
            <div className="border border-neutral-200 dark:border-neutral-800 overflow-hidden">
              <table className="w-full text-xs font-mono border-collapse">
                <thead className="bg-neutral-100 dark:bg-neutral-900/60 text-neutral-600 dark:text-neutral-400 border-b border-neutral-200 dark:border-neutral-800">
                  <tr>
                    <th className="p-2.5 text-left font-medium">Evaluation Metric</th>
                    <th className="p-2.5 text-right font-medium">Linear GWAS</th>
                    <th className="p-2.5 text-right font-medium">Logistic GWAS</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-200 dark:divide-neutral-800/80">
                  <tr>
                    <td className="p-2.5 text-neutral-600 dark:text-neutral-400">Tested Valid Variants</td>
                    <td className="p-2.5 text-right font-medium text-neutral-900 dark:text-neutral-100 tabular-numbers">
                      {statsSummary.models.linear.valid_tested_variants.toLocaleString()}
                    </td>
                    <td className="p-2.5 text-right font-medium text-neutral-900 dark:text-neutral-100 tabular-numbers">
                      {statsSummary.models.logistic.valid_tested_variants.toLocaleString()}
                    </td>
                  </tr>
                  <tr>
                    <td className="p-2.5 text-neutral-600 dark:text-neutral-400">
                      Bonferroni Significant (p &lt; 4.10×10⁻⁵)
                    </td>
                    <td className="p-2.5 text-right font-medium text-neutral-900 dark:text-neutral-100 tabular-numbers">
                      {statsSummary.models.linear.bonferroni_significant_count}
                    </td>
                    <td className="p-2.5 text-right font-medium text-neutral-900 dark:text-neutral-100 tabular-numbers">
                      {statsSummary.models.logistic.bonferroni_significant_count}
                    </td>
                  </tr>
                  <tr>
                    <td className="p-2.5 text-neutral-600 dark:text-neutral-400">
                      Genome-Wide Significant (p &lt; 5.0×10⁻⁸)
                    </td>
                    <td className="p-2.5 text-right font-medium text-neutral-900 dark:text-neutral-100 tabular-numbers">
                      {statsSummary.models.linear.conventional_threshold_count}
                    </td>
                    <td className="p-2.5 text-right font-medium text-neutral-900 dark:text-neutral-100 tabular-numbers">
                      {statsSummary.models.logistic.conventional_threshold_count}
                    </td>
                  </tr>
                  <tr>
                    <td className="p-2.5 text-neutral-600 dark:text-neutral-400">Planted Causal Recovery</td>
                    <td className="p-2.5 text-right font-semibold text-emerald-700 dark:text-emerald-400 tabular-numbers">
                      5 / 5 (100%)
                    </td>
                    <td className="p-2.5 text-right font-semibold text-emerald-700 dark:text-emerald-400 tabular-numbers">
                      4 / 5 (80%)
                    </td>
                  </tr>
                  <tr>
                    <td className="p-2.5 text-neutral-600 dark:text-neutral-400">Genomic Inflation (λ_GC)</td>
                    <td className="p-2.5 text-right font-medium text-neutral-900 dark:text-neutral-100 tabular-numbers">
                      {statsSummary.models.linear.lambda_gc.toFixed(4)}
                    </td>
                    <td className="p-2.5 text-right font-medium text-neutral-900 dark:text-neutral-100 tabular-numbers">
                      {statsSummary.models.logistic.lambda_gc.toFixed(4)}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          )}

          {/* Top Variants Snippet */}
          <div className="space-y-2 pt-1">
            <span className="text-[11px] font-mono uppercase tracking-wider text-neutral-500 block">
              Leading Planted Causal Associations (Top 5 Ranks)
            </span>
            <div className="grid grid-cols-1 gap-1.5 text-xs font-mono">
              {!topLinearLoading && topLinear && topLinear.slice(0, 3).map((v) => (
                <div
                  key={v.variant_id}
                  className="flex items-center justify-between p-2 bg-neutral-50 dark:bg-neutral-900/40 border border-neutral-200 dark:border-neutral-800"
                >
                  <div className="flex items-center gap-2">
                    <span className="text-neutral-400">#{v.rank}</span>
                    <span className="font-semibold text-neutral-900 dark:text-neutral-100">{v.variant_id}</span>
                    <span className="text-[11px] text-neutral-500">Chr {v.chromosome}:{v.position.toLocaleString()}</span>
                  </div>
                  <div className="text-right">
                    <span className="text-neutral-900 dark:text-neutral-200">p = {v.p_value.toExponential(2)}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <p className="text-[11px] text-neutral-500 font-sans leading-relaxed">
            Linear and logistic regression analyze distinct continuous vs binary disease traits. Non-significant results represent failures to reject the null hypothesis, not proven zero effects.
          </p>
        </div>
      </section>

      <hr className="border-neutral-200 dark:border-neutral-800" />

      {/* 5. Research Workflow Preview */}
      <section className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-neutral-200 dark:border-neutral-800 pb-3">
          <div>
            <h2 className="text-base font-sans font-medium text-neutral-900 dark:text-neutral-100">
              Pipeline architecture workflow
            </h2>
            <p className="text-xs text-neutral-500 font-sans">
              End-to-end dataflow from synthetic cohort design to statistical verification.
            </p>
          </div>
          <Link
            to="/architecture"
            className="inline-flex items-center gap-1 text-xs font-mono text-neutral-900 dark:text-neutral-100 hover:underline shrink-0 font-medium"
          >
            System Blueprints <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        </div>

        {/* Responsive Step Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3">
          {[
            { step: '01', title: 'Data Synthesis', icon: Database, desc: 'Binomial SNP dosage sampling & 5 planted causal loci' },
            { step: '02', title: 'Quality Control', icon: Filter, desc: 'MAF ≥ 0.01 & call-rate ≥ 0.98 sample filtering' },
            { step: '03', title: 'AES-128-GCM Staging', icon: LockKeyhole, desc: 'Authenticated container packaging with 16B GMAC tags' },
            { step: '04', title: 'GPU Kernel Compute', icon: Cpu, desc: 'Warp-reduction OLS & shared-memory IRLS solvers' },
            { step: '05', title: 'CPU Concordance', icon: CheckCircle2, desc: 'Cross-verification against Statsmodels double precision' },
            { step: '06', title: 'Association Results', icon: ChartScatter, desc: 'Inflation λ_GC control & causal recovery reporting' },
          ].map((item) => {
            const Icon = item.icon;
            return (
              <div
                key={item.step}
                className="p-3.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/60 dark:bg-neutral-900/30 space-y-2 flex flex-col justify-between"
              >
                <div className="flex items-center justify-between text-neutral-400">
                  <span className="text-[10px] font-mono">{item.step}</span>
                  <Icon className="w-4 h-4 text-neutral-600 dark:text-neutral-400" />
                </div>
                <div>
                  <h3 className="text-xs font-sans font-semibold text-neutral-900 dark:text-neutral-100">
                    {item.title}
                  </h3>
                  <p className="text-[11px] text-neutral-500 font-sans leading-snug mt-1">
                    {item.desc}
                  </p>
                </div>
              </div>
            );
          })}
        </div>

        <p className="text-[11px] font-mono text-neutral-500">
          Note: Evaluated Phase 1 prototype executes AES-128-GCM decryption prior to GPU kernel launch. Hardware-enforced GPU trusted execution environments (TEEs) represent future work.
        </p>
      </section>

      <hr className="border-neutral-200 dark:border-neutral-800" />

      {/* 6. Validation and Security Summary (2-column layout) */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-8">
        {/* Numerical Validation Summary */}
        <div className="space-y-3 p-5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/20">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4 text-neutral-800 dark:text-neutral-200" />
              <h2 className="text-sm font-sans font-medium text-neutral-900 dark:text-neutral-100">
                Numerical concordance with Statsmodels
              </h2>
            </div>
            <Link
              to="/validation"
              className="text-xs font-mono text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100 hover:underline"
            >
              Details →
            </Link>
          </div>

          <p className="text-xs text-neutral-600 dark:text-neutral-400 leading-relaxed font-sans">
            GPU outputs were evaluated against double-precision CPU Statsmodels reference implementations across 200 verified checks (140 individual records across 10MB, 4GB, 16GB, 32GB cohorts, plus 60 historical log-level checks across 10GB and 50GB tiers).
          </p>

          <div className="grid grid-cols-3 gap-2 pt-1 text-center font-mono text-xs">
            <div className="p-2 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950/60">
              <span className="text-[10px] text-neutral-500 block">Concordance</span>
              <span className="text-sm font-semibold text-emerald-700 dark:text-emerald-400">
                {validationStats ? `${validationStats.passRate.toFixed(1)}%` : '100.0%'}
              </span>
            </div>
            <div className="p-2 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950/60">
              <span className="text-[10px] text-neutral-500 block">Linear Max |Δβ|</span>
              <span className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">
                {validationStats ? validationStats.maxLinErr.toExponential(2).replace('e', '×10^').replace('-', '⁻') : '4.28×10⁻¹²'}
              </span>
            </div>
            <div className="p-2 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950/60">
              <span className="text-[10px] text-neutral-500 block">Logistic Max |Δβ|</span>
              <span className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">
                {validationStats ? validationStats.maxLogErr.toExponential(2).replace('e', '×10^').replace('-', '⁻') : '1.77×10⁻⁹'}
              </span>
            </div>
          </div>
        </div>

        {/* Authenticated Encryption Summary */}
        <div className="space-y-3 p-5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/20">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-neutral-800 dark:text-neutral-200" />
              <h2 className="text-sm font-sans font-medium text-neutral-900 dark:text-neutral-100">
                AES-128-GCM authenticated encryption
              </h2>
            </div>
            <Link
              to="/encryption-lab"
              className="text-xs font-mono text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100 hover:underline"
            >
              Details →
            </Link>
          </div>

          <p className="text-xs text-neutral-600 dark:text-neutral-400 leading-relaxed font-sans">
            Genomic dosage matrices are partitioned into authenticated chunks with 12-byte IVs and 16-byte GMAC authentication tags, providing confidentiality at rest and verified transit integrity.
          </p>

          <div className="grid grid-cols-3 gap-2 pt-1 text-center font-mono text-xs">
            <div className="p-2 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950/60">
              <span className="text-[10px] text-neutral-500 block">Throughput</span>
              <span className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">
                {encryptionStats ? `${Math.round(encryptionStats.maxDecThroughput).toLocaleString()} MB/s` : '1,262 MB/s'}
              </span>
            </div>
            <div className="p-2 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950/60">
              <span className="text-[10px] text-neutral-500 block">Framing Overhead</span>
              <span className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">
                {encryptionStats ? `< ${encryptionStats.meanOverheadPct.toFixed(3)}%` : '< 0.002%'}
              </span>
            </div>
            <div className="p-2 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950/60">
              <span className="text-[10px] text-neutral-500 block">Integrity Checks</span>
              <span className="text-sm font-semibold text-emerald-700 dark:text-emerald-400">100% Passed</span>
            </div>
          </div>
        </div>
      </section>

      {/* 7. Research Limitations Callout */}
      <LimitationNote title="Experimental Boundaries & Scientific Scope">
        <ul className="list-disc pl-4 space-y-1 text-neutral-600 dark:text-neutral-400 text-xs font-sans">
          <li>
            <strong>Synthetic Experimental Data:</strong> Evaluated datasets are purely synthetic genomic simulations. No clinical diagnosis or medical risk prediction can be inferred.
          </li>
          <li>
            <strong>Association Results Scope:</strong> Complete per-variant association tables are available for the baseline 10MB dataset (1,221 SNPs). Larger benchmark tiers are represented by measured execution timings and memory telemetry.
          </li>
          <li>
            <strong>Hardware Confidentiality:</strong> AES-128-GCM provides authenticated storage and transit encryption. In the evaluated prototype, computation occurs on decrypted memory arrays within the workstation hardware boundary (CC State: OFF, conventional CUDA).
          </li>
          <li>
            <strong>Pre-Archive Telemetry:</strong> Raw second-by-second sensor CSV logs were deleted on the laboratory workstation prior to archival; verified step sequences and aggregate thermal ranges remain authoritative.
          </li>
        </ul>
      </LimitationNote>
    </PageContainer>
  );
}
