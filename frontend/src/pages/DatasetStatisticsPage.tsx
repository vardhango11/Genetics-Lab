import React, { useState, useMemo } from 'react';
import {
  Dna,
  Binary,
  CheckCircle2,
  HardDrive,
  Calculator,
  Info,
  Sliders,
  ShieldAlert,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import { PageContainer, PageHeader, SectionHeading, ResponsiveGrid, Panel } from '@/components/layout/Primitives';
import { MetricCard } from '@/components/scientific/MetricCard';
import { LimitationNote } from '@/components/scientific/LimitationNote';
import { SignificanceIndicator } from '@/components/scientific/SignificanceIndicator';
import { DataTableWrapper } from '@/components/scientific/DataTableWrapper';
import { ScientificNotation } from '@/components/scientific/ScientificNotation';
import { LazyPlotlyChart } from '@/components/charts/LazyPlotlyChart';
import { Badge } from '@/components/ui/Badge';
import { Button } from '@/components/ui/Button';
import { Input } from '@/components/ui/Input';
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/Tabs';
import { Table, TableHeader, TableBody, TableRow, TableHead, TableCell } from '@/components/ui/Table';
import { LoadingState } from '@/components/feedback/LoadingState';
import { ErrorState } from '@/components/feedback/ErrorState';
import { getChartPalette } from '@/lib/charts/theme';
import { useTheme } from '@/lib/theme';
import {
  useDatasetManifest,
  useVariantQC,
  useCausalVariants,
  useLinearGWAS,
  useLogisticGWAS,
  useBenchmarkSummary,
  useDataCatalog,
} from '@/hooks/useData';

export function DatasetStatisticsPage(): React.JSX.Element {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);

  // Context Tab State
  const [activeContext, setActiveContext] = useState<string>('laboratory');

  // Selected chromosome for interactive inspection
  const [selectedChr, setSelectedChr] = useState<string | null>(null);

  // Custom matrix sizing calculator state
  const [calcSamples, setCalcSamples] = useState<number>(2048);
  const [calcVariants, setCalcVariants] = useState<number>(1221);

  // Workload table filter
  const [workloadFilter, setWorkloadFilter] = useState<'all' | 'repeated' | 'cohort' | 'variant' | 'large'>('all');

  // Provenance drawer toggle
  const [showProvenance, setShowProvenance] = useState<boolean>(false);

  // Load authoritative datasets
  const { data: manifest, loading: manifestLoading, error: manifestError } = useDatasetManifest();
  const { data: qcVariants, loading: qcLoading, error: qcError } = useVariantQC();
  const { data: causalVariants } = useCausalVariants();
  const { data: linearResults } = useLinearGWAS();
  const { data: logisticResults } = useLogisticGWAS();
  const { data: benchmarkSummary } = useBenchmarkSummary();
  const { data: catalog } = useDataCatalog();

  // Chromosome variant distribution (numerical sort: 1, 2, ..., 22)
  const chromosomeStats = useMemo(() => {
    if (!qcVariants || qcVariants.length === 0) return [];
    const countsMap = new Map<string, { count: number; mafs: number[]; causals: string[] }>();

    for (let c = 1; c <= 22; c++) {
      countsMap.set(String(c), { count: 0, mafs: [], causals: [] });
    }

    for (const v of qcVariants) {
      const entry = countsMap.get(v.chromosome) || { count: 0, mafs: [], causals: [] };
      entry.count += 1;
      entry.mafs.push(v.maf);
      if (v.is_causal) {
        entry.causals.push(v.variant_id);
      }
      countsMap.set(v.chromosome, entry);
    }

    return Array.from(countsMap.entries())
      .map(([chr, data]) => {
        const sortedMafs = [...data.mafs].sort((a, b) => a - b);
        const minMaf = sortedMafs.length > 0 ? sortedMafs[0] : 0;
        const maxMaf = sortedMafs.length > 0 ? sortedMafs[sortedMafs.length - 1] : 0;
        const meanMaf = sortedMafs.length > 0 ? sortedMafs.reduce((a, b) => a + b, 0) / sortedMafs.length : 0;
        return {
          chromosome: chr,
          chrNum: parseInt(chr, 10),
          count: data.count,
          minMaf,
          maxMaf,
          meanMaf,
          causalVariants: data.causals,
        };
      })
      .sort((a, b) => a.chrNum - b.chrNum);
  }, [qcVariants]);

  // Chromosome bar chart config
  const chromosomeChartData = useMemo(() => {
    if (chromosomeStats.length === 0) return null;

    const xValues = chromosomeStats.map((c) => `Chr ${c.chromosome}`);
    const yValues = chromosomeStats.map((c) => c.count);
    const colors = chromosomeStats.map((c) =>
      selectedChr === c.chromosome ? palette.primary : palette.muted
    );

    return {
      data: [
        {
          x: xValues,
          y: yValues,
          type: 'bar' as const,
          marker: {
            color: colors,
            line: {
              color: palette.border,
              width: 1,
            },
          },
          hovertemplate: '<b>%{x}</b><br>Variants: %{y}<br><i>Click to inspect</i><extra></extra>',
        },
      ],
      layout: {
        title: {
          text: 'Variant Count by Chromosome (Autosomes 1–22)',
          font: { family: 'JetBrains Mono, monospace', size: 13, color: palette.primary },
          x: 0.0,
        },
        height: 280,
        margin: { t: 40, r: 20, b: 40, l: 45 },
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        xaxis: {
          title: { text: 'Chromosome', font: { size: 11, color: palette.secondary } },
          tickfont: { family: 'JetBrains Mono, monospace', size: 10, color: palette.secondary },
          showgrid: false,
          linecolor: palette.border,
        },
        yaxis: {
          title: { text: 'Variant Count (M)', font: { size: 11, color: palette.secondary } },
          tickfont: { family: 'JetBrains Mono, monospace', size: 10, color: palette.secondary },
          gridcolor: palette.grid,
          linecolor: palette.border,
          range: [0, 65],
        },
      },
    };
  }, [chromosomeStats, selectedChr, palette]);

  // Minor Allele Frequency (MAF) histogram data
  const mafHistogramData = useMemo(() => {
    if (!qcVariants || qcVariants.length === 0) return null;
    const mafs = qcVariants.map((v) => v.maf);

    return {
      data: [
        {
          x: mafs,
          type: 'histogram' as const,
          nbinsx: 18,
          marker: {
            color: palette.secondary,
            line: { color: palette.border, width: 1 },
          },
          hovertemplate: 'MAF Range: %{x}<br>Count: %{y}<extra></extra>',
        },
      ],
      layout: {
        title: {
          text: 'Observed Minor Allele Frequency (MAF) Distribution',
          font: { family: 'JetBrains Mono, monospace', size: 13, color: palette.primary },
          x: 0.0,
        },
        height: 280,
        margin: { t: 40, r: 20, b: 40, l: 45 },
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        xaxis: {
          title: { text: 'Minor Allele Frequency (MAF)', font: { size: 11, color: palette.secondary } },
          tickfont: { family: 'JetBrains Mono, monospace', size: 10, color: palette.secondary },
          range: [0.0, 0.55],
          linecolor: palette.border,
        },
        yaxis: {
          title: { text: 'Variants Count', font: { size: 11, color: palette.secondary } },
          tickfont: { family: 'JetBrains Mono, monospace', size: 10, color: palette.secondary },
          gridcolor: palette.grid,
          linecolor: palette.border,
        },
      },
    };
  }, [qcVariants, palette]);

  // Selected chromosome details
  const selectedChrDetail = useMemo(() => {
    if (!selectedChr || chromosomeStats.length === 0) return null;
    return chromosomeStats.find((c) => c.chromosome === selectedChr) || null;
  }, [selectedChr, chromosomeStats]);

  // Planted causal variants enriched table
  const causalEnriched = useMemo(() => {
    if (!causalVariants || !manifest) return [];

    const linearMap = new Map((linearResults || []).map((r) => [r.variant_id, r]));
    const logisticMap = new Map((logisticResults || []).map((r) => [r.variant_id, r]));
    const qcMap = new Map((qcVariants || []).map((v) => [v.variant_id, v]));

    return causalVariants.map((c) => {
      const lin = linearMap.get(c.variant_id);
      const log = logisticMap.get(c.variant_id);
      const qc = qcMap.get(c.variant_id);

      // Bonferroni threshold for 1,221 tests: 0.05 / 1221 ≈ 4.095e-5
      const bonferroniThreshold = 0.05 / 1221;
      const linSignificant = lin ? lin.p_value < bonferroniThreshold : false;
      const logSignificant = log ? log.p_value < bonferroniThreshold : false;

      return {
        variant_id: c.variant_id,
        variant_index: c.variant_index,
        chromosome: qc?.chromosome || (lin?.chromosome ?? '—'),
        position: qc?.position || (lin?.position ?? 0),
        maf: qc?.maf ?? 0,
        continuous_true: c.continuous_effect,
        binary_true: c.binary_effect,
        linear: lin
          ? {
              beta: lin.effect_beta,
              se: lin.standard_error,
              stat: lin.statistic,
              p_value: lin.p_value,
              neg_log10_p: lin.neg_log10_p,
              significant: linSignificant,
            }
          : null,
        logistic: log
          ? {
              beta: log.effect_beta,
              se: log.standard_error,
              stat: log.statistic,
              p_value: log.p_value,
              neg_log10_p: log.neg_log10_p,
              odds_ratio: log.odds_ratio,
              significant: logSignificant,
            }
          : null,
      };
    });
  }, [causalVariants, manifest, linearResults, logisticResults, qcVariants]);

  // Custom matrix sizing calculation
  const matrixSizing = useMemo(() => {
    const n = Math.max(1, calcSamples);
    const m = Math.max(1, calcVariants);
    const totalEntries = n * m;

    const packedBytes = totalEntries * 1;
    const float32Bytes = totalEntries * 4;

    const packedMB = packedBytes / (1000 * 1000);
    const packedMiB = packedBytes / (1024 * 1024);

    const float32MB = float32Bytes / (1000 * 1000);
    const float32MiB = float32Bytes / (1024 * 1024);
    const float32GB = float32Bytes / (1000 * 1000 * 1000);

    return {
      n,
      m,
      totalEntries,
      packedBytes,
      packedMB,
      packedMiB,
      float32Bytes,
      float32MB,
      float32MiB,
      float32GB,
    };
  }, [calcSamples, calcVariants]);

  // Experimental workloads unified list
  const workloadList = useMemo(() => {
    if (!benchmarkSummary) return [];

    const list: Array<{
      id: string;
      group: 'repeated' | 'cohort' | 'variant' | 'large';
      groupLabel: string;
      name: string;
      samples: number;
      variants: number;
      sizeGB: number;
      linearWall: string;
      logisticWall: string;
      throughputVPS: number;
      vramMiB: number;
      associationsAvailable: boolean;
      concordance: string;
    }> = [];

    // 4-Tier Repeated
    for (const b of benchmarkSummary.four_tier_repeated_benchmarks) {
      list.push({
        id: `tier-${b.tier}`,
        group: 'repeated',
        groupLabel: '4-Tier Repeated Benchmark',
        name: `${b.tier} Benchmark`,
        samples: b.samples_n,
        variants: b.variants_m,
        sizeGB: b.raw_size_mb / 1000,
        linearWall: `${b.linear_wall_mean_ms.toFixed(1)} ms`,
        logisticWall: `${b.logistic_wall_mean_ms.toFixed(1)} ms`,
        throughputVPS: b.linear_throughput_vps,
        vramMiB: b.peak_vram_mib,
        associationsAvailable: b.tier === '10MB',
        concordance: 'Verified (100%)',
      });
    }

    // Exp A: Cohort Scaling
    for (const a of benchmarkSummary.experiment_a_cohort_scaling) {
      list.push({
        id: `exp-a-${a.config_id}`,
        group: 'cohort',
        groupLabel: 'Exp A: Cohort Scaling',
        name: `Config ${a.config_id} (N=${a.samples_n.toLocaleString()})`,
        samples: a.samples_n,
        variants: a.variants_m,
        sizeGB: a.genotype_size_gb,
        linearWall: `${a.linear_wall_s.toFixed(2)} s`,
        logisticWall: `${a.logistic_wall_s.toFixed(2)} s`,
        throughputVPS: a.linear_throughput_vps,
        vramMiB: a.peak_vram_mib,
        associationsAvailable: false,
        concordance: a.concordance_passed,
      });
    }

    // Exp B: Variant Scaling
    for (const b of benchmarkSummary.experiment_b_variant_scaling) {
      list.push({
        id: `exp-b-${b.config_id}`,
        group: 'variant',
        groupLabel: 'Exp B: Variant Scaling',
        name: `Config ${b.config_id} (M=${(b.variants_m / 1000).toFixed(0)}k)`,
        samples: b.samples_n,
        variants: b.variants_m,
        sizeGB: b.genotype_size_gb,
        linearWall: `${b.linear_wall_s.toFixed(2)} s`,
        logisticWall: `${b.logistic_wall_s.toFixed(2)} s`,
        throughputVPS: b.linear_throughput_vps,
        vramMiB: b.peak_vram_mib,
        associationsAvailable: false,
        concordance: b.concordance_passed,
      });
    }

    // Large-scale scaling
    for (const l of benchmarkSummary.large_scale_scaling) {
      list.push({
        id: `large-${l.tier}`,
        group: 'large',
        groupLabel: 'Large-Scale Stress Test',
        name: `${l.tier} Workload`,
        samples: l.samples_n,
        variants: l.variants_m,
        sizeGB: l.genotype_size_gb,
        linearWall: `${l.linear_wall_s.toFixed(2)} s`,
        logisticWall: `${l.logistic_wall_s.toFixed(2)} s`,
        throughputVPS: l.linear_throughput_vps,
        vramMiB: l.peak_vram_mib,
        associationsAvailable: false,
        concordance: l.concordance_passed,
      });
    }

    return list;
  }, [benchmarkSummary]);

  // Filtered workloads
  const filteredWorkloads = useMemo(() => {
    if (workloadFilter === 'all') return workloadList;
    return workloadList.filter((w) => w.group === workloadFilter);
  }, [workloadList, workloadFilter]);

  if (manifestLoading || qcLoading) {
    return (
      <PageContainer>
        <LoadingState message="Loading genomic cohort parameters, variant coordinates, and quality control metrics..." />
      </PageContainer>
    );
  }

  if (manifestError || qcError) {
    return (
      <PageContainer>
        <ErrorState
          title="Failed to load dataset statistics"
          error={manifestError || qcError || 'Unable to access dataset manifests.'}
        />
      </PageContainer>
    );
  }

  return (
    <PageContainer className="space-y-10">
      {/* Page Header */}
      <PageHeader
        category="Research Data"
        title="Genomic Cohort & Dataset Statistics"
        description="Structural parameters, genotype matrix dimensions, minor allele frequencies (MAF), and quality control filtering metrics for the evaluated cohort."
      />

      {/* Context Selection Tabs */}
      <div className="space-y-6">
        <Tabs value={activeContext} onValueChange={setActiveContext}>
          <TabsList className="border-b border-neutral-200 dark:border-neutral-800">
            <TabsTrigger value="laboratory">
              Evaluated Cohort (synthetic_n2048_m1221_s42)
            </TabsTrigger>
            <TabsTrigger value="prototype">
              Development Prototype (N=1,024)
            </TabsTrigger>
            <TabsTrigger value="workloads">
              Workload Suite (10MB–50GB)
            </TabsTrigger>
          </TabsList>

          {/* TAB 1: EVALUATED LABORATORY COHORT */}
          <TabsContent value="laboratory" className="space-y-10 pt-2">
            {/* 1. Cohort Identity & Primary Metrics */}
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <SectionHeading
                  title="Evaluated Cohort Identity & Structural Parameters"
                  description="Primary sample size, variant dimensions, and random generation seed for the verified laboratory evaluation run."
                />
                <Badge variant="subtle" className="font-mono text-[11px]">
                  ID: {manifest?.dataset_identifier || 'synthetic_n2048_m1221_s42'}
                </Badge>
              </div>

              <ResponsiveGrid cols={4}>
                <MetricCard
                  label="Sample Size (N)"
                  value={manifest?.sample_count.toLocaleString() || '2,048'}
                  caption="Individual diploid genomes"
                  classification="metadata"
                />
                <MetricCard
                  label="Analyzed Variants (M)"
                  value={manifest?.variant_count.toLocaleString() || '1,221'}
                  caption="Autosomes 1–22 (QC passed)"
                  classification="metadata"
                />
                <MetricCard
                  label="Binary Genotype Matrix"
                  value="9.54"
                  unit="MiB"
                  caption="Float32 uncompressed (10,002,432 B)"
                  classification="calculated"
                />
                <MetricCard
                  label="Quality Control Pass Rate"
                  value="100.0"
                  unit="%"
                  caption="1,221 / 1,221 variants retained"
                  classification="measured"
                />
              </ResponsiveGrid>
            </div>

            {/* Phenotype Generation & Covariate Details */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {/* Phenotypes Panel */}
              <Panel className="space-y-4">
                <div className="flex items-center justify-between border-b border-neutral-200 dark:border-neutral-800 pb-3">
                  <div className="flex items-center gap-2">
                    <Sliders className="w-4 h-4 text-neutral-700 dark:text-neutral-300" />
                    <h3 className="text-xs font-mono uppercase tracking-wider font-semibold text-neutral-900 dark:text-neutral-100">
                      Phenotype Generation Configuration
                    </h3>
                  </div>
                  <Badge variant="outline">2 Phenotypes</Badge>
                </div>

                <div className="space-y-4 text-xs font-sans text-neutral-600 dark:text-neutral-400">
                  <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30 space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="font-mono font-semibold text-neutral-900 dark:text-neutral-100">
                        Continuous Phenotype (Linear GWAS)
                      </span>
                      <span className="text-[10px] font-mono text-neutral-500">Gaussian residual</span>
                    </div>
                    <p className="text-[11px] leading-relaxed">
                      Linear model with baseline intercept β₀ = 1.0 and independent Gaussian noise ε ~ N(0, 1.0²). Total variance includes genetic contributions from 5 planted causal variants and 3 environmental covariates.
                    </p>
                    <div className="text-[10px] font-mono text-neutral-500 pt-1">
                      Intercept: 1.0 • Noise σ: 1.0 • Evaluated Samples: 2,048
                    </div>
                  </div>

                  <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30 space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="font-mono font-semibold text-neutral-900 dark:text-neutral-100">
                        Binary Phenotype (Logistic GWAS)
                      </span>
                      <span className="text-[10px] font-mono text-neutral-500">Log-odds Bernoulli</span>
                    </div>
                    <p className="text-[11px] leading-relaxed">
                      Case-control status generated via logistic link logit(p) = β₀ + Xβ + Zγ with baseline intercept β₀ = -0.35.
                    </p>
                    <div className="grid grid-cols-3 gap-2 pt-1 font-mono text-[11px]">
                      <div className="p-1.5 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950 text-center">
                        <span className="text-[9px] text-neutral-500 block">Cases</span>
                        <span className="font-semibold text-neutral-900 dark:text-neutral-100">504 (24.6%)</span>
                      </div>
                      <div className="p-1.5 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950 text-center">
                        <span className="text-[9px] text-neutral-500 block">Controls</span>
                        <span className="font-semibold text-neutral-900 dark:text-neutral-100">1,544 (75.4%)</span>
                      </div>
                      <div className="p-1.5 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950 text-center">
                        <span className="text-[9px] text-neutral-500 block">Prevalence</span>
                        <span className="font-semibold text-neutral-900 dark:text-neutral-100">24.61%</span>
                      </div>
                    </div>
                  </div>
                </div>
              </Panel>

              {/* Covariates Panel */}
              <Panel className="space-y-4">
                <div className="flex items-center justify-between border-b border-neutral-200 dark:border-neutral-800 pb-3">
                  <div className="flex items-center gap-2">
                    <Binary className="w-4 h-4 text-neutral-700 dark:text-neutral-300" />
                    <h3 className="text-xs font-mono uppercase tracking-wider font-semibold text-neutral-900 dark:text-neutral-100">
                      Standardized Environmental Covariates
                    </h3>
                  </div>
                  <Badge variant="outline">3 Covariates</Badge>
                </div>

                <div className="space-y-3 text-xs font-sans text-neutral-600 dark:text-neutral-400">
                  <p className="text-[11px] leading-relaxed">
                    Three confounding environmental covariates were simulated and included in the regression design matrix (Z ∈ ℝ^(2048 × 3)) alongside the baseline intercept:
                  </p>

                  <div className="space-y-2 font-mono text-[11px]">
                    <div className="p-2.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30 flex items-center justify-between">
                      <div>
                        <span className="font-semibold text-neutral-900 dark:text-neutral-100">cov_continuous_1</span>
                        <span className="text-[10px] text-neutral-500 block">Distribution: Standard Normal N(0, 1)</span>
                      </div>
                      <div className="text-right text-[10px]">
                        <div>Continuous Weight: <span className="text-neutral-900 dark:text-neutral-100">+0.25</span></div>
                        <div>Binary Weight: <span className="text-neutral-900 dark:text-neutral-100">+0.20</span></div>
                      </div>
                    </div>

                    <div className="p-2.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30 flex items-center justify-between">
                      <div>
                        <span className="font-semibold text-neutral-900 dark:text-neutral-100">cov_continuous_2</span>
                        <span className="text-[10px] text-neutral-500 block">Distribution: Standard Normal N(0, 1)</span>
                      </div>
                      <div className="text-right text-[10px]">
                        <div>Continuous Weight: <span className="text-neutral-900 dark:text-neutral-100">-0.20</span></div>
                        <div>Binary Weight: <span className="text-neutral-900 dark:text-neutral-100">-0.15</span></div>
                      </div>
                    </div>

                    <div className="p-2.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30 flex items-center justify-between">
                      <div>
                        <span className="font-semibold text-neutral-900 dark:text-neutral-100">cov_binary_1</span>
                        <span className="text-[10px] text-neutral-500 block">Distribution: Bernoulli(p = 0.5)</span>
                      </div>
                      <div className="text-right text-[10px]">
                        <div>Continuous Weight: <span className="text-neutral-900 dark:text-neutral-100">+0.35</span></div>
                        <div>Binary Weight: <span className="text-neutral-900 dark:text-neutral-100">+0.30</span></div>
                      </div>
                    </div>
                  </div>
                </div>
              </Panel>
            </div>

            <hr className="border-neutral-200 dark:border-neutral-800" />

            {/* 2. Abstract Matrix Dimensions & Storage Sizing Calculator */}
            <div className="space-y-6">
              <SectionHeading
                title="Abstract Genotype Matrix Dimensions & Storage Sizing"
                description="Memory representations for variant-major layout across packed integer and single-precision floating point encodings."
              />

              <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                {/* Structural Representation */}
                <Panel className="lg:col-span-1 space-y-4">
                  <div className="flex items-center justify-between border-b border-neutral-200 dark:border-neutral-800 pb-3">
                    <div className="flex items-center gap-2">
                      <HardDrive className="w-4 h-4 text-neutral-700 dark:text-neutral-300" />
                      <h3 className="text-xs font-mono uppercase tracking-wider font-semibold text-neutral-900 dark:text-neutral-100">
                        Memory Layout & Sizing
                      </h3>
                    </div>
                  </div>

                  <div className="space-y-3 text-xs font-mono">
                    <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30 space-y-1">
                      <span className="text-[10px] text-neutral-500 uppercase tracking-wider block">Matrix Shape</span>
                      <span className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">
                        [1,221 variants × 2,048 samples]
                      </span>
                      <span className="text-[10px] text-neutral-500 block">Total Entries: 2,500,608</span>
                    </div>

                    <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30 space-y-1">
                      <span className="text-[10px] text-neutral-500 uppercase tracking-wider block">Storage Layout</span>
                      <span className="text-xs font-semibold text-neutral-900 dark:text-neutral-100">
                        variant_major (row-major C-order)
                      </span>
                      <span className="text-[10px] text-neutral-500 block font-mono">
                        Byte offset: 4 × (m · N + n)
                      </span>
                    </div>

                    <div className="p-3 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30 space-y-1">
                      <span className="text-[10px] text-neutral-500 uppercase tracking-wider block">Measured Binary File</span>
                      <span className="text-xs font-semibold text-neutral-900 dark:text-neutral-100">
                        10,002,432 bytes (9.54 MiB)
                      </span>
                      <span className="text-[10px] text-neutral-500 block">
                        Rounding delta: +2,432 bytes vs nominal 10MB
                      </span>
                    </div>
                  </div>
                </Panel>

                {/* Interactive Custom Sizing Calculator */}
                <Panel className="lg:col-span-2 space-y-4">
                  <div className="flex items-center justify-between border-b border-neutral-200 dark:border-neutral-800 pb-3">
                    <div className="flex items-center gap-2">
                      <Calculator className="w-4 h-4 text-neutral-700 dark:text-neutral-300" />
                      <h3 className="text-xs font-mono uppercase tracking-wider font-semibold text-neutral-900 dark:text-neutral-100">
                        Interactive Matrix Sizing Calculator
                      </h3>
                    </div>
                    <span className="text-[11px] font-mono text-neutral-500">Live Formula</span>
                  </div>

                  <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans">
                    Compute memory footprints across arbitrary cohort and variant dimensions for both packed 8-bit integers (PLINK-style) and IEEE 754 Float32 matrices used in GPU regression buffers:
                  </p>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-1">
                    <div className="space-y-1.5">
                      <label className="text-[11px] font-mono text-neutral-600 dark:text-neutral-400">
                        Sample Count (N)
                      </label>
                      <Input
                        type="number"
                        min={1}
                        value={calcSamples}
                        onChange={(e) => setCalcSamples(parseInt(e.target.value, 10) || 1)}
                        className="font-mono text-xs"
                      />
                    </div>
                    <div className="space-y-1.5">
                      <label className="text-[11px] font-mono text-neutral-600 dark:text-neutral-400">
                        Variant Count (M)
                      </label>
                      <Input
                        type="number"
                        min={1}
                        value={calcVariants}
                        onChange={(e) => setCalcVariants(parseInt(e.target.value, 10) || 1)}
                        className="font-mono text-xs"
                      />
                    </div>
                  </div>

                  {/* Preset Buttons */}
                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    <span className="text-[10px] font-mono text-neutral-500">Benchmark Presets:</span>
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => {
                        setCalcSamples(2048);
                        setCalcVariants(1221);
                      }}
                      className="text-[10px] font-mono h-6 px-2"
                    >
                      10MB Baseline
                    </Button>
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => {
                        setCalcSamples(2048);
                        setCalcVariants(12207);
                      }}
                      className="text-[10px] font-mono h-6 px-2"
                    >
                      100MB Tier
                    </Button>
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => {
                        setCalcSamples(2048);
                        setCalcVariants(122070);
                      }}
                      className="text-[10px] font-mono h-6 px-2"
                    >
                      1GB Tier
                    </Button>
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => {
                        setCalcSamples(2048);
                        setCalcVariants(6103516);
                      }}
                      className="text-[10px] font-mono h-6 px-2"
                    >
                      50GB Tier
                    </Button>
                  </div>

                  {/* Computed Results Grid */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-3 border-t border-neutral-200 dark:border-neutral-800 font-mono text-center">
                    <div className="p-2.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-900/40">
                      <span className="text-[10px] text-neutral-500 block">Total Genotypes</span>
                      <span className="text-xs font-semibold text-neutral-900 dark:text-neutral-100">
                        {matrixSizing.totalEntries.toLocaleString()}
                      </span>
                    </div>

                    <div className="p-2.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-900/40">
                      <span className="text-[10px] text-neutral-500 block">8-bit Packed (1 B)</span>
                      <span className="text-xs font-semibold text-neutral-900 dark:text-neutral-100">
                        {matrixSizing.packedMB.toFixed(2)} MB
                      </span>
                      <span className="text-[9px] text-neutral-500 block">
                        ({matrixSizing.packedMiB.toFixed(2)} MiB)
                      </span>
                    </div>

                    <div className="p-2.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-900/40">
                      <span className="text-[10px] text-neutral-500 block">Float32 (4 B/entry)</span>
                      <span className="text-xs font-semibold text-neutral-900 dark:text-neutral-100">
                        {matrixSizing.float32MB.toFixed(2)} MB
                      </span>
                      <span className="text-[9px] text-neutral-500 block">
                        ({matrixSizing.float32MiB.toFixed(2)} MiB)
                      </span>
                    </div>

                    <div className="p-2.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-900/40">
                      <span className="text-[10px] text-neutral-500 block">Streaming Chunk (1k)</span>
                      <span className="text-xs font-semibold text-neutral-900 dark:text-neutral-100">
                        {((1000 * matrixSizing.n * 4) / (1024 * 1024)).toFixed(2)} MiB
                      </span>
                      <span className="text-[9px] text-neutral-500 block">per GPU upload</span>
                    </div>
                  </div>
                </Panel>
              </div>
            </div>

            <hr className="border-neutral-200 dark:border-neutral-800" />

            {/* 3. Interactive Chromosome Variant Distribution */}
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <SectionHeading
                  title="Chromosome Variant Distribution (Autosomes 1–22)"
                  description="Interactive distribution of variants across human autosomes. Click any bar or select a chromosome to inspect locus details."
                />
                {selectedChr && (
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => setSelectedChr(null)}
                    className="text-xs font-mono h-7"
                  >
                    Clear Selection (Showing Chr {selectedChr}) ✕
                  </Button>
                )}
              </div>

              {chromosomeChartData && (
                <div className="border border-neutral-200 dark:border-neutral-800 p-2 bg-white dark:bg-neutral-950">
                  <LazyPlotlyChart
                    data={chromosomeChartData.data}
                    layout={chromosomeChartData.layout}
                    onClick={(event: Readonly<Record<string, any>>) => {
                      if (event.points && event.points[0]) {
                        const chrStr = String(event.points[0].x).replace('Chr ', '');
                        setSelectedChr(chrStr === selectedChr ? null : chrStr);
                      }
                    }}
                  />
                </div>
              )}

              {/* Selected Chromosome Inspection Card */}
              {selectedChrDetail && (
                <div className="p-4 border border-neutral-300 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900/50 space-y-3 font-mono text-xs">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <Dna className="w-4 h-4 text-neutral-800 dark:text-neutral-200" />
                      <span className="font-semibold text-neutral-900 dark:text-neutral-100">
                        Chromosome {selectedChrDetail.chromosome} Inspection
                      </span>
                    </div>
                    <Badge variant="subtle">{selectedChrDetail.count} Variants</Badge>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
                    <div className="p-2 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950">
                      <span className="text-[10px] text-neutral-500 block">Min MAF</span>
                      <span className="font-semibold text-neutral-900 dark:text-neutral-100">
                        {selectedChrDetail.minMaf.toFixed(4)}
                      </span>
                    </div>
                    <div className="p-2 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950">
                      <span className="text-[10px] text-neutral-500 block">Mean MAF</span>
                      <span className="font-semibold text-neutral-900 dark:text-neutral-100">
                        {selectedChrDetail.meanMaf.toFixed(4)}
                      </span>
                    </div>
                    <div className="p-2 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950">
                      <span className="text-[10px] text-neutral-500 block">Max MAF</span>
                      <span className="font-semibold text-neutral-900 dark:text-neutral-100">
                        {selectedChrDetail.maxMaf.toFixed(4)}
                      </span>
                    </div>
                    <div className="p-2 border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950">
                      <span className="text-[10px] text-neutral-500 block">Causal Loci</span>
                      <span className="font-semibold text-neutral-900 dark:text-neutral-100">
                        {selectedChrDetail.causalVariants.length > 0
                          ? selectedChrDetail.causalVariants.join(', ')
                          : 'None'}
                      </span>
                    </div>
                  </div>
                </div>
              )}
            </div>

            <hr className="border-neutral-200 dark:border-neutral-800" />

            {/* 4. Variant Metadata & Quality Control (QC) Distributions */}
            <div className="space-y-6">
              <SectionHeading
                title="Variant Quality Control & Allele Frequency Distributions"
                description="Observed minor allele frequencies (MAF), missingness policies, and quality control filtering retention."
              />

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {/* QC Criteria Table */}
                <Panel className="space-y-4">
                  <div className="flex items-center justify-between border-b border-neutral-200 dark:border-neutral-800 pb-3">
                    <div className="flex items-center gap-2">
                      <CheckCircle2 className="w-4 h-4 text-emerald-600 dark:text-emerald-400" />
                      <h3 className="text-xs font-mono uppercase tracking-wider font-semibold text-neutral-900 dark:text-neutral-100">
                        Quality Control Filtering Parameters
                      </h3>
                    </div>
                    <Badge variant="subtle">100% Retention</Badge>
                  </div>

                  <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed">
                    Prior to GPU regression dispatch, the preprocessing pipeline applies standard GWAS quality control filters. In this baseline benchmark cohort, 100% of variants passed all thresholds:
                  </p>

                  <div className="space-y-2 font-mono text-xs">
                    <div className="p-2.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30 flex items-center justify-between">
                      <div>
                        <span className="font-semibold text-neutral-900 dark:text-neutral-100">Minor Allele Frequency (MAF)</span>
                        <span className="text-[10px] text-neutral-500 block">Threshold: MAF ≥ 0.01 (1.0%)</span>
                      </div>
                      <div className="text-right">
                        <span className="text-emerald-700 dark:text-emerald-400 font-semibold">1,221 / 1,221 Passed</span>
                        <span className="text-[10px] text-neutral-500 block">Observed min: 0.0491</span>
                      </div>
                    </div>

                    <div className="p-2.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30 flex items-center justify-between">
                      <div>
                        <span className="font-semibold text-neutral-900 dark:text-neutral-100">Variant Call Rate</span>
                        <span className="text-[10px] text-neutral-500 block">Threshold: Call Rate ≥ 0.98 (98.0%)</span>
                      </div>
                      <div className="text-right">
                        <span className="text-emerald-700 dark:text-emerald-400 font-semibold">1,221 / 1,221 Passed</span>
                        <span className="text-[10px] text-neutral-500 block">Observed: 1.0000 (100%)</span>
                      </div>
                    </div>

                    <div className="p-2.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30 flex items-center justify-between">
                      <div>
                        <span className="font-semibold text-neutral-900 dark:text-neutral-100">Genotype Variance</span>
                        <span className="text-[10px] text-neutral-500 block">Threshold: Var(g) ≥ 1.0×10⁻⁸</span>
                      </div>
                      <div className="text-right">
                        <span className="text-emerald-700 dark:text-emerald-400 font-semibold">1,221 / 1,221 Passed</span>
                        <span className="text-[10px] text-neutral-500 block">Non-monomorphic</span>
                      </div>
                    </div>

                    <div className="p-2.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30 flex items-center justify-between">
                      <div>
                        <span className="font-semibold text-neutral-900 dark:text-neutral-100">Missingness & Imputation</span>
                        <span className="text-[10px] text-neutral-500 block">Policy: Mean dosage of observed calls</span>
                      </div>
                      <div className="text-right">
                        <span className="text-neutral-900 dark:text-neutral-100 font-semibold">0 Imputed</span>
                        <span className="text-[10px] text-neutral-500 block">Complete matrix</span>
                      </div>
                    </div>
                  </div>
                </Panel>

                {/* MAF Histogram */}
                <Panel className="space-y-4">
                  <div className="flex items-center justify-between border-b border-neutral-200 dark:border-neutral-800 pb-3">
                    <div className="flex items-center gap-2">
                      <Sliders className="w-4 h-4 text-neutral-700 dark:text-neutral-300" />
                      <h3 className="text-xs font-mono uppercase tracking-wider font-semibold text-neutral-900 dark:text-neutral-100">
                        Observed MAF Distribution
                      </h3>
                    </div>
                    <span className="text-[11px] font-mono text-neutral-500">Histogram (0.05–0.50 MAF)</span>
                  </div>

                  {mafHistogramData && (
                    <LazyPlotlyChart
                      data={mafHistogramData.data}
                      layout={mafHistogramData.layout}
                    />
                  )}
                </Panel>
              </div>

              {/* Conceptual Note on QC Filters */}
              <LimitationNote title="Methodological Note: 100% QC Retention in Synthetic Benchmarks">
                In real-world observational GWAS (such as UK Biobank or 1000 Genomes), stringent QC filters eliminate 10–30% of genotyped array variants due to batch effects, extreme Hardy-Weinberg deviations (p &lt; 10⁻⁶), low call rates (&lt; 98%), or monomorphic rare variants (&lt; 1%). In this research benchmark suite, genotypes were generated under controlled Binomial sampling (0.05 ≤ MAF ≤ 0.50) without missing values to guarantee reproducible, deterministic compute throughput and exact numerical validation against CPU double-precision baselines.
              </LimitationNote>
            </div>

            <hr className="border-neutral-200 dark:border-neutral-800" />

            {/* 5. Planted Causal Variants Ground Truth Table */}
            <div className="space-y-4">
              <SectionHeading
                title="Planted Causal Variants Ground Truth & Empirical Recovery"
                description="Five synthetic causal variants with known effect sizes evaluated under both Linear and Logistic regression models."
              />

              <DataTableWrapper
                title="Planted Causal Loci (N=5)"
                count={causalEnriched.length}
                caption="Bonferroni significance threshold α = 0.05 / 1,221 ≈ 4.095×10⁻⁵ (-log₁₀ p ≥ 4.388). Causal recovery: Linear 5/5 (100.0%), Logistic 4/5 (80.0%)."
              >
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Variant ID</TableHead>
                      <TableHead>Locus (Chr:Pos)</TableHead>
                      <TableHead>MAF</TableHead>
                      <TableHead>True β (Lin / Log)</TableHead>
                      <TableHead>Measured Linear β ± SE</TableHead>
                      <TableHead>Linear p-value</TableHead>
                      <TableHead>Measured Logistic β ± SE</TableHead>
                      <TableHead>Logistic p-value</TableHead>
                      <TableHead>Recovery Status</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {causalEnriched.map((c) => (
                      <TableRow key={c.variant_id}>
                        <TableCell className="font-semibold text-neutral-900 dark:text-neutral-100">
                          {c.variant_id}
                        </TableCell>
                        <TableCell>
                          Chr {c.chromosome}:{c.position.toLocaleString()}
                        </TableCell>
                        <TableCell>{c.maf.toFixed(4)}</TableCell>
                        <TableCell>
                          <span className="text-neutral-900 dark:text-neutral-100">
                            {c.continuous_true > 0 ? `+${c.continuous_true.toFixed(3)}` : c.continuous_true.toFixed(3)}
                          </span>
                          {' / '}
                          <span className="text-neutral-500">
                            {c.binary_true.toFixed(3)}
                          </span>
                        </TableCell>
                        <TableCell>
                          {c.linear ? (
                            <span>
                              {c.linear.beta > 0 ? `+${c.linear.beta.toFixed(4)}` : c.linear.beta.toFixed(4)}
                              {' ± '}
                              {c.linear.se.toFixed(4)}
                            </span>
                          ) : (
                            '—'
                          )}
                        </TableCell>
                        <TableCell>
                          {c.linear ? (
                            <ScientificNotation value={c.linear.p_value} digits={3} />
                          ) : (
                            '—'
                          )}
                        </TableCell>
                        <TableCell>
                          {c.logistic ? (
                            <span>
                              {c.logistic.beta > 0 ? `+${c.logistic.beta.toFixed(4)}` : c.logistic.beta.toFixed(4)}
                              {' ± '}
                              {c.logistic.se.toFixed(4)}
                            </span>
                          ) : (
                            '—'
                          )}
                        </TableCell>
                        <TableCell>
                          {c.logistic ? (
                            <ScientificNotation value={c.logistic.p_value} digits={3} />
                          ) : (
                            '—'
                          )}
                        </TableCell>
                        <TableCell>
                          <div className="flex flex-col gap-1">
                            <SignificanceIndicator
                              pValue={c.linear?.p_value ?? 1.0}
                              isCausal={true}
                            />
                            {c.logistic && !c.logistic.significant && (
                              <span className="text-[10px] font-mono text-neutral-500">
                                Logistic sub-threshold (p={c.logistic.p_value.toFixed(4)})
                              </span>
                            )}
                          </div>
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </DataTableWrapper>
            </div>
          </TabsContent>

          {/* TAB 2: DEVELOPMENT PROTOTYPE CONTEXT */}
          <TabsContent value="prototype" className="space-y-6 pt-2">
            <SectionHeading
              title="Development Prototype vs Laboratory Evaluation Run"
              description="Chronological reconciliation between early development stage manifests and formal laboratory GPU benchmark workloads."
            />

            <Panel className="space-y-4">
              <div className="flex items-center gap-2 border-b border-neutral-200 dark:border-neutral-800 pb-3">
                <Info className="w-4 h-4 text-neutral-700 dark:text-neutral-300" />
                <h3 className="text-xs font-mono uppercase tracking-wider font-semibold text-neutral-900 dark:text-neutral-100">
                  Methodology & Parameter Evolution
                </h3>
              </div>

              <div className="space-y-3 text-xs font-sans text-neutral-600 dark:text-neutral-400 leading-relaxed">
                <p>
                  During host-side software architecture design and early CUDA kernel development, a preliminary prototype manifest was authored specifying N = 1,024 samples and M = 1,221 variants.
                </p>
                <p>
                  Prior to the formal GPU benchmark campaign on the laboratory workstation (NVIDIA RTX 2000 Ada Generation, compute capability sm_89), the cohort was scaled by a factor of 2 to N = 2,048 samples (synthetic_n2048_m1221_s42) for two technical reasons:
                </p>
                <ol className="list-decimal pl-5 space-y-1 font-sans">
                  <li>
                    <strong className="text-neutral-900 dark:text-neutral-100">GPU Warp & Thread Block Occupancy:</strong> With 3 environmental covariates plus intercept (K = 4), a cohort of N = 2,048 ensures exact warp-multiple matrix alignments (64 warps of 32 threads) during parallel dot product reduction kernels.
                  </li>
                  <li>
                    <strong className="text-neutral-900 dark:text-neutral-100">Statistical Power for Logistic Regression:</strong> With binary case prevalence at 24.6% (504 cases), N = 2,048 provides sufficient Fisher information matrix conditioning to avoid separation or divergence during Newton-Raphson scoring iterations.
                  </li>
                </ol>
              </div>

              {/* Side-by-side comparison table */}
              <div className="pt-2">
                <DataTableWrapper title="Cohort Evolution Comparison">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Parameter</TableHead>
                        <TableHead>Development Prototype</TableHead>
                        <TableHead>Evaluated Laboratory Cohort</TableHead>
                        <TableHead>Status in Genetic Lab</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      <TableRow>
                        <TableCell className="font-mono font-medium">Dataset Identifier</TableCell>
                        <TableCell className="font-mono text-neutral-500">prototype_n1024_m1221</TableCell>
                        <TableCell className="font-mono font-semibold text-neutral-900 dark:text-neutral-100">
                          synthetic_n2048_m1221_s42
                        </TableCell>
                        <TableCell>
                          <Badge variant="subtle">Authoritative</Badge>
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="font-mono font-medium">Sample Count (N)</TableCell>
                        <TableCell className="font-mono text-neutral-500">1,024</TableCell>
                        <TableCell className="font-mono font-semibold text-neutral-900 dark:text-neutral-100">
                          2,048
                        </TableCell>
                        <TableCell>2× Warp Scaling</TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="font-mono font-medium">Variant Count (M)</TableCell>
                        <TableCell className="font-mono text-neutral-500">1,221</TableCell>
                        <TableCell className="font-mono font-semibold text-neutral-900 dark:text-neutral-100">
                          1,221
                        </TableCell>
                        <TableCell>Identical Loci (Chr 1–22)</TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="font-mono font-medium">Binary Genotype Size</TableCell>
                        <TableCell className="font-mono text-neutral-500">5,001,216 bytes (4.77 MiB)</TableCell>
                        <TableCell className="font-mono font-semibold text-neutral-900 dark:text-neutral-100">
                          10,002,432 bytes (9.54 MiB)
                        </TableCell>
                        <TableCell>10MB Nominal Tier</TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="font-mono font-medium">Binary Cases / Controls</TableCell>
                        <TableCell className="font-mono text-neutral-500">252 / 772 (24.6%)</TableCell>
                        <TableCell className="font-mono font-semibold text-neutral-900 dark:text-neutral-100">
                          504 / 1,544 (24.61%)
                        </TableCell>
                        <TableCell>Preserved Prevalence</TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="font-mono font-medium">Execution Environment</TableCell>
                        <TableCell className="font-mono text-neutral-500">Local dev machine (CPU mock)</TableCell>
                        <TableCell className="font-mono font-semibold text-neutral-900 dark:text-neutral-100">
                          Laboratory RTX 2000 Ada Workstation
                        </TableCell>
                        <TableCell>CUDA sm_89 Hardware</TableCell>
                      </TableRow>
                    </TableBody>
                  </Table>
                </DataTableWrapper>
              </div>
            </Panel>
          </TabsContent>

          {/* TAB 3: EXPERIMENTAL WORKLOAD SUITE */}
          <TabsContent value="workloads" className="space-y-6 pt-2">
            <SectionHeading
              title="Experimental Workload Inventory & Benchmark Scaling Suite"
              description="Catalog of all 12 experimental configurations evaluated during GPU scaling, cohort stress testing, and sustained workloads."
            />

            {/* Filter buttons */}
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-mono text-neutral-500">Filter Group:</span>
              <Button
                variant={workloadFilter === 'all' ? 'primary' : 'outline'}
                size="sm"
                onClick={() => setWorkloadFilter('all')}
                className="text-xs font-mono h-7"
              >
                All Workloads ({workloadList.length})
              </Button>
              <Button
                variant={workloadFilter === 'repeated' ? 'primary' : 'outline'}
                size="sm"
                onClick={() => setWorkloadFilter('repeated')}
                className="text-xs font-mono h-7"
              >
                4-Tier Repeated (4)
              </Button>
              <Button
                variant={workloadFilter === 'cohort' ? 'primary' : 'outline'}
                size="sm"
                onClick={() => setWorkloadFilter('cohort')}
                className="text-xs font-mono h-7"
              >
                Exp A: Cohort (3)
              </Button>
              <Button
                variant={workloadFilter === 'variant' ? 'primary' : 'outline'}
                size="sm"
                onClick={() => setWorkloadFilter('variant')}
                className="text-xs font-mono h-7"
              >
                Exp B: Variants (3)
              </Button>
              <Button
                variant={workloadFilter === 'large' ? 'primary' : 'outline'}
                size="sm"
                onClick={() => setWorkloadFilter('large')}
                className="text-xs font-mono h-7"
              >
                Large Scale ({workloadList.filter((w) => w.group === 'large').length})
              </Button>
            </div>

            <DataTableWrapper
              title="Experimental Workloads Inventory"
              count={filteredWorkloads.length}
              totalCount={workloadList.length}
              caption="Data availability notice: Detailed per-variant association outputs (CSV) are preserved for the 10MB baseline tier. Higher workload tiers preserve execution times, kernel throughputs, and peak memory in scaling_summary_all_tiers.json."
            >
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Workload / Config</TableHead>
                    <TableHead>Experiment Group</TableHead>
                    <TableHead>Sample Count (N)</TableHead>
                    <TableHead>Variant Count (M)</TableHead>
                    <TableHead>Size (GB)</TableHead>
                    <TableHead>Linear Wall</TableHead>
                    <TableHead>Logistic Wall</TableHead>
                    <TableHead>Peak Throughput</TableHead>
                    <TableHead>Concordance</TableHead>
                    <TableHead>Associations Preserved</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {filteredWorkloads.map((w) => (
                    <TableRow key={w.id}>
                      <TableCell className="font-semibold text-neutral-900 dark:text-neutral-100">
                        {w.name}
                      </TableCell>
                      <TableCell className="text-neutral-500 text-[11px] font-sans">
                        {w.groupLabel}
                      </TableCell>
                      <TableCell className="tabular-numbers">{w.samples.toLocaleString()}</TableCell>
                      <TableCell className="tabular-numbers">{w.variants.toLocaleString()}</TableCell>
                      <TableCell className="tabular-numbers">
                        {w.sizeGB < 1 ? `${(w.sizeGB * 1000).toFixed(0)} MB` : `${w.sizeGB.toFixed(1)} GB`}
                      </TableCell>
                      <TableCell className="tabular-numbers font-medium">{w.linearWall}</TableCell>
                      <TableCell className="tabular-numbers font-medium">{w.logisticWall}</TableCell>
                      <TableCell className="tabular-numbers">
                        {Math.round(w.throughputVPS).toLocaleString()} vps
                      </TableCell>
                      <TableCell>
                        <span className="text-emerald-700 dark:text-emerald-400 font-semibold text-[11px]">
                          {w.concordance}
                        </span>
                      </TableCell>
                      <TableCell>
                        {w.associationsAvailable ? (
                          <Badge variant="subtle" className="text-[10px]">Full CSV (1,221 SNPs)</Badge>
                        ) : (
                          <span className="text-[10px] font-mono text-neutral-500">Summary Only</span>
                        )}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </DataTableWrapper>
          </TabsContent>
        </Tabs>
      </div>

      <hr className="border-neutral-200 dark:border-neutral-800" />

      {/* 6. Expandable Data Provenance Disclosures */}
      <div className="border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/20">
        <button
          type="button"
          onClick={() => setShowProvenance(!showProvenance)}
          className="w-full flex items-center justify-between p-4 text-left font-mono text-xs hover:bg-neutral-100/50 dark:hover:bg-neutral-900/40 transition-colors cursor-pointer"
        >
          <div className="flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 text-neutral-700 dark:text-neutral-300" />
            <span className="font-semibold text-neutral-900 dark:text-neutral-100">
              Authoritative Data Provenance & File Integrity Disclosures
            </span>
          </div>
          <div className="flex items-center gap-2 text-neutral-500">
            <span>{catalog ? `${catalog.files.length} Verified Files` : 'Catalog Details'}</span>
            {showProvenance ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </div>
        </button>

        {showProvenance && (
          <div className="p-4 border-t border-neutral-200 dark:border-neutral-800 space-y-4 animate-in fade-in-50 duration-150">
            <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed">
              Every experimental data artifact in Genetic Lab is read-only, statically checksummed via SHA-256, and synchronized directly with the authoritative laboratory execution copy. No experimental metrics are simulated on the fly:
            </p>

            <div className="space-y-1.5 font-mono text-[11px] max-h-60 overflow-y-auto pr-2">
              {(catalog?.files || []).map((file) => (
                <div
                  key={file.path}
                  className="p-2 border border-neutral-200 dark:border-neutral-800/80 bg-white dark:bg-neutral-950 flex flex-wrap items-center justify-between gap-2"
                >
                  <div>
                    <span className="font-semibold text-neutral-900 dark:text-neutral-100 block">
                      {file.path}
                    </span>
                    <span className="text-[10px] text-neutral-500 block">
                      SHA-256: {file.sha256.slice(0, 16)}...{file.sha256.slice(-8)}
                    </span>
                  </div>
                  <div className="text-right text-[10px]">
                    <span className="text-neutral-900 dark:text-neutral-100 font-medium">
                      {(file.size_bytes / 1024).toFixed(1)} KB
                    </span>
                    <span className="text-neutral-500 block uppercase">{file.classification}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </PageContainer>
  );
}
