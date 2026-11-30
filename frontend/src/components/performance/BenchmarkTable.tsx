/**
 * src/components/performance/BenchmarkTable.tsx
 *
 * Searchable, sortable, and filterable table of individual benchmark executions.
 * Includes CSV data export for scientific reproducibility.
 */

import React, { useState, useMemo } from 'react';
import { Table, Search, Download, ArrowUpDown } from 'lucide-react';
import type { BenchmarkRun } from '@/lib/data/types';

export interface BenchmarkTableProps {
  runs: BenchmarkRun[];
  className?: string;
}

type SortField =
  | 'run_id'
  | 'dataset_tier'
  | 'model'
  | 'repetition_index'
  | 'sample_count'
  | 'analyzed_variants'
  | 'gpu_regression_ms'
  | 'total_wall_ms'
  | 'variants_per_sec_kernel'
  | 'observed_peak_vram_bytes';

export const BenchmarkTable: React.FC<BenchmarkTableProps> = ({
  runs,
  className = '',
}) => {
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [selectedTier, setSelectedTier] = useState<string>('all');
  const [selectedModel, setSelectedModel] = useState<string>('all');
  const [warmupFilter, setWarmupFilter] = useState<'all' | 'exclude' | 'only'>('exclude');
  const [sortField, setSortField] = useState<SortField>('dataset_tier');
  const [sortAsc, setSortAsc] = useState<boolean>(true);
  const [page, setPage] = useState<number>(1);
  const pageSize = 15;

  // Extract unique tiers
  const uniqueTiers = useMemo(() => {
    return Array.from(new Set(runs.map((r) => r.dataset_tier))).sort();
  }, [runs]);

  // Filter runs
  const filteredRuns = useMemo(() => {
    return runs.filter((r) => {
      // Warmup filter
      if (warmupFilter === 'exclude' && r.is_warmup) return false;
      if (warmupFilter === 'only' && !r.is_warmup) return false;

      // Tier filter
      if (selectedTier !== 'all' && r.dataset_tier !== selectedTier) return false;

      // Model filter
      if (selectedModel !== 'all' && r.model !== selectedModel) return false;

      // Search query
      if (searchQuery.trim() !== '') {
        const q = searchQuery.toLowerCase();
        const matchesId = r.run_id.toLowerCase().includes(q);
        const matchesTier = r.dataset_tier.toLowerCase().includes(q);
        const matchesModel = r.model.toLowerCase().includes(q);
        if (!matchesId && !matchesTier && !matchesModel) return false;
      }

      return true;
    });
  }, [runs, warmupFilter, selectedTier, selectedModel, searchQuery]);

  // Sort runs
  const sortedRuns = useMemo(() => {
    return [...filteredRuns].sort((a, b) => {
      const valA = a[sortField];
      const valB = b[sortField];

      if (typeof valA === 'string' && typeof valB === 'string') {
        return sortAsc ? valA.localeCompare(valB) : valB.localeCompare(valA);
      }

      const numA = Number(valA);
      const numB = Number(valB);
      return sortAsc ? numA - numB : numB - numA;
    });
  }, [filteredRuns, sortField, sortAsc]);

  // Paginated runs
  const totalPages = Math.ceil(sortedRuns.length / pageSize) || 1;
  const paginatedRuns = useMemo(() => {
    const start = (page - 1) * pageSize;
    return sortedRuns.slice(start, start + pageSize);
  }, [sortedRuns, page, pageSize]);

  // Toggle sort
  const handleSort = (field: SortField) => {
    if (sortField === field) {
      setSortAsc(!sortAsc);
    } else {
      setSortField(field);
      setSortAsc(true);
    }
  };

  // CSV Export handler
  const handleExportCsv = () => {
    const headers = [
      'run_id',
      'dataset_tier',
      'model',
      'repetition_index',
      'is_warmup',
      'benchmark_accepted',
      'sample_count',
      'analyzed_variants',
      'h2d_ms',
      'gpu_precomputation_ms',
      'gpu_regression_ms',
      'd2h_ms',
      'total_wall_ms',
      'variants_per_sec_kernel',
      'observed_peak_vram_bytes',
    ];

    const rows = sortedRuns.map((r) => [
      r.run_id,
      r.dataset_tier,
      r.model,
      r.repetition_index,
      r.is_warmup ? 'true' : 'false',
      r.benchmark_accepted ? 'true' : 'false',
      r.sample_count,
      r.analyzed_variants,
      r.h2d_ms,
      r.gpu_precomputation_ms,
      r.gpu_regression_ms,
      r.d2h_ms,
      r.total_wall_ms,
      r.variants_per_sec_kernel,
      r.observed_peak_vram_bytes,
    ]);

    const csvContent =
      'data:text/csv;charset=utf-8,' +
      [headers.join(','), ...rows.map((e) => e.join(','))].join('\n');

    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `geneticlab_benchmarks_${new Date().toISOString().slice(0, 10)}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div
      className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}
    >
      {/* Header */}
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Table className="w-5 h-5 text-neutral-900 dark:text-neutral-100" />
            <h3 className="font-mono text-base font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
              Individual Benchmark Execution Records
            </h3>
          </div>
          <p className="mt-1 text-xs text-neutral-600 dark:text-neutral-400">
            Granular execution parameters, timing phases, and throughput for all measured and warmup trials.
          </p>
        </div>

        <button
          onClick={handleExportCsv}
          className="flex items-center gap-2 px-3 py-1.5 rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-800 hover:bg-neutral-100 dark:hover:bg-neutral-700 text-xs font-mono font-semibold text-neutral-900 dark:text-neutral-100 transition-colors shadow-xs"
        >
          <Download className="w-3.5 h-3.5" />
          Export CSV ({sortedRuns.length} runs)
        </button>
      </div>

      {/* Filter and Search Bar */}
      <div className="p-4 border-b border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-950/30 flex flex-wrap items-center gap-3">
        {/* Search Input */}
        <div className="relative flex-1 min-w-[200px]">
          <Search className="w-4 h-4 text-neutral-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => {
              setSearchQuery(e.target.value);
              setPage(1);
            }}
            placeholder="Search run ID, tier, model..."
            className="w-full pl-9 pr-3 py-1.5 bg-white dark:bg-neutral-900 border border-neutral-200 dark:border-neutral-700 rounded-lg text-xs font-mono text-neutral-900 dark:text-neutral-100 placeholder:text-neutral-400 focus:outline-none focus:ring-1 focus:ring-neutral-400"
          />
        </div>

        {/* Tier Select */}
        <select
          value={selectedTier}
          onChange={(e) => {
            setSelectedTier(e.target.value);
            setPage(1);
          }}
          className="px-2.5 py-1.5 bg-white dark:bg-neutral-900 border border-neutral-200 dark:border-neutral-700 rounded-lg text-xs font-mono text-neutral-800 dark:text-neutral-200 focus:outline-none"
        >
          <option value="all">All Tiers</option>
          {uniqueTiers.map((t) => (
            <option key={t} value={t}>
              {t}
            </option>
          ))}
        </select>

        {/* Model Select */}
        <select
          value={selectedModel}
          onChange={(e) => {
            setSelectedModel(e.target.value);
            setPage(1);
          }}
          className="px-2.5 py-1.5 bg-white dark:bg-neutral-900 border border-neutral-200 dark:border-neutral-700 rounded-lg text-xs font-mono text-neutral-800 dark:text-neutral-200 focus:outline-none"
        >
          <option value="all">All Models</option>
          <option value="linear">Linear GWAS</option>
          <option value="logistic">Logistic GWAS</option>
        </select>

        {/* Warmup Filter */}
        <select
          value={warmupFilter}
          onChange={(e) => {
            setWarmupFilter(e.target.value as 'all' | 'exclude' | 'only');
            setPage(1);
          }}
          className="px-2.5 py-1.5 bg-white dark:bg-neutral-900 border border-neutral-200 dark:border-neutral-700 rounded-lg text-xs font-mono text-neutral-800 dark:text-neutral-200 focus:outline-none"
        >
          <option value="exclude">Exclude Warmups (Default)</option>
          <option value="all">Show All Runs (Inc. Warmup)</option>
          <option value="only">Warmup Runs Only</option>
        </select>
      </div>

      {/* Table Content */}
      <div className="overflow-x-auto">
        <table className="w-full text-left font-mono text-xs">
          <thead className="bg-neutral-100 dark:bg-neutral-800/60 text-neutral-700 dark:text-neutral-300 border-b border-neutral-200 dark:border-neutral-800">
            <tr>
              <th
                onClick={() => handleSort('run_id')}
                className="p-3 cursor-pointer hover:text-neutral-950 dark:hover:text-neutral-50"
              >
                <div className="flex items-center gap-1.5">
                  Run ID
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
              <th
                onClick={() => handleSort('dataset_tier')}
                className="p-3 cursor-pointer hover:text-neutral-950 dark:hover:text-neutral-50"
              >
                <div className="flex items-center gap-1.5">
                  Tier
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
              <th
                onClick={() => handleSort('model')}
                className="p-3 cursor-pointer hover:text-neutral-950 dark:hover:text-neutral-50"
              >
                <div className="flex items-center gap-1.5">
                  Model
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
              <th
                onClick={() => handleSort('repetition_index')}
                className="p-3 cursor-pointer text-center hover:text-neutral-950 dark:hover:text-neutral-50"
              >
                <div className="flex items-center justify-center gap-1.5">
                  Rep
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
              <th
                onClick={() => handleSort('sample_count')}
                className="p-3 cursor-pointer text-right hover:text-neutral-950 dark:hover:text-neutral-50"
              >
                <div className="flex items-center justify-end gap-1.5">
                  Samples N
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
              <th
                onClick={() => handleSort('analyzed_variants')}
                className="p-3 cursor-pointer text-right hover:text-neutral-950 dark:hover:text-neutral-50"
              >
                <div className="flex items-center justify-end gap-1.5">
                  Variants M
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
              <th
                onClick={() => handleSort('gpu_regression_ms')}
                className="p-3 cursor-pointer text-right hover:text-neutral-950 dark:hover:text-neutral-50"
              >
                <div className="flex items-center justify-end gap-1.5">
                  Kernel (ms)
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
              <th
                onClick={() => handleSort('total_wall_ms')}
                className="p-3 cursor-pointer text-right hover:text-neutral-950 dark:hover:text-neutral-50"
              >
                <div className="flex items-center justify-end gap-1.5">
                  Wall (ms)
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
              <th
                onClick={() => handleSort('variants_per_sec_kernel')}
                className="p-3 cursor-pointer text-right hover:text-neutral-950 dark:hover:text-neutral-50"
              >
                <div className="flex items-center justify-end gap-1.5">
                  Throughput (v/s)
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
              <th
                onClick={() => handleSort('observed_peak_vram_bytes')}
                className="p-3 cursor-pointer text-right hover:text-neutral-950 dark:hover:text-neutral-50"
              >
                <div className="flex items-center justify-end gap-1.5">
                  Peak VRAM
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-neutral-200 dark:divide-neutral-800 text-neutral-800 dark:text-neutral-200">
            {paginatedRuns.length > 0 ? (
              paginatedRuns.map((r) => {
                const vramMib = (r.observed_peak_vram_bytes / (1024 * 1024)).toFixed(1);
                return (
                  <tr
                    key={r.run_id}
                    className={`hover:bg-neutral-50 dark:hover:bg-neutral-800/40 transition-colors ${
                      r.is_warmup ? 'bg-amber-50/30 dark:bg-amber-950/10' : ''
                    }`}
                  >
                    <td className="p-3 font-semibold flex items-center gap-1.5">
                      {r.run_id}
                      {r.is_warmup && (
                        <span className="px-1.5 py-0.5 rounded text-[10px] bg-amber-200 dark:bg-amber-900/60 text-amber-900 dark:text-amber-200 font-bold uppercase">
                          Warmup
                        </span>
                      )}
                    </td>
                    <td className="p-3">{r.dataset_tier}</td>
                    <td className="p-3 uppercase font-semibold text-neutral-600 dark:text-neutral-400">
                      {r.model}
                    </td>
                    <td className="p-3 text-center">#{r.repetition_index}</td>
                    <td className="p-3 text-right">{r.sample_count.toLocaleString()}</td>
                    <td className="p-3 text-right">{r.analyzed_variants.toLocaleString()}</td>
                    <td className="p-3 text-right font-bold">{r.gpu_regression_ms.toFixed(2)}</td>
                    <td className="p-3 text-right">{r.total_wall_ms.toFixed(1)}</td>
                    <td className="p-3 text-right">{Math.round(r.variants_per_sec_kernel).toLocaleString()}</td>
                    <td className="p-3 text-right">{vramMib} MiB</td>
                  </tr>
                );
              })
            ) : (
              <tr>
                <td colSpan={10} className="p-8 text-center text-neutral-500 font-mono">
                  No benchmark runs matched the filter criteria.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Pagination Footer */}
      <div className="p-3.5 border-t border-neutral-200 dark:border-neutral-800 flex items-center justify-between text-xs font-mono text-neutral-600 dark:text-neutral-400">
        <div>
          Showing {paginatedRuns.length} of {sortedRuns.length} runs (Total dataset: {runs.length})
        </div>

        <div className="flex items-center gap-1">
          <button
            disabled={page <= 1}
            onClick={() => setPage(page - 1)}
            className="px-2.5 py-1 rounded border border-neutral-200 dark:border-neutral-700 disabled:opacity-40 hover:bg-neutral-100 dark:hover:bg-neutral-800"
          >
            Prev
          </button>
          <span className="px-2">
            Page {page} of {totalPages}
          </span>
          <button
            disabled={page >= totalPages}
            onClick={() => setPage(page + 1)}
            className="px-2.5 py-1 rounded border border-neutral-200 dark:border-neutral-700 disabled:opacity-40 hover:bg-neutral-100 dark:hover:bg-neutral-800"
          >
            Next
          </button>
        </div>
      </div>
    </div>
  );
};
