/**
 * src/components/validation/ValidationTable.tsx
 *
 * Searchable, sortable, and filterable table of all 50 laboratory validation records.
 * Provides instant record inspection and CSV export for research verification.
 */

import React, { useState, useMemo } from 'react';
import { Search, Download, ArrowUpDown, Sparkles, CheckCircle2, XCircle } from 'lucide-react';
import { Badge } from '@/components/ui/Badge';
import type { ValidationRecord } from '@/lib/data/types';

export interface ValidationTableProps {
  records: ValidationRecord[];
  onSelectRecord?: (record: ValidationRecord) => void;
  className?: string;
}

type SortField = 'variant_id' | 'model_type' | 'gpu_beta' | 'abs_beta_err' | 'abs_se_err' | 'p_log_diff';

export const ValidationTable: React.FC<ValidationTableProps> = ({
  records,
  onSelectRecord,
  className = '',
}) => {
  const [searchTerm, setSearchTerm] = useState('');
  const [methodFilter, setMethodFilter] = useState<'all' | 'linear' | 'logistic'>('all');
  const [causalFilter, setCausalFilter] = useState<'all' | 'causal' | 'non_causal'>('all');
  const [sortField, setSortField] = useState<SortField>('abs_beta_err');
  const [sortAsc, setSortAsc] = useState(false);

  // Filtered & Sorted Records
  const processedRecords = useMemo(() => {
    return records
      .filter((r) => {
        if (searchTerm.trim() && !r.variant_id.toLowerCase().includes(searchTerm.toLowerCase().trim())) {
          return false;
        }
        if (methodFilter !== 'all' && r.model_type !== methodFilter) {
          return false;
        }
        if (causalFilter === 'causal' && !r.is_causal) {
          return false;
        }
        if (causalFilter === 'non_causal' && r.is_causal) {
          return false;
        }
        return true;
      })
      .sort((a, b) => {
        let valA: any = a[sortField];
        let valB: any = b[sortField];

        if (typeof valA === 'string') {
          return sortAsc ? valA.localeCompare(valB) : valB.localeCompare(valA);
        }
        return sortAsc ? valA - valB : valB - valA;
      });
  }, [records, searchTerm, methodFilter, causalFilter, sortField, sortAsc]);

  const handleSort = (field: SortField) => {
    if (sortField === field) {
      setSortAsc(!sortAsc);
    } else {
      setSortField(field);
      setSortAsc(false); // Default descending for errors
    }
  };

  const handleExportCSV = () => {
    if (processedRecords.length === 0) return;

    const headers = [
      'variant_id',
      'variant_index',
      'model_type',
      'is_causal',
      'gpu_beta',
      'ref_beta',
      'abs_beta_err',
      'rel_beta_err',
      'gpu_se',
      'ref_se',
      'abs_se_err',
      'gpu_stat',
      'ref_stat',
      'abs_stat_err',
      'gpu_p',
      'ref_p',
      'p_log_diff',
      'gpu_or',
      'ref_or',
      'gpu_status',
      'ref_status',
      'passed',
    ];

    const rows = processedRecords.map((r) => [
      r.variant_id,
      r.variant_index,
      r.model_type,
      r.is_causal,
      r.gpu_beta,
      r.ref_beta,
      r.abs_beta_err,
      r.rel_beta_err,
      r.gpu_se,
      r.ref_se,
      r.abs_se_err,
      r.gpu_stat,
      r.ref_stat,
      r.abs_stat_err,
      r.gpu_p,
      r.ref_p,
      r.p_log_diff,
      r.gpu_or ?? '',
      r.ref_or ?? '',
      r.gpu_status,
      r.ref_status,
      r.passed,
    ]);

    const csvContent = [headers.join(','), ...rows.map((row) => row.join(','))].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.setAttribute('href', url);
    link.setAttribute('download', `numerical_validation_records_${methodFilter}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  return (
    <div
      className={`rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 overflow-hidden shadow-xs ${className}`}
    >
      {/* Header & Controls */}
      <div className="p-4 md:p-5 border-b border-neutral-200 dark:border-neutral-800 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h3 className="font-mono text-sm font-bold text-neutral-950 dark:text-neutral-50 tracking-tight">
              Sampled Validation Records Registry
            </h3>
            <p className="mt-0.5 text-xs text-neutral-600 dark:text-neutral-400">
              Showing {processedRecords.length} of {records.length} records. Click any row to view full parameter concordance.
            </p>
          </div>

          <button
            onClick={handleExportCSV}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-neutral-300 dark:border-neutral-700 bg-neutral-100 dark:bg-neutral-800 hover:bg-neutral-200 dark:hover:bg-neutral-700 text-neutral-900 dark:text-neutral-100 font-mono text-xs transition-colors shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            Export CSV
          </button>
        </div>

        {/* Filter Toolbar */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          {/* Search Box */}
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-neutral-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              placeholder="Search variant ID (e.g., rs00000334)..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="w-full pl-9 pr-3 py-1.5 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 text-xs font-mono text-neutral-900 dark:text-neutral-100 placeholder:text-neutral-400 focus:outline-hidden focus:ring-1 focus:ring-neutral-900 dark:focus:ring-neutral-100"
            />
          </div>

          {/* Method Filter */}
          <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5 text-xs font-mono">
            <button
              onClick={() => setMethodFilter('all')}
              className={`flex-1 py-1 rounded-md transition-colors ${
                methodFilter === 'all'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              All
            </button>
            <button
              onClick={() => setMethodFilter('linear')}
              className={`flex-1 py-1 rounded-md transition-colors ${
                methodFilter === 'linear'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Linear
            </button>
            <button
              onClick={() => setMethodFilter('logistic')}
              className={`flex-1 py-1 rounded-md transition-colors ${
                methodFilter === 'logistic'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Logistic
            </button>
          </div>

          {/* Causal Filter */}
          <div className="flex items-center rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-800 p-0.5 text-xs font-mono">
            <button
              onClick={() => setCausalFilter('all')}
              className={`flex-1 py-1 rounded-md transition-colors ${
                causalFilter === 'all'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              All Loci
            </button>
            <button
              onClick={() => setCausalFilter('causal')}
              className={`flex-1 py-1 rounded-md transition-colors ${
                causalFilter === 'causal'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Causal Only
            </button>
            <button
              onClick={() => setCausalFilter('non_causal')}
              className={`flex-1 py-1 rounded-md transition-colors ${
                causalFilter === 'non_causal'
                  ? 'bg-white dark:bg-neutral-900 text-neutral-900 dark:text-neutral-100 font-semibold shadow-xs'
                  : 'text-neutral-600 dark:text-neutral-400'
              }`}
            >
              Non-Causal
            </button>
          </div>
        </div>
      </div>

      {/* Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-left font-mono text-xs border-collapse">
          <thead className="bg-neutral-100 dark:bg-neutral-800/60 text-neutral-700 dark:text-neutral-300 select-none">
            <tr>
              <th
                onClick={() => handleSort('variant_id')}
                className="p-3 border-b border-neutral-200 dark:border-neutral-800 cursor-pointer hover:bg-neutral-200/50 dark:hover:bg-neutral-700/50"
              >
                <div className="flex items-center gap-1.5">
                  Variant ID
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
              <th
                onClick={() => handleSort('model_type')}
                className="p-3 border-b border-neutral-200 dark:border-neutral-800 cursor-pointer hover:bg-neutral-200/50 dark:hover:bg-neutral-700/50"
              >
                <div className="flex items-center gap-1.5">
                  Model
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
              <th className="p-3 border-b border-neutral-200 dark:border-neutral-800 text-center">
                Locus Type
              </th>
              <th
                onClick={() => handleSort('gpu_beta')}
                className="p-3 border-b border-neutral-200 dark:border-neutral-800 text-right cursor-pointer hover:bg-neutral-200/50 dark:hover:bg-neutral-700/50"
              >
                <div className="flex items-center justify-end gap-1.5">
                  GPU β
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
              <th className="p-3 border-b border-neutral-200 dark:border-neutral-800 text-right">
                CPU Ref β
              </th>
              <th
                onClick={() => handleSort('abs_beta_err')}
                className="p-3 border-b border-neutral-200 dark:border-neutral-800 text-right cursor-pointer hover:bg-neutral-200/50 dark:hover:bg-neutral-700/50"
              >
                <div className="flex items-center justify-end gap-1.5">
                  |Δβ| Absolute Error
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
              <th
                onClick={() => handleSort('abs_se_err')}
                className="p-3 border-b border-neutral-200 dark:border-neutral-800 text-right cursor-pointer hover:bg-neutral-200/50 dark:hover:bg-neutral-700/50"
              >
                <div className="flex items-center justify-end gap-1.5">
                  |ΔSE| Error
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
              <th
                onClick={() => handleSort('p_log_diff')}
                className="p-3 border-b border-neutral-200 dark:border-neutral-800 text-right cursor-pointer hover:bg-neutral-200/50 dark:hover:bg-neutral-700/50"
              >
                <div className="flex items-center justify-end gap-1.5">
                  |Δlog₁₀ p|
                  <ArrowUpDown className="w-3 h-3 text-neutral-400" />
                </div>
              </th>
              <th className="p-3 border-b border-neutral-200 dark:border-neutral-800 text-center">
                Concordance
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-neutral-200 dark:divide-neutral-800 text-neutral-800 dark:text-neutral-200">
            {processedRecords.length === 0 ? (
              <tr>
                <td colSpan={9} className="p-8 text-center text-neutral-500 font-mono">
                  No records match current filter criteria.
                </td>
              </tr>
            ) : (
              processedRecords.map((r, i) => (
                <tr
                  key={`${r.model_type}_${r.variant_id}_${i}`}
                  onClick={() => onSelectRecord && onSelectRecord(r)}
                  className="hover:bg-neutral-50 dark:hover:bg-neutral-800/40 cursor-pointer transition-colors"
                >
                  <td className="p-3 font-bold text-neutral-900 dark:text-neutral-100">
                    <div className="flex items-center gap-1.5">
                      <span>{r.variant_id}</span>
                      {r.tier && (
                        <Badge variant="subtle" className="text-[9px] uppercase font-mono px-1 py-0">
                          {r.tier}
                        </Badge>
                      )}
                    </div>
                  </td>
                  <td className="p-3">
                    <Badge variant="outline" className="text-[10px] uppercase font-mono">
                      {r.model_type}
                    </Badge>
                  </td>
                  <td className="p-3 text-center">
                    {r.is_causal ? (
                      <span className="inline-flex items-center gap-1 text-[11px] font-bold text-neutral-900 dark:text-neutral-100">
                        <Sparkles className="w-3 h-3" />
                        Causal
                      </span>
                    ) : (
                      <span className="text-[11px] text-neutral-400">Null</span>
                    )}
                  </td>
                  <td className="p-3 text-right">{r.gpu_beta.toFixed(6)}</td>
                  <td className="p-3 text-right">{r.ref_beta.toFixed(6)}</td>
                  <td className="p-3 text-right font-bold text-neutral-950 dark:text-neutral-50">
                    {r.abs_beta_err.toExponential(2)}
                  </td>
                  <td className="p-3 text-right text-neutral-500">
                    {r.abs_se_err.toExponential(2)}
                  </td>
                  <td className="p-3 text-right text-neutral-500">
                    {r.p_log_diff.toExponential(2)}
                  </td>
                  <td className="p-3 text-center">
                    {r.passed ? (
                      <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-emerald-600 dark:text-emerald-400">
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        PASS
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-red-600 dark:text-red-400">
                        <XCircle className="w-3.5 h-3.5" />
                        FAIL
                      </span>
                    )}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
};
