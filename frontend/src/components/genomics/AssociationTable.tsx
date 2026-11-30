import React, { useState, useMemo } from 'react';
import {
  Search,
  Download,
  RotateCcw,
  ChevronLeft,
  ChevronRight,
  ArrowUpDown,
  ArrowUp,
  ArrowDown,
} from 'lucide-react';
import { DataTableWrapper } from '@/components/scientific/DataTableWrapper';
import { SignificanceIndicator } from '@/components/scientific/SignificanceIndicator';
import { ScientificNotation } from '@/components/scientific/ScientificNotation';
import { Button } from '@/components/ui/Button';
import { Input } from '@/components/ui/Input';
import { Select } from '@/components/ui/Select';
import { Table, TableHeader, TableBody, TableRow, TableHead, TableCell } from '@/components/ui/Table';
import { cn } from '@/lib/utils';
import type { ModelType, EnrichedVariant, VariantFilterState, SortField, SortDirection } from './types';

export interface AssociationTableProps {
  variants: EnrichedVariant[];
  model: ModelType;
  thresholdP: number;
  onSelectVariant: (variantId: string) => void;
  selectedVariantId: string | null;
  className?: string;
}

export function AssociationTable({
  variants,
  model,
  thresholdP,
  onSelectVariant,
  selectedVariantId,
  className,
}: AssociationTableProps): React.JSX.Element {
  // Filter state
  const [filters, setFilters] = useState<VariantFilterState>({
    search: '',
    chromosome: 'all',
    significance: 'all',
    causalOnly: false,
    effectDirection: 'all',
  });

  // Sort state (default: ascending p-value)
  const [sortField, setSortField] = useState<SortField>('p_value');
  const [sortDirection, setSortDirection] = useState<SortDirection>('asc');

  // Pagination state
  const [pageSize, setPageSize] = useState<number>(25);
  const [currentPage, setCurrentPage] = useState<number>(1);

  // Reset filters handler
  const handleResetFilters = () => {
    setFilters({
      search: '',
      chromosome: 'all',
      significance: 'all',
      causalOnly: false,
      effectDirection: 'all',
    });
    setSortField('p_value');
    setSortDirection('asc');
    setCurrentPage(1);
  };

  // Sort toggle handler
  const handleSortToggle = (field: SortField) => {
    if (sortField === field) {
      setSortDirection((prev) => (prev === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortField(field);
      // For p-value, default asc; for effect or -log10, default desc
      setSortDirection(field === 'p_value' ? 'asc' : 'desc');
    }
    setCurrentPage(1);
  };

  // Filter pipeline
  const filtered = useMemo(() => {
    return variants.filter((v) => {
      // 1. Search filter
      if (filters.search) {
        const query = filters.search.trim().toLowerCase();
        if (!v.variant_id.toLowerCase().includes(query)) return false;
      }

      // 2. Chromosome filter
      if (filters.chromosome !== 'all') {
        if (v.chromosome !== filters.chromosome) return false;
      }

      // 3. Significance filter
      if (filters.significance === 'significant' && !v.is_significant) return false;
      if (filters.significance === 'non_significant' && v.is_significant) return false;

      // 4. Causal filter
      if (filters.causalOnly && !v.is_causal) return false;

      // 5. Effect direction filter
      if (filters.effectDirection === 'positive' && v.effect_beta <= 0) return false;
      if (filters.effectDirection === 'negative' && v.effect_beta >= 0) return false;

      return true;
    });
  }, [variants, filters]);

  // Sort pipeline (strict numerical sorting)
  const sorted = useMemo(() => {
    const list = [...filtered];

    list.sort((a, b) => {
      let comparison = 0;

      switch (sortField) {
        case 'p_value':
          comparison = a.p_value - b.p_value;
          break;
        case 'neg_log10_p':
          comparison = a.neg_log10_p - b.neg_log10_p;
          break;
        case 'effect_beta':
          comparison = a.effect_beta - b.effect_beta;
          break;
        case 'abs_beta':
          comparison = Math.abs(a.effect_beta) - Math.abs(b.effect_beta);
          break;
        case 'standard_error':
          comparison = a.standard_error - b.standard_error;
          break;
        case 'chromosome': {
          const chrA = parseInt(a.chromosome, 10);
          const chrB = parseInt(b.chromosome, 10);
          comparison = chrA !== chrB ? chrA - chrB : a.position - b.position;
          break;
        }
        case 'position':
          comparison = a.position - b.position;
          break;
        case 'odds_ratio':
          comparison = (a.odds_ratio ?? 1) - (b.odds_ratio ?? 1);
          break;
        default:
          comparison = a.p_value - b.p_value;
      }

      return sortDirection === 'asc' ? comparison : -comparison;
    });

    return list;
  }, [filtered, sortField, sortDirection]);

  // Pagination calculation
  const totalPages = Math.ceil(sorted.length / pageSize) || 1;
  const paginated = useMemo(() => {
    const start = (currentPage - 1) * pageSize;
    return sorted.slice(start, start + pageSize);
  }, [sorted, currentPage, pageSize]);

  // Client-side CSV export
  const handleExportCSV = (exportAll: boolean) => {
    const exportData = exportAll ? variants : sorted;
    if (exportData.length === 0) return;

    let headers: string[] = [];
    if (model === 'linear') {
      headers = [
        'variant_id',
        'chromosome',
        'position',
        'sample_count',
        'effect_beta',
        'standard_error',
        't_statistic',
        'p_value',
        'neg_log10_p',
        'ci_95_lower',
        'ci_95_upper',
        'is_causal',
        'is_significant',
      ];
    } else {
      headers = [
        'variant_id',
        'chromosome',
        'position',
        'sample_count',
        'effect_beta',
        'standard_error',
        'z_statistic',
        'p_value',
        'neg_log10_p',
        'odds_ratio',
        'or_ci_95_lower',
        'or_ci_95_upper',
        'converged',
        'iterations',
        'is_causal',
        'is_significant',
      ];
    }

    const rows = exportData.map((v) => {
      if (model === 'linear') {
        return [
          v.variant_id,
          v.chromosome,
          v.position,
          v.sample_count,
          v.effect_beta.toFixed(6),
          v.standard_error.toFixed(6),
          v.statistic.toFixed(6),
          v.p_value.toExponential(6),
          v.neg_log10_p.toFixed(4),
          v.ci_lower.toFixed(6),
          v.ci_upper.toFixed(6),
          v.is_causal ? 'true' : 'false',
          v.is_significant ? 'true' : 'false',
        ].join(',');
      } else {
        return [
          v.variant_id,
          v.chromosome,
          v.position,
          v.sample_count,
          v.effect_beta.toFixed(6),
          v.standard_error.toFixed(6),
          v.statistic.toFixed(6),
          v.p_value.toExponential(6),
          v.neg_log10_p.toFixed(4),
          v.odds_ratio !== undefined ? v.odds_ratio.toFixed(6) : '',
          v.or_ci_lower !== undefined ? v.or_ci_lower.toFixed(6) : '',
          v.or_ci_upper !== undefined ? v.or_ci_upper.toFixed(6) : '',
          v.converged !== undefined ? String(v.converged) : 'true',
          v.iterations !== undefined ? v.iterations : 1,
          v.is_causal ? 'true' : 'false',
          v.is_significant ? 'true' : 'false',
        ].join(',');
      }
    });

    const csvContent = [headers.join(','), ...rows].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    const scopeLabel = exportAll ? 'all_1221' : `filtered_${exportData.length}`;
    link.href = url;
    link.download = `genetic_lab_${model}_gwas_${scopeLabel}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const renderSortIndicator = (field: SortField) => {
    if (sortField !== field) {
      return <ArrowUpDown className="w-3 h-3 text-neutral-400 opacity-60 inline ml-1" />;
    }
    return sortDirection === 'asc' ? (
      <ArrowUp className="w-3 h-3 text-neutral-900 dark:text-neutral-100 inline ml-1" />
    ) : (
      <ArrowDown className="w-3 h-3 text-neutral-900 dark:text-neutral-100 inline ml-1" />
    );
  };

  return (
    <div className={cn('space-y-4', className)}>
      {/* Filter and Search Toolbar */}
      <div className="p-3.5 border border-neutral-200 dark:border-neutral-800 bg-neutral-50/60 dark:bg-neutral-900/30 space-y-3 font-mono text-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Search Box */}
          <div className="relative flex-1 min-w-[200px] max-w-sm">
            <Search className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-neutral-500" />
            <Input
              type="text"
              placeholder="Search by variant ID (e.g. rs00000334)..."
              value={filters.search}
              onChange={(e) => {
                setFilters((prev) => ({ ...prev, search: e.target.value }));
                setCurrentPage(1);
              }}
              className="pl-8 h-8 text-xs font-mono"
            />
          </div>

          {/* Quick Filters */}
          <div className="flex flex-wrap items-center gap-2">
            {/* Chromosome Filter */}
            <Select
              value={filters.chromosome}
              onChange={(e) => {
                setFilters((prev) => ({ ...prev, chromosome: e.target.value }));
                setCurrentPage(1);
              }}
              className="w-32 h-8 text-xs font-mono"
            >
              <option value="all">All Chr</option>
              {Array.from({ length: 22 }, (_, i) => String(i + 1)).map((c) => (
                <option key={c} value={c}>
                  Chr {c}
                </option>
              ))}
            </Select>

            {/* Significance Filter */}
            <Select
              value={filters.significance}
              onChange={(e) => {
                setFilters((prev) => ({
                  ...prev,
                  significance: e.target.value as VariantFilterState['significance'],
                }));
                setCurrentPage(1);
              }}
              className="w-36 h-8 text-xs font-mono"
            >
              <option value="all">All Significance</option>
              <option value="significant">Significant Only</option>
              <option value="non_significant">Non-Significant</option>
            </Select>

            {/* Causal Loci Filter */}
            <Button
              variant={filters.causalOnly ? 'primary' : 'outline'}
              size="sm"
              onClick={() => {
                setFilters((prev) => ({ ...prev, causalOnly: !prev.causalOnly }));
                setCurrentPage(1);
              }}
              className="h-8 text-xs font-mono"
            >
              Causal Only (5)
            </Button>

            {/* Reset Filters */}
            <Button
              variant="ghost"
              size="sm"
              onClick={handleResetFilters}
              className="h-8 text-xs font-mono text-neutral-500 hover:text-neutral-900 dark:hover:text-neutral-100"
              title="Reset all search filters"
            >
              <RotateCcw className="w-3.5 h-3.5 mr-1" />
              Reset
            </Button>
          </div>
        </div>

        {/* Export Actions and Record Count */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-neutral-200 dark:border-neutral-800/70 text-[11px] text-neutral-500">
          <div>
            Showing <strong className="text-neutral-900 dark:text-neutral-100">{sorted.length}</strong> of{' '}
            {variants.length} association records
            {filters.search || filters.chromosome !== 'all' || filters.significance !== 'all' || filters.causalOnly ? (
              <span className="text-neutral-400 ml-1">(filtered)</span>
            ) : null}
          </div>

          <div className="flex items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={() => handleExportCSV(false)}
              className="h-7 text-xs font-mono"
            >
              <Download className="w-3 h-3 mr-1" />
              Export Filtered ({sorted.length})
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => handleExportCSV(true)}
              className="h-7 text-xs font-mono"
            >
              <Download className="w-3 h-3 mr-1" />
              Export All (1,221)
            </Button>
          </div>
        </div>
      </div>

      {/* Main Table */}
      <DataTableWrapper
        title={`${model === 'linear' ? 'Linear (OLS)' : 'Logistic (IRLS)'} Association Results`}
        count={sorted.length}
        totalCount={variants.length}
        caption="Click any row to open the variant inspection drawer with Wald confidence intervals and cross-model comparison."
      >
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead
                className="cursor-pointer select-none"
                onClick={() => handleSortToggle('chromosome')}
              >
                Variant / Locus {renderSortIndicator('chromosome')}
              </TableHead>
              <TableHead
                className="cursor-pointer select-none"
                onClick={() => handleSortToggle('effect_beta')}
              >
                Effect β ± SE {renderSortIndicator('effect_beta')}
              </TableHead>
              <TableHead>
                {model === 'linear' ? 't-statistic' : 'z-statistic'}
              </TableHead>
              {model === 'logistic' && (
                <TableHead
                  className="cursor-pointer select-none"
                  onClick={() => handleSortToggle('odds_ratio')}
                >
                  Odds Ratio {renderSortIndicator('odds_ratio')}
                </TableHead>
              )}
              <TableHead
                className="cursor-pointer select-none"
                onClick={() => handleSortToggle('p_value')}
              >
                p-value {renderSortIndicator('p_value')}
              </TableHead>
              <TableHead
                className="cursor-pointer select-none"
                onClick={() => handleSortToggle('neg_log10_p')}
              >
                -log₁₀(p) {renderSortIndicator('neg_log10_p')}
              </TableHead>
              {model === 'logistic' && <TableHead>IRLS Status</TableHead>}
              <TableHead>Significance</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {paginated.length === 0 ? (
              <TableRow>
                <TableCell
                  colSpan={model === 'logistic' ? 8 : 6}
                  className="py-8 text-center text-neutral-500 font-mono text-xs"
                >
                  No variants match the current search and filter criteria.
                </TableCell>
              </TableRow>
            ) : (
              paginated.map((v) => {
                const isSelected = selectedVariantId === v.variant_id;
                return (
                  <TableRow
                    key={v.variant_id}
                    onClick={() => onSelectVariant(v.variant_id)}
                    className={cn(
                      'cursor-pointer transition-colors',
                      isSelected
                        ? 'bg-neutral-200/60 dark:bg-neutral-800/70 font-semibold'
                        : 'hover:bg-neutral-100/50 dark:hover:bg-neutral-900/40'
                    )}
                  >
                    {/* Variant ID & Locus */}
                    <TableCell>
                      <div className="flex flex-col">
                        <span className="font-semibold text-neutral-900 dark:text-neutral-100">
                          {v.variant_id}
                        </span>
                        <span className="text-[10px] text-neutral-500">
                          Chr {v.chromosome}:{v.position.toLocaleString()}
                        </span>
                      </div>
                    </TableCell>

                    {/* Effect Beta ± SE */}
                    <TableCell className="tabular-numbers">
                      <span className="text-neutral-900 dark:text-neutral-100 font-medium">
                        {v.effect_beta > 0 ? `+${v.effect_beta.toFixed(4)}` : v.effect_beta.toFixed(4)}
                      </span>
                      <span className="text-neutral-500 text-[10px] ml-1">
                        ± {v.standard_error.toFixed(4)}
                      </span>
                    </TableCell>

                    {/* Test Statistic */}
                    <TableCell className="tabular-numbers text-xs">
                      {v.statistic.toFixed(4)}
                    </TableCell>

                    {/* Odds Ratio (Logistic only) */}
                    {model === 'logistic' && (
                      <TableCell className="tabular-numbers font-medium text-neutral-900 dark:text-neutral-100">
                        {v.odds_ratio !== undefined ? v.odds_ratio.toFixed(4) : '—'}
                      </TableCell>
                    )}

                    {/* p-value */}
                    <TableCell>
                      <ScientificNotation value={v.p_value} digits={3} />
                    </TableCell>

                    {/* -log10 p */}
                    <TableCell className="tabular-numbers font-medium text-neutral-900 dark:text-neutral-100">
                      {v.neg_log10_p.toFixed(2)}
                    </TableCell>

                    {/* IRLS Status (Logistic only) */}
                    {model === 'logistic' && (
                      <TableCell className="text-[10px] font-mono">
                        <span className="text-emerald-700 dark:text-emerald-400">
                          {v.converged ? 'Converged' : 'Failed'}
                        </span>
                        {v.iterations !== undefined && (
                          <span className="text-neutral-500 ml-1">({v.iterations} iters)</span>
                        )}
                      </TableCell>
                    )}

                    {/* Significance & Causal Badges */}
                    <TableCell>
                      <SignificanceIndicator
                        pValue={v.p_value}
                        isCausal={v.is_causal}
                        bonferroniThreshold={thresholdP}
                      />
                    </TableCell>
                  </TableRow>
                );
              })
            )}
          </TableBody>
        </Table>
      </DataTableWrapper>

      {/* Pagination Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-2 py-1 font-mono text-xs text-neutral-500">
        <div className="flex items-center gap-2">
          <span>Rows per page:</span>
          <Select
            value={String(pageSize)}
            onChange={(e) => {
              setPageSize(parseInt(e.target.value, 10));
              setCurrentPage(1);
            }}
            className="w-20 h-7 text-xs font-mono"
          >
            <option value="25">25</option>
            <option value="50">50</option>
            <option value="100">100</option>
          </Select>
        </div>

        <div className="flex items-center gap-3">
          <span>
            Page {currentPage} of {totalPages}
          </span>
          <div className="flex items-center gap-1">
            <Button
              variant="outline"
              size="sm"
              disabled={currentPage <= 1}
              onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
              className="h-7 w-7 p-0"
              aria-label="Previous page"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </Button>
            <Button
              variant="outline"
              size="sm"
              disabled={currentPage >= totalPages}
              onClick={() => setCurrentPage((p) => Math.min(totalPages, p + 1))}
              className="h-7 w-7 p-0"
              aria-label="Next page"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}
