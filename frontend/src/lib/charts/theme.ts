/**
 * src/lib/charts/theme.ts
 *
 * Scientific chart design system tokens and Plotly theme generator.
 * Strictly adheres to the minimalist monochrome design system.
 * Dynamically supports both Light and Dark monochrome themes.
 */

export type ChartThemeMode = 'light' | 'dark';

export interface ChartPalette {
  primary: string;
  secondary: string;
  muted: string;
  border: string;
  grid: string;
  zeroline: string;
  hoverBg: string;
  hoverText: string;
  hoverBorder: string;
  chrEven: string;
  chrOdd: string;
  thresholdGenomeWide: string;
  thresholdSuggestive: string;
  causalLocus: string;
  gpuCuda: string;
  cpuStatsmodels: string;
  emerald: string;
  rose: string;
  amber: string;
}

export const LIGHT_CHART_PALETTE: ChartPalette = {
  primary: '#09090b',
  secondary: '#52525b',
  muted: '#71717a',
  border: '#e4e4e7',
  grid: 'rgba(0, 0, 0, 0.06)',
  zeroline: 'rgba(0, 0, 0, 0.15)',
  hoverBg: '#ffffff',
  hoverText: '#09090b',
  hoverBorder: '#d4d4d8',
  chrEven: '#71717a',
  chrOdd: '#18181b',
  thresholdGenomeWide: '#09090b',
  thresholdSuggestive: '#71717a',
  causalLocus: '#09090b',
  gpuCuda: '#09090b',
  cpuStatsmodels: '#71717a',
  emerald: '#059669',
  rose: '#e11d48',
  amber: '#d97706',
};

export const DARK_CHART_PALETTE: ChartPalette = {
  primary: '#f4f4f5',
  secondary: '#a1a1aa',
  muted: '#71717a',
  border: '#27272a',
  grid: 'rgba(255, 255, 255, 0.05)',
  zeroline: 'rgba(255, 255, 255, 0.15)',
  hoverBg: '#18181b',
  hoverText: '#f4f4f5',
  hoverBorder: '#3f3f46',
  chrEven: '#71717a',
  chrOdd: '#d4d4d8',
  thresholdGenomeWide: '#f4f4f5',
  thresholdSuggestive: '#71717a',
  causalLocus: '#ffffff',
  gpuCuda: '#f4f4f5',
  cpuStatsmodels: '#71717a',
  emerald: '#10b981',
  rose: '#f43f5e',
  amber: '#f59e0b',
};

export function getChartPalette(theme: ChartThemeMode = 'light'): ChartPalette {
  return theme === 'dark' ? DARK_CHART_PALETTE : LIGHT_CHART_PALETTE;
}

// Default export backwards compatibility
export const CHART_COLORS = DARK_CHART_PALETTE;

export interface PlotlyLayoutOptions {
  title?: string;
  xTitle?: string;
  yTitle?: string;
  height?: number;
  showLegend?: boolean;
  theme?: ChartThemeMode;
}

/**
 * Returns a standardized minimalist monochrome layout for scientific Plotly figures.
 */
export function getMonochromePlotlyLayout(options: PlotlyLayoutOptions = {}): Record<string, unknown> {
  const { title, xTitle, yTitle, height = 360, showLegend = false, theme = 'light' } = options;
  const p = getChartPalette(theme);

  return {
    autosize: true,
    height,
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    font: {
      family: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace',
      size: 11,
      color: p.secondary,
    },
    title: title
      ? {
          text: title,
          font: {
            family: 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
            size: 13,
            color: p.primary,
          },
          x: 0,
          xanchor: 'left',
          yanchor: 'top',
        }
      : undefined,
    margin: {
      l: 55,
      r: 25,
      t: title ? 40 : 25,
      b: 45,
      pad: 4,
    },
    xaxis: {
      title: xTitle ? { text: xTitle, font: { size: 11, color: p.secondary } } : undefined,
      gridcolor: p.grid,
      zerolinecolor: p.zeroline,
      tickcolor: p.border,
      tickfont: { size: 10, color: p.secondary },
      showline: true,
      linecolor: p.border,
      linewidth: 1,
    },
    yaxis: {
      title: yTitle ? { text: yTitle, font: { size: 11, color: p.secondary } } : undefined,
      gridcolor: p.grid,
      zerolinecolor: p.zeroline,
      tickcolor: p.border,
      tickfont: { size: 10, color: p.secondary },
      showline: true,
      linecolor: p.border,
      linewidth: 1,
    },
    hoverlabel: {
      bgcolor: p.hoverBg,
      bordercolor: p.hoverBorder,
      font: {
        family: 'ui-monospace, SFMono-Regular, Menlo, monospace',
        size: 11,
        color: p.hoverText,
      },
    },
    legend: showLegend
      ? {
          orientation: 'h',
          yanchor: 'bottom',
          y: -0.28,
          xanchor: 'center',
          x: 0.5,
          font: { size: 10, color: p.secondary },
        }
      : undefined,
    showlegend: showLegend,
  };
}

/**
 * Standard Plotly configuration with restrained modebar.
 */
export const DEFAULT_PLOTLY_CONFIG = {
  responsive: true,
  displayModeBar: true,
  displaylogo: false,
  modeBarButtonsToRemove: [
    'lasso2d',
    'select2d',
    'toggleSpikelines',
    'hoverClosestCartesian',
    'hoverCompareCartesian',
  ],
  toImageButtonOptions: {
    format: 'png',
    filename: 'genetic_lab_scientific_plot',
    height: 720,
    width: 1280,
    scale: 2,
  },
} as const;
