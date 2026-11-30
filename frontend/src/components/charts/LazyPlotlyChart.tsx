import React, { Suspense, useMemo } from 'react';
import { LoadingState } from '@/components/feedback/LoadingState';
import { getMonochromePlotlyLayout, DEFAULT_PLOTLY_CONFIG, type PlotlyLayoutOptions } from '@/lib/charts/theme';
import { useTheme } from '@/lib/theme';
import { cn } from '@/lib/utils';

export interface LazyPlotlyChartProps {
  data: Record<string, unknown>[];
  layout?: Record<string, unknown>;
  layoutOptions?: PlotlyLayoutOptions;
  config?: Record<string, unknown>;
  className?: string;
  loadingMessage?: string;
  onClick?: (event: Readonly<Record<string, any>>) => void;
}

// Lazy-load react-plotly.js and plotly.js-dist-min via factory
const PlotComponent = React.lazy(async () => {
  const [factoryModule, plotlyModule] = await Promise.all([
    import('react-plotly.js/factory'),
    import('plotly.js-dist-min'),
  ]);

  const createPlotlyComponent = (factoryModule.default || factoryModule) as (plotly: unknown) => React.ComponentType<any>;
  const Plotly = plotlyModule.default || plotlyModule;
  const Plot = createPlotlyComponent(Plotly);

  return { default: Plot };
});

export function LazyPlotlyChart({
  data,
  layout,
  layoutOptions,
  config,
  className,
  loadingMessage = 'Rendering scientific visualization...',
  onClick,
}: LazyPlotlyChartProps): React.JSX.Element {
  const themeCtx = useTheme();
  const activeTheme: 'light' | 'dark' = themeCtx.theme;

  const mergedLayout = useMemo(() => {
    const base = getMonochromePlotlyLayout({ theme: activeTheme, ...layoutOptions });
    return { ...base, ...layout };
  }, [layout, layoutOptions, activeTheme]);

  const mergedConfig = useMemo(() => {
    return { ...DEFAULT_PLOTLY_CONFIG, ...config };
  }, [config]);

  return (
    <div className={cn('relative w-full overflow-hidden border border-neutral-200 dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-900/30 p-2', className)}>
      <Suspense fallback={<LoadingState message={loadingMessage} className="min-h-[300px]" />}>
        <PlotComponent
          data={data}
          layout={mergedLayout}
          config={mergedConfig}
          onClick={onClick}
          useResizeHandler={true}
          style={{ width: '100%', height: '100%' }}
        />
      </Suspense>
    </div>
  );
}
