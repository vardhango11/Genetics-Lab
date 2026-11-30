/**
 * src/components/architecture/GeneticLabArchitecture.tsx
 *
 * Genetic Lab application data flow and component architecture diagram.
 */
import React from 'react';
import { Link } from '@/lib/router/Router';

function AppBox({
  label,
  sublabel,
  to,
}: {
  label: string;
  sublabel?: string;
  to?: string;
}) {
  const inner = (
    <div className="border border-neutral-300 dark:border-neutral-700 px-3 py-2 bg-neutral-50 dark:bg-neutral-900/60 hover:border-neutral-500 dark:hover:border-neutral-500 transition-colors">
      <div className="text-[11px] font-mono font-semibold uppercase tracking-wider text-neutral-800 dark:text-neutral-200">
        {label}
      </div>
      {sublabel && (
        <div className="text-[10px] font-sans mt-0.5 text-neutral-500">
          {sublabel}
        </div>
      )}
    </div>
  );
  if (to) {
    return <Link to={to}>{inner}</Link>;
  }
  return inner;
}

export function GeneticLabArchitecture(): React.JSX.Element {
  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="space-y-1">
        <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
          Application Architecture
        </div>
        <h3 className="text-base font-light text-neutral-900 dark:text-neutral-100">
          Genetic Lab — Data Flow & Component Architecture
        </h3>
        <p className="text-xs text-neutral-600 dark:text-neutral-400 font-sans leading-relaxed max-w-2xl">
          Genetic Lab is a fully client-side React application with no backend server, no external
          API calls, and no network data transmission. All research data is embedded as a permanent,
          read-only snapshot synchronized from the laboratory execution archive. All statistical
          computations run in the browser using pure TypeScript.
        </p>
      </div>

      {/* Architecture Diagram */}
      <div className="border border-neutral-200 dark:border-neutral-800 p-4 space-y-4 bg-neutral-50/50 dark:bg-neutral-950/50">
        {/* Data Layer */}
        <div className="space-y-2">
          <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-400">
            Permanent Read-Only Research Data Repository
          </div>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
            <AppBox label="Benchmarks" sublabel="4-tier timing CSVs + JSON" />
            <AppBox label="Genomics" sublabel="Association results, Manhattan" />
            <AppBox label="Validation" sublabel="Concordance vs. statsmodels" />
            <AppBox label="Encryption" sublabel="Benchmark throughput + vectors" />
          </div>
        </div>

        <div className="flex justify-center text-neutral-300 dark:text-neutral-700 text-xs">
          ▼ Typed Loaders (src/lib/data/) ▼
        </div>

        {/* Lib Layer */}
        <div className="border border-neutral-200 dark:border-neutral-800 p-3 space-y-2">
          <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500">
            Library Layer (src/lib/)
          </div>
          <div className="grid grid-cols-3 gap-2">
            <AppBox label="Data Loaders" sublabel="Typed CSV/JSON parsers" />
            <AppBox label="Statistics" sublabel="erf, t-dist, QQ, concordance" />
            <AppBox label="Transformations" sublabel="Plotly-ready formatters" />
          </div>
          <div className="grid grid-cols-2 gap-2">
            <AppBox label="Calculations" sublabel="Genomic sizing, AES overhead" />
            <AppBox label="Crypto (Web Crypto)" sublabel="AES-128-GCM browser simulation" />
          </div>
        </div>

        <div className="flex justify-center text-neutral-300 dark:text-neutral-700 text-xs">
          ▼ React Hooks (useData, useTheme) ▼
        </div>

        {/* Component Layer */}
        <div className="border border-neutral-200 dark:border-neutral-800 p-3 space-y-2">
          <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500">
            Reusable Component Layer (src/components/)
          </div>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
            <AppBox label="Layout" sublabel="PageContainer, Panel, Grid" />
            <AppBox label="Scientific" sublabel="MetricCard, QQPlot, ManhattanPlot" />
            <AppBox label="Charts" sublabel="Plotly wrappers, theming" />
            <AppBox label="UI" sublabel="Badge, Button, Drawer" />
          </div>
        </div>

        <div className="flex justify-center text-neutral-300 dark:text-neutral-700 text-xs">
          ▼ React Router (11 routes) ▼
        </div>

        {/* Page Layer */}
        <div className="space-y-2">
          <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-400">
            Application Pages (src/pages/) — click to navigate
          </div>
          <div className="grid grid-cols-3 md:grid-cols-6 gap-1.5">
            <AppBox label="Overview" sublabel="/" to="/" />
            <AppBox label="Dataset" sublabel="/dataset-statistics" to="/dataset-statistics" />
            <AppBox label="Explorer" sublabel="/genomic-explorer" to="/genomic-explorer" />
            <AppBox label="Performance" sublabel="/performance" to="/performance" />
            <AppBox label="GPU" sublabel="/gpu-analytics" to="/gpu-analytics" />
            <AppBox label="Validation" sublabel="/validation" to="/validation" />
            <AppBox label="Stats Lab" sublabel="/statistics-lab" to="/statistics-lab" />
            <AppBox label="Encryption" sublabel="/encryption-lab" to="/encryption-lab" />
            <AppBox label="About" sublabel="/about" to="/about" />
            <AppBox label="Architecture" sublabel="/architecture" to="/architecture" />
            <AppBox label="Methodology" sublabel="/methodology" to="/methodology" />
          </div>
        </div>
      </div>

      {/* Tech stack */}
      <div className="space-y-2">
        <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
          Technology Stack
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs font-sans border-collapse">
            <thead>
              <tr className="border-b border-neutral-200 dark:border-neutral-800">
                <th className="text-left py-2 pr-4 font-mono text-[11px] uppercase tracking-wider text-neutral-500 w-1/4">Layer</th>
                <th className="text-left py-2 font-mono text-[11px] uppercase tracking-wider text-neutral-500">Technology</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-100 dark:divide-neutral-900">
              {[
                ['Framework', 'React 18 + TypeScript 5 (strict mode)'],
                ['Build Tool', 'Vite + Rolldown bundler'],
                ['Styling', 'Tailwind CSS v4 (monochrome design system)'],
                ['Routing', 'React Router v7 (11 lazy-loaded routes)'],
                ['Visualization', 'Plotly.js (lazy-loaded, server-safe wrapper)'],
                ['Icons', 'Lucide React'],
                ['Crypto', 'Browser Web Crypto API (AES-128-GCM)'],
                ['Testing', 'Vitest + @testing-library/react (156 tests)'],
                ['Linting', 'ESLint + react-hooks plugin'],
              ].map(([layer, tech]) => (
                <tr key={layer}>
                  <td className="py-2 pr-4 text-neutral-600 dark:text-neutral-400 font-mono text-[11px]">{layer}</td>
                  <td className="py-2 text-neutral-800 dark:text-neutral-200 text-xs">{tech}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
