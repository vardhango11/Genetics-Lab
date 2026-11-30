import React, { Suspense } from 'react';
import { RouterProvider, Routes, Route } from '@/lib/router';
import { ThemeProvider } from '@/lib/theme';
import { Shell } from '@/components/layout/Shell';
import { LoadingState } from '@/components/feedback/LoadingState';

const OverviewPage = React.lazy(() => import('@/pages/OverviewPage').then((m) => ({ default: m.OverviewPage })));
const DatasetStatisticsPage = React.lazy(() => import('@/pages/DatasetStatisticsPage').then((m) => ({ default: m.DatasetStatisticsPage })));
const GenomicExplorerPage = React.lazy(() => import('@/pages/GenomicExplorerPage').then((m) => ({ default: m.GenomicExplorerPage })));
const PerformancePage = React.lazy(() => import('@/pages/PerformancePage').then((m) => ({ default: m.PerformancePage })));
const GpuAnalyticsPage = React.lazy(() => import('@/pages/GpuAnalyticsPage').then((m) => ({ default: m.GpuAnalyticsPage })));
const ValidationPage = React.lazy(() => import('@/pages/ValidationPage').then((m) => ({ default: m.ValidationPage })));
const StatisticsLabPage = React.lazy(() => import('@/pages/StatisticsLabPage').then((m) => ({ default: m.StatisticsLabPage })));
const EncryptionLabPage = React.lazy(() => import('@/pages/EncryptionLabPage').then((m) => ({ default: m.EncryptionLabPage })));
const InferencePage = React.lazy(() => import('@/pages/InferencePage').then((m) => ({ default: m.InferencePage })));
const AboutPage = React.lazy(() => import('@/pages/AboutPage').then((m) => ({ default: m.AboutPage })));
const ArchitecturePage = React.lazy(() => import('@/pages/ArchitecturePage').then((m) => ({ default: m.ArchitecturePage })));
const MethodologyPage = React.lazy(() => import('@/pages/MethodologyPage').then((m) => ({ default: m.MethodologyPage })));
const NotFoundPage = React.lazy(() => import('@/pages/NotFoundPage').then((m) => ({ default: m.NotFoundPage })));

export default function App(): React.JSX.Element {
  return (
    <ThemeProvider>
      <RouterProvider>
        <Shell>
          <Suspense fallback={<LoadingState message="Loading view..." className="py-24" />}>
            <Routes fallback={<NotFoundPage />}>
              <Route path="/" element={<OverviewPage />} />
              <Route path="/datasets" element={<DatasetStatisticsPage />} />
              <Route path="/dataset-statistics" element={<DatasetStatisticsPage />} />
              <Route path="/genomics" element={<GenomicExplorerPage />} />
              <Route path="/genomic-explorer" element={<GenomicExplorerPage />} />
              <Route path="/performance" element={<PerformancePage />} />
              <Route path="/gpu" element={<GpuAnalyticsPage />} />
              <Route path="/gpu-analytics" element={<GpuAnalyticsPage />} />
              <Route path="/validation" element={<ValidationPage />} />
              <Route path="/statistics-lab" element={<StatisticsLabPage />} />
              <Route path="/encryption-lab" element={<EncryptionLabPage />} />
              <Route path="/inference" element={<InferencePage />} />
              <Route path="/about" element={<AboutPage />} />
              <Route path="/architecture" element={<ArchitecturePage />} />
              <Route path="/methodology" element={<MethodologyPage />} />
            </Routes>
          </Suspense>
        </Shell>
      </RouterProvider>
    </ThemeProvider>
  );
}
