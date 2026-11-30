import React from 'react';
import { Layers } from 'lucide-react';
import { PageContainer, PageHeader } from '@/components/layout/Primitives';
import { Button } from '@/components/ui/Button';
import { useRouter } from '@/lib/router';

export function NotFoundPage(): React.JSX.Element {
  const { path: currentPath, navigate } = useRouter();

  return (
    <PageContainer>
      <PageHeader
        category="Navigation Error"
        title="404 — Route Not Found"
        description="The requested page route does not exist in the Genetic Lab application structure."
      />

      <div className="flex flex-col items-center justify-center py-16 text-center border border-dashed border-neutral-800 bg-neutral-900/20 space-y-4">
        <div className="p-3 bg-neutral-900 border border-neutral-800 text-neutral-400">
          <Layers className="w-8 h-8 stroke-[1.5]" />
        </div>
        <div className="space-y-1">
          <h3 className="text-sm font-mono uppercase tracking-wider text-neutral-200">
            Unrecognized Route
          </h3>
          <p className="text-xs font-mono text-neutral-500">
            Path: <span className="text-neutral-400">{currentPath}</span>
          </p>
        </div>
        <p className="text-xs text-neutral-400 max-w-md">
          Please select a valid research view from the navigation sidebar or return to the overview page.
        </p>
        <Button variant="primary" size="md" onClick={() => navigate('/')}>
          Return to Overview
        </Button>
      </div>
    </PageContainer>
  );
}
