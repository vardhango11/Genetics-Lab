import React from 'react';
import {
  LayoutDashboard,
  Database,
  ChartScatter,
  ChartNoAxesCombined,
  Activity,
  CheckCircle2,
  Calculator,
  LockKeyhole,
  Sparkles,
  Info,
  Network,
  BookOpen,
} from 'lucide-react';

export interface NavItem {
  name: string;
  href: string;
  icon: React.ComponentType<{ className?: string }>;
  description: string;
  badge?: string;
}

export interface NavGroup {
  label: string;
  items: NavItem[];
}

export const NAVIGATION_GROUPS: NavGroup[] = [
  {
    label: 'Research',
    items: [
      {
        name: 'Overview',
        href: '/',
        icon: LayoutDashboard,
        description: 'Executive research overview & laboratory benchmark highlights',
      },
      {
        name: 'Dataset Statistics',
        href: '/datasets',
        icon: Database,
        description: 'Reconciled N=2,048 genomic cohort structure & variant distributions',
      },
      {
        name: 'Genomic Explorer',
        href: '/genomics',
        icon: ChartScatter,
        description: 'Interactive Manhattan, Q-Q plots & 5 verified causal loci',
      },
      {
        name: 'Performance',
        href: '/performance',
        icon: ChartNoAxesCombined,
        description: '4-tier GPU execution benchmarks & million-variant throughput',
      },
      {
        name: 'GPU Analytics',
        href: '/gpu',
        icon: Activity,
        description: 'RTX 2000 Ada 30-min continuous workload telemetry & thermal profiles',
      },
      {
        name: 'Validation',
        href: '/validation',
        icon: CheckCircle2,
        description: 'Numerical concordance verification against statsmodels reference',
      },
    ],
  },
  {
    label: 'Interactive Lab',
    items: [
      {
        name: 'Statistics Lab',
        href: '/statistics-lab',
        icon: Calculator,
        description: 'Interactive OLS/IRLS regression & multiple testing correction',
      },
      {
        name: 'Encryption Lab',
        href: '/encryption-lab',
        icon: LockKeyhole,
        description: 'In-browser AES-128-GCM container authentication & framing overhead',
      },
      {
        name: 'Inference Lab',
        href: '/inference',
        icon: Sparkles,
        description: 'Live FWL & IRLS GWAS inference with curated Input → Output examples',
      },
    ],
  },
  {
    label: 'Documentation',
    items: [
      {
        name: 'About the Project',
        href: '/about',
        icon: Info,
        description: 'Academic background, research motivations & author attribution',
      },
      {
        name: 'Architecture',
        href: '/architecture',
        icon: Network,
        description: 'Confidential GPU pipeline architecture & CUDA memory model',
      },
      {
        name: 'Methodology',
        href: '/methodology',
        icon: BookOpen,
        description: 'Formal mathematical formulation & algorithmic derivations',
      },
    ],
  },
];
