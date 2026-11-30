import React, { useState, useEffect } from 'react';
import { X } from 'lucide-react';
import { Sidebar } from './Sidebar';
import { Header } from './Header';
import { IconButton } from '@/components/ui/Button';

export interface ShellProps {
  children: React.ReactNode;
}

export function Shell({ children }: ShellProps): React.JSX.Element {
  const [collapsed, setCollapsed] = useState<boolean>(false);
  const [mobileOpen, setMobileOpen] = useState<boolean>(false);

  // Close mobile drawer on Escape key
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMobileOpen(false);
    };
    if (mobileOpen) {
      document.body.style.overflow = 'hidden';
      window.addEventListener('keydown', handleKeyDown);
    }
    return () => {
      document.body.style.overflow = '';
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [mobileOpen]);

  return (
    <div className="min-h-screen bg-white dark:bg-neutral-950 text-neutral-900 dark:text-neutral-100 flex transition-colors duration-150">
      {/* Desktop Sidebar */}
      <div className="hidden lg:block shrink-0 sticky top-0 h-screen">
        <Sidebar collapsed={collapsed} onToggleCollapse={() => setCollapsed(!collapsed)} />
      </div>

      {/* Mobile Drawer Navigation */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          {/* Backdrop Scrim */}
          <div
            className="fixed inset-0 bg-neutral-950/40 dark:bg-neutral-950/80 backdrop-blur-xs transition-opacity"
            onClick={() => setMobileOpen(false)}
            aria-hidden="true"
          />
          {/* Drawer Body */}
          <div className="relative w-64 max-w-[80vw] h-full bg-white dark:bg-neutral-950 border-r border-neutral-200 dark:border-neutral-800 z-50 flex flex-col shadow-2xl">
            <div className="absolute top-3 right-3 z-10">
              <IconButton label="Close navigation" size="sm" onClick={() => setMobileOpen(false)}>
                <X className="w-4 h-4 text-neutral-500 dark:text-neutral-400" />
              </IconButton>
            </div>
            <Sidebar
              collapsed={false}
              onToggleCollapse={() => setMobileOpen(false)}
              onNavigate={() => setMobileOpen(false)}
              className="h-full border-r-0"
            />
          </div>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        <Header onOpenMobileNav={() => setMobileOpen(true)} />
        <main className="flex-1 min-h-[calc(100vh-7rem)]">
          {children}
        </main>

        {/* Application Shell Footer */}
        <footer className="border-t border-neutral-200 dark:border-neutral-800/80 py-4 px-6 text-center text-xs font-mono text-neutral-500 transition-colors">
          <div className="flex flex-col sm:flex-row items-center justify-between gap-2 max-w-7xl mx-auto">
            <span>GENETIC / LAB • GPU-ACCELERATED &amp; PRIVACY-PRESERVING GENOMICS</span>
            <span>NVIDIA RTX 2000 ADA STUDY • CONFIDENTIAL GENOMIC ASSOCIATION</span>
          </div>
        </footer>
      </div>
    </div>
  );
}
