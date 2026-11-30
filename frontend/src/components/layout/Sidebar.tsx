import React from 'react';
import { Dna, ChevronLeft, ChevronRight } from 'lucide-react';
import { Link, useRouter } from '@/lib/router';
import { NAVIGATION_GROUPS } from './navigation';
import { Tooltip } from '@/components/ui/Tooltip';
import { IconButton } from '@/components/ui/Button';
import { cn } from '@/lib/utils';

export interface SidebarProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  className?: string;
  onNavigate?: () => void; // Used for mobile drawer close
}

export function Sidebar({
  collapsed,
  onToggleCollapse,
  className,
  onNavigate,
}: SidebarProps): React.JSX.Element {
  const { path: currentPath } = useRouter();

  return (
    <aside
      className={cn(
        'h-screen flex flex-col justify-between border-r border-neutral-200 dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-950 text-neutral-800 dark:text-neutral-200 transition-all duration-200 z-30 select-none',
        collapsed ? 'w-16' : 'w-60',
        className
      )}
    >
      {/* Top Brand Wordmark Area */}
      <div>
        <div className="h-14 flex items-center justify-between px-3.5 border-b border-neutral-200 dark:border-neutral-800/80">
          <Link
            to="/"
            onClick={onNavigate}
            className="flex items-center gap-2.5 overflow-hidden group focus-visible:outline-none"
            aria-label="Genetic Lab Home"
          >
            <div className="w-7 h-7 bg-white dark:bg-neutral-900 border border-neutral-300 dark:border-neutral-700 flex items-center justify-center shrink-0 group-hover:border-neutral-500 transition-colors">
              <Dna className="w-4 h-4 text-neutral-900 dark:text-neutral-100" />
            </div>
            {!collapsed && (
              <div className="flex flex-col">
                <span className="font-mono text-xs font-semibold tracking-widest text-neutral-900 dark:text-neutral-100 whitespace-nowrap">
                  GENETIC <span className="text-neutral-400 dark:text-neutral-500 font-light">/</span> LAB
                </span>
                <span className="text-[9px] font-mono tracking-wider text-neutral-500 uppercase -mt-0.5">
                  RESEARCH SUITE
                </span>
              </div>
            )}
          </Link>

          {/* Desktop collapse toggle button */}
          <div className="hidden lg:block">
            <IconButton
              size="sm"
              label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              onClick={onToggleCollapse}
            >
              {collapsed ? (
                <ChevronRight className="w-3.5 h-3.5 text-neutral-500 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-200" />
              ) : (
                <ChevronLeft className="w-3.5 h-3.5 text-neutral-500 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-200" />
              )}
            </IconButton>
          </div>
        </div>

        {/* Grouped Navigation */}
        <nav className="p-2 space-y-6 overflow-y-auto max-h-[calc(100vh-8rem)]">
          {NAVIGATION_GROUPS.map((group) => (
            <div key={group.label} className="space-y-1">
              {!collapsed && (
                <div className="px-2.5 py-1 text-[10px] font-mono uppercase tracking-widest text-neutral-500 font-medium">
                  {group.label}
                </div>
              )}
              {collapsed && (
                <div className="w-full flex justify-center py-1">
                  <span className="w-4 h-px bg-neutral-300 dark:bg-neutral-800 block" />
                </div>
              )}

              <ul className="space-y-0.5">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  const isActive =
                    currentPath === item.href ||
                    (item.href === '/datasets' && currentPath === '/dataset-statistics') ||
                    (item.href === '/genomics' && currentPath === '/genomic-explorer') ||
                    (item.href === '/gpu' && currentPath === '/gpu-analytics');

                  const linkContent = (
                    <Link
                      to={item.href}
                      onClick={onNavigate}
                      className={cn(
                        'flex items-center gap-2.5 px-2.5 py-1.5 text-xs font-sans transition-colors rounded-none relative focus-visible:ring-1 focus-visible:ring-neutral-400',
                        isActive
                          ? 'bg-neutral-200/80 dark:bg-neutral-900 text-neutral-950 dark:text-neutral-100 font-medium border border-neutral-300 dark:border-neutral-800'
                          : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-950 dark:hover:text-neutral-200 hover:bg-neutral-200/40 dark:hover:bg-neutral-900/40 border border-transparent'
                      )}
                    >
                      <Icon
                        className={cn(
                          'w-4 h-4 shrink-0',
                          isActive ? 'text-neutral-950 dark:text-neutral-100' : 'text-neutral-500 dark:text-neutral-400'
                        )}
                      />
                      {!collapsed && (
                        <span className="truncate tracking-wide">{item.name}</span>
                      )}
                      {isActive && (
                        <span className="absolute left-0 top-1/2 -translate-y-1/2 w-0.5 h-4 bg-neutral-900 dark:bg-neutral-200 block" />
                      )}
                    </Link>
                  );

                  return (
                    <li key={item.href}>
                      {collapsed ? (
                        <Tooltip content={`${item.name} — ${item.description}`} side="right">
                          {linkContent}
                        </Tooltip>
                      ) : (
                        linkContent
                      )}
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </nav>
      </div>

      {/* Subtle Sidebar Footer */}
      <div className="p-3 border-t border-neutral-200 dark:border-neutral-800/80 bg-neutral-100/50 dark:bg-neutral-950 text-[10px] font-mono text-neutral-500">
        {!collapsed ? (
          <div className="space-y-1">
            <div className="flex items-center gap-1.5 text-neutral-700 dark:text-neutral-400 font-medium">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
              <span>RTX 2000 ADA STUDY</span>
            </div>
            <div className="text-neutral-500 dark:text-neutral-600">N=2,048 Cohort • 1,221 SNPs</div>
          </div>
        ) : (
          <div className="flex justify-center">
            <Tooltip content="Workstation Lab Run Verified (RTX 2000 Ada, N=2,048, M=1,221)" side="right">
              <span className="w-2 h-2 rounded-full bg-emerald-500 block" />
            </Tooltip>
          </div>
        )}
      </div>
    </aside>
  );
}
