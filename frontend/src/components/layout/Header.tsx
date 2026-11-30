import React from 'react';
import { Menu, Sun, Moon } from 'lucide-react';
import { useRouter } from '@/lib/router';
import { useTheme } from '@/lib/theme';
import { NAVIGATION_GROUPS } from './navigation';
import { IconButton } from '@/components/ui/Button';

export interface HeaderProps {
  onOpenMobileNav: () => void;
}

export function Header({ onOpenMobileNav }: HeaderProps): React.JSX.Element {
  const { path: currentPath } = useRouter();
  const { theme, toggleTheme } = useTheme();

  // Find active group and item
  let activeGroup = 'Research';
  let activeItemName = 'Overview';

  for (const group of NAVIGATION_GROUPS) {
    for (const item of group.items) {
      if (
        item.href === currentPath ||
        (item.href === '/datasets' && currentPath === '/dataset-statistics') ||
        (item.href === '/genomics' && currentPath === '/genomic-explorer') ||
        (item.href === '/gpu' && currentPath === '/gpu-analytics')
      ) {
        activeGroup = group.label;
        activeItemName = item.name;
        break;
      }
    }
  }

  return (
    <header className="h-14 border-b border-neutral-200 dark:border-neutral-800 bg-white/80 dark:bg-neutral-950/80 backdrop-blur-xs sticky top-0 z-20 flex items-center justify-between px-4 sm:px-6 transition-colors duration-150">
      <div className="flex items-center gap-3">
        {/* Mobile menu button */}
        <div className="lg:hidden">
          <IconButton label="Open navigation menu" size="sm" onClick={onOpenMobileNav}>
            <Menu className="w-4 h-4 text-neutral-600 dark:text-neutral-300" />
          </IconButton>
        </div>

        {/* Contextual Breadcrumb */}
        <div className="flex items-center gap-1.5 text-xs font-mono">
          <span className="text-neutral-500 uppercase tracking-wider">{activeGroup}</span>
          <span className="text-neutral-400 dark:text-neutral-600">/</span>
          <span className="text-neutral-900 dark:text-neutral-200 font-medium tracking-wide">{activeItemName}</span>
        </div>
      </div>

      {/* Right-side controls */}
      <div className="flex items-center gap-2">
        {/* Theme Toggle Button */}
        <IconButton
          label={theme === 'dark' ? 'Switch to light monochrome theme' : 'Switch to dark monochrome theme'}
          size="sm"
          variant="outline"
          onClick={toggleTheme}
          className="border-neutral-200 dark:border-neutral-800 hover:border-neutral-400 dark:hover:border-neutral-600"
        >
          {theme === 'dark' ? (
            <Sun className="w-3.5 h-3.5 text-neutral-300 hover:text-white" />
          ) : (
            <Moon className="w-3.5 h-3.5 text-neutral-700 hover:text-neutral-950" />
          )}
        </IconButton>
      </div>
    </header>
  );
}
