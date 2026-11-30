import React, { useState, useEffect, useCallback, useMemo } from 'react';
import { RouterContext, useRouter } from './context';

function getBasePath(): string {
  const base = import.meta.env.BASE_URL || '/';
  return base.endsWith('/') ? base.slice(0, -1) : base;
}

function normalizePath(rawPath: string, basePath: string): string {
  // If hash routing is used (e.g., #/datasets), prioritize the hash route
  if (typeof window !== 'undefined' && window.location.hash.startsWith('#/')) {
    const hashPath = window.location.hash.slice(1);
    const clean = hashPath.split('?')[0];
    return clean === '' ? '/' : clean;
  }

  let path = rawPath.split('?')[0];

  // Strip basePath prefix if present
  if (basePath && path.startsWith(basePath)) {
    path = path.slice(basePath.length);
  }

  // Ensure leading slash
  if (!path.startsWith('/')) {
    path = '/' + path;
  }

  // Remove trailing slash unless it's just "/"
  if (path.length > 1 && path.endsWith('/')) {
    path = path.slice(0, -1);
  }

  return path;
}

export function RouterProvider({ children }: { children: React.ReactNode }): React.JSX.Element {
  const basePath = useMemo(() => getBasePath(), []);

  const [currentPath, setCurrentPath] = useState<string>(() => {
    if (typeof window === 'undefined') return '/';
    return normalizePath(window.location.pathname, basePath);
  });

  useEffect(() => {
    if (typeof window === 'undefined') return;

    const handleLocationChange = () => {
      setCurrentPath(normalizePath(window.location.pathname, basePath));
    };

    window.addEventListener('popstate', handleLocationChange);
    window.addEventListener('hashchange', handleLocationChange);

    return () => {
      window.removeEventListener('popstate', handleLocationChange);
      window.removeEventListener('hashchange', handleLocationChange);
    };
  }, [basePath]);

  const navigate = useCallback(
    (to: string, options?: { replace?: boolean }) => {
      if (typeof window === 'undefined') return;

      const targetPath = normalizePath(to, basePath);
      const fullUrl = basePath ? `${basePath}${targetPath}` : targetPath;

      if (options?.replace) {
        window.history.replaceState({}, '', fullUrl);
      } else {
        window.history.pushState({}, '', fullUrl);
      }

      setCurrentPath(targetPath);
      window.scrollTo(0, 0);
    },
    [basePath]
  );

  return (
    <RouterContext.Provider value={{ path: currentPath, navigate, basePath }}>
      {children}
    </RouterContext.Provider>
  );
}

export interface LinkProps extends React.AnchorHTMLAttributes<HTMLAnchorElement> {
  to: string;
  replace?: boolean;
  activeClassName?: string;
}

export function Link({
  to,
  replace = false,
  className = '',
  activeClassName = '',
  children,
  onClick,
  ...rest
}: LinkProps): React.JSX.Element {
  const { path: currentPath, navigate, basePath } = useRouter();
  const normalizedTarget = normalizePath(to, basePath);
  const isActive = currentPath === normalizedTarget;

  const handleClick = (e: React.MouseEvent<HTMLAnchorElement>) => {
    onClick?.(e);
    // Let browser handle modifier clicks (cmd/ctrl click, new tab, middle click)
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) {
      return;
    }
    e.preventDefault();
    navigate(normalizedTarget, { replace });
  };

  const href = basePath ? `${basePath}${normalizedTarget}` : normalizedTarget;
  const combinedClassName = `${className} ${isActive ? activeClassName : ''}`.trim();

  return (
    <a
      href={href}
      onClick={handleClick}
      className={combinedClassName}
      aria-current={isActive ? 'page' : undefined}
      {...rest}
    >
      {children}
    </a>
  );
}

export interface RouteProps {
  path: string;
  element: React.ReactNode;
}

export interface SwitchProps {
  children: React.ReactNode;
  fallback?: React.ReactNode;
}

export function Routes({ children, fallback = null }: SwitchProps): React.JSX.Element | null {
  const { path: currentPath } = useRouter();

  let matchedElement: React.ReactNode = null;

  React.Children.forEach(children, (child) => {
    if (matchedElement || !React.isValidElement<RouteProps>(child)) return;
    if (child.props.path === currentPath) {
      matchedElement = child.props.element;
    }
  });

  return <>{matchedElement || fallback}</>;
}

export function Route({ element }: RouteProps): React.JSX.Element {
  return <>{element}</>;
}
