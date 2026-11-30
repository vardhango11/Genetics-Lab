import { createContext, useContext } from 'react';

export interface RouterContextValue {
  path: string;
  navigate: (to: string, options?: { replace?: boolean }) => void;
  basePath: string;
}

export const RouterContext = createContext<RouterContextValue | null>(null);

export function useRouter(): RouterContextValue {
  const ctx = useContext(RouterContext);
  if (!ctx) {
    return {
      path: '/',
      navigate: () => {},
      basePath: '',
    };
  }
  return ctx;
}
