import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

import { App } from './App';
import { shouldRetry } from './api/queries';
import './styles.css';

/**
 * One QueryClient for the whole app, created outside the component so a
 * re-render cannot replace it and throw away the cache.
 *
 * The retry policy is set here as well as per query, so a hook added later
 * without its own options still inherits the right behaviour: retry only
 * when the request never reached the API, because every answer the API
 * actually gave is a considered one.
 */
const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: shouldRetry,
      refetchOnWindowFocus: false,
      staleTime: 60_000,
    },
  },
});

const container = document.getElementById('root');
if (!container) {
  throw new Error('index.html must contain <div id="root"></div>');
}

createRoot(container).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <App />
    </QueryClientProvider>
  </StrictMode>,
);
