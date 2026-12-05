/**
 * Test helpers: a real QueryClient and a fetch stub that routes by path.
 *
 * The components are rendered for real, with the real client and the real
 * hooks - only `fetch` is replaced. Mocking the query hooks instead would
 * test that the fixtures render, which is not the same as testing that the
 * dashboard handles what the API actually sends.
 */

import type { ReactElement } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render } from '@testing-library/react';
import { vi } from 'vitest';

/** A client with retries and caching off, so tests are deterministic. */
export function testQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: false, gcTime: 0, staleTime: 0 },
      mutations: { retry: false },
    },
  });
}

export function renderWithQuery(ui: ReactElement) {
  const client = testQueryClient();
  return {
    client,
    ...render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>),
  };
}

export interface RouteResponse {
  status?: number;
  body: unknown;
}

/**
 * Stub `fetch` with a map from URL fragment to response.
 *
 * An unmatched request throws rather than returning an empty object: a test
 * whose component asks for an endpoint the test did not plan for should fail
 * loudly, not render a blank panel and pass.
 */
export function stubFetch(routes: Record<string, RouteResponse>): void {
  vi.stubGlobal(
    'fetch',
    vi.fn((input: string | URL | Request) => {
      // Each case explicitly: `Request.toString()` returns
      // "[object Object]", so a stubbed route would never match and the
      // failure would look like a missing route rather than a bad cast.
      const url =
        typeof input === 'string'
          ? input
          : input instanceof URL
            ? input.href
            : input.url;
      const match = Object.entries(routes).find(([fragment]) =>
        url.includes(fragment),
      );

      if (!match) {
        return Promise.reject(
          new Error(`no stubbed route matches ${url}`),
        );
      }

      const [, response] = match;
      return Promise.resolve(
        new Response(JSON.stringify(response.body), {
          status: response.status ?? 200,
          headers: { 'Content-Type': 'application/json' },
        }),
      );
    }),
  );
}
