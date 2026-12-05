/**
 * TanStack Query hooks, one per endpoint.
 *
 * This is the only state management in the project, and deliberately so:
 * every piece of state this dashboard has is *server* state - data that
 * lives in the API and is cached here. A store like Redux or Zustand would
 * be a second copy of the server's data that can disagree with it.
 *
 * ### Why retrying is mostly turned off
 *
 * The default is to retry a failed query three times. That is right for a
 * flaky network and wrong here. A 503 meaning "drift.json has not been
 * generated" will be a 503 on all three attempts: retrying delays the
 * correct message by several seconds and makes the dashboard look broken
 * rather than informative. The same goes for a 422. So retries are limited
 * to genuine transport failures, and even then to one.
 */

import { useMutation, useQuery } from '@tanstack/react-query';
import type { UseMutationResult, UseQueryResult } from '@tanstack/react-query';

import { ApiError, getJson, postJson } from './client';
import type {
  DriftReport,
  HealthResponse,
  ModelMetrics,
  OutputsReport,
  PerformanceReport,
  PredictRequest,
  PredictResponse,
} from './types';

/** Query keys in one place, so a typo cannot silently split a cache entry. */
export const queryKeys = {
  health: ['health'] as const,
  outputs: ['monitoring', 'outputs'] as const,
  metrics: ['model', 'metrics'] as const,
  drift: ['monitoring', 'drift'] as const,
  performance: ['monitoring', 'performance'] as const,
};

/**
 * Retry only when the request never reached the API.
 *
 * `status === 0` is the "could not connect" case from `client.ts`, which a
 * retry can genuinely fix - the user may be starting the server right now.
 * Every status the API actually returned is a considered answer, and asking
 * again will not change it.
 */
export function shouldRetry(failureCount: number, error: unknown): boolean {
  if (!(error instanceof ApiError)) return false;
  return error.status === 0 && failureCount < 1;
}

const sharedOptions = {
  retry: shouldRetry,
  // The committed JSON changes only when someone re-runs a script, so
  // re-fetching on every window focus would be pure noise.
  refetchOnWindowFocus: false,
  staleTime: 60_000,
};

// `useQuery` cannot infer the error type from the queryFn - TypeScript has no
// way to know what a function throws - so each hook states it explicitly.
// Without it the error is `unknown` and every component would have to narrow
// it again before reaching the 503 handling.
export function useHealth(): UseQueryResult<HealthResponse, ApiError> {
  return useQuery<HealthResponse, ApiError>({
    queryKey: queryKeys.health,
    queryFn: () => getJson<HealthResponse>('/health'),
    ...sharedOptions,
    // Health is the one thing worth re-checking without a reload: it is how
    // the user finds out the API came back up.
    staleTime: 10_000,
  });
}

export function useOutputs(): UseQueryResult<OutputsReport, ApiError> {
  return useQuery<OutputsReport, ApiError>({
    queryKey: queryKeys.outputs,
    queryFn: () => getJson<OutputsReport>('/monitoring/outputs'),
    ...sharedOptions,
  });
}

export function useModelMetrics(): UseQueryResult<ModelMetrics, ApiError> {
  return useQuery<ModelMetrics, ApiError>({
    queryKey: queryKeys.metrics,
    queryFn: () => getJson<ModelMetrics>('/model/metrics'),
    ...sharedOptions,
  });
}

export function useDrift(): UseQueryResult<DriftReport, ApiError> {
  return useQuery<DriftReport, ApiError>({
    queryKey: queryKeys.drift,
    queryFn: () => getJson<DriftReport>('/monitoring/drift'),
    ...sharedOptions,
  });
}

export function usePerformance(): UseQueryResult<PerformanceReport, ApiError> {
  return useQuery<PerformanceReport, ApiError>({
    queryKey: queryKeys.performance,
    queryFn: () => getJson<PerformanceReport>('/monitoring/performance'),
    ...sharedOptions,
  });
}

/**
 * Scoring one order.
 *
 * A mutation rather than a query, because it is a POST with a body the user
 * composed - there is nothing to cache and nothing to refetch. No retry at
 * all: a 422 will be a 422 again, and silently re-sending a scoring request
 * would be confusing.
 */
export function usePredict(): UseMutationResult<
  PredictResponse,
  ApiError,
  PredictRequest
> {
  return useMutation({
    mutationFn: (order: PredictRequest) =>
      postJson<PredictResponse>('/predict', order),
    retry: false,
  });
}
