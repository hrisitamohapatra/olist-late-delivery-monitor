/**
 * Loading, error and not-yet-generated states, in one place.
 *
 * The interesting case is the last one. The API answers a request for an
 * output that has not been produced yet with **503 and the name of the
 * command that produces it**, deliberately rather than a 404 or an empty
 * object. An empty drift object would be read as "no drift", which is a much
 * stronger claim than "not measured yet".
 *
 * So the dashboard treats it as a designed state: an amber panel that says
 * what is missing and prints the exact command to run. That is the whole
 * reason the API bothers to name its generators.
 */

import type { ReactNode } from 'react';
import type { UseQueryResult } from '@tanstack/react-query';

import { ApiError } from '../api/client';

export function Loading({ what }: { what: string }) {
  return (
    <div className="state" role="status">
      Loading {what}...
    </div>
  );
}

/** The 503 "run this to create it" state. */
export function NotGeneratedYet({ error }: { error: ApiError }) {
  const generator = error.generator;
  return (
    <div className="state state-unavailable">
      <h4>Not generated yet</h4>
      <p>{error.body?.detail ?? error.message}</p>
      {generator === null ? null : (
        <>
          <p>Produce it with:</p>
          <pre>{generator}</pre>
        </>
      )}
    </div>
  );
}

/** The API is up but has no model artifact loaded. */
function ModelMissing({ error }: { error: ApiError }) {
  return (
    <div className="state state-unavailable">
      <h4>No model loaded</h4>
      <p>{error.body?.detail ?? error.message}</p>
      <pre>.venv\Scripts\python.exe -m src.train</pre>
    </div>
  );
}

/** Anything else, including the API not being reachable at all. */
function Failed({ error, what }: { error: ApiError; what: string }) {
  const unreachable = error.status === 0;
  return (
    <div className="state state-error">
      <h4>
        {unreachable ? 'Cannot reach the API' : `Could not load ${what}`}
        {unreachable ? null : ` (HTTP ${error.status})`}
      </h4>
      <p>{error.message}</p>
      {error.fieldErrors.length === 0 ? null : (
        <ul>
          {error.fieldErrors.map((field) => (
            <li key={field.field}>
              <code>{field.field}</code>: {field.message}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/**
 * Render a query's data, or the right state for why there is none.
 *
 * A render-prop rather than a wrapper component, so the success branch gets
 * `data` already narrowed to non-undefined and no component has to repeat a
 * `data ?? fallback` dance.
 */
export function QueryState<T>({
  query,
  what,
  children,
}: {
  query: UseQueryResult<T, ApiError>;
  what: string;
  children: (data: T) => ReactNode;
}) {
  if (query.isPending) return <Loading what={what} />;

  if (query.error) {
    const error = query.error;
    if (!(error instanceof ApiError)) {
      return <div className="state state-error">{String(error)}</div>;
    }
    if (error.isNotGeneratedYet) return <NotGeneratedYet error={error} />;
    if (error.isModelMissing) return <ModelMissing error={error} />;
    return <Failed error={error} what={what} />;
  }

  if (query.data === undefined) {
    // Reachable only if a query resolves with undefined, which would be a
    // bug in a queryFn rather than a server problem. Said plainly instead
    // of rendering nothing and looking like a blank panel.
    return <div className="state">No data returned for {what}.</div>;
  }

  return <>{children(query.data)}</>;
}
