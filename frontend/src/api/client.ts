/**
 * The one place this dashboard talks to the network.
 *
 * Everything goes through `request`, which means there is exactly one place
 * that knows how a failure is shaped. That matters most for the **503**: the
 * API answers "this monitoring file has not been generated yet" with a 503
 * and the name of the command that produces it, and the dashboard has to
 * render that as a designed state rather than as a crash. If each component
 * called `fetch` itself, that handling would be copied five times and get it
 * slightly wrong in at least one.
 */

import type { ApiErrorBody } from './types';

/**
 * The API's base URL.
 *
 * Read from `VITE_API_BASE_URL` so a different port can be used without
 * editing code, defaulting to the address `src/config.py` binds to. This is
 * an address, not a credential: **no secret belongs in any VITE_ variable**,
 * because everything prefixed `VITE_` is inlined into the built JavaScript
 * and shipped to the browser in clear text.
 */
export const API_BASE_URL: string =
  import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000';

/** How long to wait before giving up on a request. */
export const REQUEST_TIMEOUT_MS = 15_000;

/**
 * A failed request, carrying the API's own error envelope when there was one.
 *
 * `body` is the parsed `ErrorResponse`, so a caller can distinguish
 * "monitoring_data_unavailable" from "model_not_loaded" without parsing
 * prose. Both arrive as 503, and they need different messages on screen.
 */
export class ApiError extends Error {
  readonly status: number;
  readonly body: ApiErrorBody | null;
  readonly url: string;

  constructor(
    message: string,
    options: { status: number; body: ApiErrorBody | null; url: string },
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = options.status;
    this.body = options.body;
    this.url = options.url;
  }

  /** The API's machine-readable error code, when it sent one. */
  get code(): string | null {
    return this.body?.error ?? null;
  }

  /** True when the resource is expected to exist but has not been made yet. */
  get isNotGeneratedYet(): boolean {
    return this.status === 503 && this.code === 'monitoring_data_unavailable';
  }

  /** True when the API started without a model artifact. */
  get isModelMissing(): boolean {
    return this.status === 503 && this.code === 'model_not_loaded';
  }

  /** The command that would produce the missing output, if the API named one. */
  get generator(): string | null {
    const fields = this.body?.fields;
    if (!fields || fields.length === 0) return null;
    const first = fields[0];
    const generator = first?.['generator'];
    return typeof generator === 'string' ? generator : null;
  }

  /** Field-level validation failures from a 422, flattened for display. */
  get fieldErrors(): { field: string; message: string }[] {
    const fields = this.body?.fields;
    if (!fields) return [];
    return fields
      .map((entry) => ({
        field: typeof entry['field'] === 'string' ? entry['field'] : '',
        message: typeof entry['message'] === 'string' ? entry['message'] : '',
      }))
      .filter((entry) => entry.field !== '' || entry.message !== '');
  }
}

/** Parse an error body without letting a malformed one mask the real status. */
async function readErrorBody(response: Response): Promise<ApiErrorBody | null> {
  try {
    const parsed: unknown = await response.json();
    if (parsed && typeof parsed === 'object' && 'error' in parsed) {
      return parsed as ApiErrorBody;
    }
    return null;
  } catch {
    // A non-JSON error body is a real possibility (a proxy, a crash before
    // the handler ran). The status code is still the useful signal, so it
    // must not be lost to a parse failure.
    return null;
  }
}

/**
 * Perform one request and return the parsed JSON, or throw `ApiError`.
 *
 * The timeout exists because a dev server that is simply not running leaves
 * `fetch` pending for a long time on some platforms, and an eternal spinner
 * is a worse answer than "could not reach the API".
 */
export async function request<T>(
  path: string,
  init?: RequestInit & { timeoutMs?: number },
): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  const controller = new AbortController();
  const timeout = setTimeout(
    () => controller.abort(),
    init?.timeoutMs ?? REQUEST_TIMEOUT_MS,
  );

  try {
    const response = await fetch(url, {
      ...init,
      signal: controller.signal,
      headers: {
        Accept: 'application/json',
        ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
        ...init?.headers,
      },
    });

    if (!response.ok) {
      const body = await readErrorBody(response);
      throw new ApiError(body?.detail ?? `${response.status} from ${path}`, {
        status: response.status,
        body,
        url,
      });
    }

    return (await response.json()) as T;
  } catch (error) {
    if (error instanceof ApiError) throw error;

    if (error instanceof DOMException && error.name === 'AbortError') {
      throw new ApiError(
        `The API did not respond within ${
          (init?.timeoutMs ?? REQUEST_TIMEOUT_MS) / 1000
        }s. Is it running at ${API_BASE_URL}?`,
        { status: 0, body: null, url },
      );
    }

    // Status 0 means the request never got an answer: the API is not
    // running, or the browser blocked it. Worth distinguishing from a 500,
    // because the fix is completely different - start the server, rather
    // than read the server's logs.
    throw new ApiError(
      `Could not reach the API at ${API_BASE_URL}. Start it with ` +
        `\`.venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000\`.`,
      { status: 0, body: null, url },
    );
  } finally {
    clearTimeout(timeout);
  }
}

export function getJson<T>(path: string): Promise<T> {
  return request<T>(path, { method: 'GET' });
}

export function postJson<T>(path: string, payload: unknown): Promise<T> {
  return request<T>(path, { method: 'POST', body: JSON.stringify(payload) });
}
