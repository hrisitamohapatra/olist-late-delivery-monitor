/**
 * The client's job is to turn a failure into something the UI can act on.
 *
 * The case that matters most is the **503 for an output that has not been
 * generated yet**. The API answers it with a machine-readable code and the
 * name of the command that produces the file, specifically so the dashboard
 * can render a designed state instead of an error. If `isNotGeneratedYet` or
 * `generator` broke, that would silently degrade into a red "something went
 * wrong" box, which is exactly what the API went to the trouble of avoiding.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ApiError, API_BASE_URL, getJson, postJson, request } from './client';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('successful requests', () => {
  beforeEach(() => {
    // `mockImplementation`, not `mockResolvedValue`: a Response body can
    // only be read once, so resolving the same instance twice makes the
    // second call fail with "body already read" - a bug in the test that
    // looks exactly like a bug in the client.
    vi.stubGlobal(
      'fetch',
      vi.fn(() => Promise.resolve(jsonResponse({ status: 'ok' }))),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('returns the parsed body', async () => {
    await expect(getJson<{ status: string }>('/health')).resolves.toEqual({
      status: 'ok',
    });
  });

  it('prefixes the configured base URL', async () => {
    await getJson('/health');
    const call = vi.mocked(fetch).mock.calls[0];
    expect(call?.[0]).toBe(`${API_BASE_URL}/health`);
  });

  it('asks for JSON', async () => {
    await getJson('/health');
    const init = vi.mocked(fetch).mock.calls[0]?.[1];
    const headers = init?.headers as Record<string, string>;
    expect(headers['Accept']).toBe('application/json');
  });

  it('sets a JSON content type only when there is a body', async () => {
    await getJson('/health');
    const getHeaders = vi.mocked(fetch).mock.calls[0]?.[1]?.headers as Record<
      string,
      string
    >;
    expect(getHeaders['Content-Type']).toBeUndefined();

    await postJson('/predict', { a: 1 });
    const postHeaders = vi.mocked(fetch).mock.calls[1]?.[1]?.headers as Record<
      string,
      string
    >;
    expect(postHeaders['Content-Type']).toBe('application/json');
  });
});

describe('a 503 for an output that has not been generated', () => {
  const body = {
    error: 'monitoring_data_unavailable',
    detail:
      'drift is not available: drift.json has not been generated. Run `python -m monitoring.replay` to create it.',
    fields: [{ output: 'drift', generator: 'python -m monitoring.replay' }],
  };

  beforeEach(() => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse(body, 503)));
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('is recognised as a designed state, not a generic failure', async () => {
    const error = await getJson('/monitoring/drift').catch(
      (caught: unknown) => caught,
    );
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).isNotGeneratedYet).toBe(true);
    expect((error as ApiError).isModelMissing).toBe(false);
  });

  it('exposes the command that would create the file', async () => {
    const error = (await getJson('/monitoring/drift').catch(
      (caught: unknown) => caught,
    )) as ApiError;
    expect(error.generator).toBe('python -m monitoring.replay');
  });

  it('carries the API\'s own detail as the message', async () => {
    const error = (await getJson('/monitoring/drift').catch(
      (caught: unknown) => caught,
    )) as ApiError;
    expect(error.message).toContain('has not been generated');
  });
});

describe('a 503 for a missing model', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        jsonResponse(
          {
            error: 'model_not_loaded',
            detail: 'no model artifact is loaded',
          },
          503,
        ),
      ),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('is distinguished from an ungenerated output, despite sharing the status', async () => {
    // Both are 503. They need different messages on screen, so the code -
    // not the status - has to be what the UI branches on.
    const error = (await getJson('/predict').catch(
      (caught: unknown) => caught,
    )) as ApiError;
    expect(error.isModelMissing).toBe(true);
    expect(error.isNotGeneratedYet).toBe(false);
  });
});

describe('a 422 from the request schema', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        jsonResponse(
          {
            error: 'validation_error',
            detail: '2 field(s) failed validation.',
            fields: [
              {
                field: 'customer_zip_prefix',
                message: 'Input should be greater than or equal to 1000',
                type: 'greater_than_equal',
              },
              { field: 'seller_state', message: 'Field required', type: 'missing' },
            ],
          },
          422,
        ),
      ),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('flattens the field errors for display beside each input', async () => {
    const error = (await postJson('/predict', {}).catch(
      (caught: unknown) => caught,
    )) as ApiError;
    expect(error.fieldErrors).toEqual([
      {
        field: 'customer_zip_prefix',
        message: 'Input should be greater than or equal to 1000',
      },
      { field: 'seller_state', message: 'Field required' },
    ]);
  });

  it('reports the status alongside them', async () => {
    const error = (await postJson('/predict', {}).catch(
      (caught: unknown) => caught,
    )) as ApiError;
    expect(error.status).toBe(422);
    expect(error.code).toBe('validation_error');
  });
});

describe('failures that are not the API answering', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('reports status 0 when the API cannot be reached, with how to start it', async () => {
    // Status 0 has to be distinguishable from a 500: the fix is to start the
    // server, not to read its logs.
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('failed')));

    const error = (await getJson('/health').catch(
      (caught: unknown) => caught,
    )) as ApiError;
    expect(error.status).toBe(0);
    expect(error.message).toContain('uvicorn');
  });

  it('times out rather than spinning forever', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((_url: string, init?: RequestInit) => {
        return new Promise((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => {
            reject(new DOMException('aborted', 'AbortError'));
          });
        });
      }),
    );

    // A short timeout for the test's sake: the real one is 15 seconds,
    // which outlasts vitest's own per-test limit.
    const error = (await request('/health', { timeoutMs: 50 }).catch(
      (caught: unknown) => caught,
    )) as ApiError;
    expect(error.status).toBe(0);
    expect(error.message).toMatch(/did not respond/);
  });

  it('survives an error body that is not JSON', async () => {
    // A proxy or a crash before the handler can produce HTML. The status is
    // still the useful signal and must not be lost to a parse failure.
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response('<html>502 Bad Gateway</html>', { status: 502 }),
      ),
    );

    const error = (await getJson('/health').catch(
      (caught: unknown) => caught,
    )) as ApiError;
    expect(error.status).toBe(502);
    expect(error.body).toBeNull();
    expect(error.code).toBeNull();
    expect(error.fieldErrors).toEqual([]);
  });
});
