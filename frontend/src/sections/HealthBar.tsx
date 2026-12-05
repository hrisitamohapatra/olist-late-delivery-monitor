/**
 * The strip at the top: is the API up, is a model loaded, which outputs exist.
 *
 * It shows `degraded` prominently when the API is running but has no model,
 * because that is a 200 response that nonetheless means nothing will score.
 * A green tick on a reachable-but-useless API is the kind of reassurance a
 * dashboard should never give.
 */

import { useHealth } from '../api/queries';
import { ApiError, API_BASE_URL } from '../api/client';
import { formatNumber, formatTimestamp } from '../lib/format';

export function HealthBar() {
  const health = useHealth();

  if (health.isPending) {
    return (
      <div className="health" role="status">
        <span>Checking the API at {API_BASE_URL}...</span>
      </div>
    );
  }

  if (health.error) {
    const message =
      health.error instanceof ApiError
        ? health.error.message
        : String(health.error);
    return (
      <div className="health health-degraded" role="alert">
        <span>
          <span className="key">API</span>
          <span className="val">unreachable</span>
        </span>
        <span>{message}</span>
      </div>
    );
  }

  const data = health.data;
  if (!data) return null;

  const outputs = Object.entries(data.monitoring_outputs_available);
  const missing = outputs.filter(([, available]) => !available).map(([name]) => name);

  return (
    <div
      className={`health${data.status === 'ok' ? '' : ' health-degraded'}`}
      role="status"
    >
      <span>
        <span className="key">API</span>
        <span className="val">{data.status}</span>
      </span>
      <span>
        <span className="key">Model</span>
        <span className="val">
          {data.model_loaded ? 'loaded' : 'not loaded'}
        </span>
      </span>
      <span>
        <span className="key">Trained</span>
        <span className="val">{formatTimestamp(data.model_trained_at)}</span>
      </span>
      <span>
        <span className="key">Threshold</span>
        <span className="val">{formatNumber(data.threshold, 4)}</span>
      </span>
      <span>
        <span className="key">Features</span>
        <span className="val">{data.n_features ?? '-'}</span>
      </span>
      <span>
        <span className="key">Outputs</span>
        <span className="val">
          {missing.length === 0
            ? `all ${outputs.length} present`
            : `missing: ${missing.join(', ')}`}
        </span>
      </span>
    </div>
  );
}
