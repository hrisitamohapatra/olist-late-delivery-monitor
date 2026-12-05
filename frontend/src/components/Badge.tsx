import { ACTION_LABEL, BAND_LABEL } from '../lib/format';

/** A drift band: stable, moderate or major. */
export function BandBadge({ band }: { band: string }) {
  return (
    <span className={`badge badge-${band}`}>{BAND_LABEL[band] ?? band}</span>
  );
}

/** A trigger verdict: no action, investigate, recalibrate or retrain. */
export function ActionBadge({ action }: { action: string }) {
  return (
    <span className={`badge badge-${action}`}>
      {ACTION_LABEL[action] ?? action}
    </span>
  );
}

/**
 * Marks anything synthetic.
 *
 * The shifted batch is invented data. It is labelled everywhere it appears,
 * in a colour used for nothing else, so no reader can mistake it for a real
 * month of orders.
 */
export function SyntheticBadge() {
  return <span className="badge badge-synthetic">Synthetic</span>;
}
