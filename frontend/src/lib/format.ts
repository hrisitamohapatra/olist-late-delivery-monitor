/**
 * Formatting helpers, kept pure so they can be tested without a DOM.
 *
 * ### The rule these all follow
 *
 * **A missing number renders as "not measured", never as 0.**
 *
 * This is the frontend half of a decision made in the Python: a batch with
 * too few late orders has its metric withheld with a reason rather than
 * reported as a number nobody should act on. If the dashboard turned those
 * nulls into zeros, a withheld metric would appear as a lift of 0.00 - which
 * reads as "the model has no skill", a far stronger and quite different
 * claim from "we could not measure this".
 *
 * Every function here therefore takes `number | null | undefined` and has a
 * visible answer for the absent case.
 */

/** What an absent value looks like on screen. */
export const NOT_MEASURED = 'not measured';

function isAbsent(value: number | null | undefined): value is null | undefined {
  return value === null || value === undefined || Number.isNaN(value);
}

/** A plain number to a fixed number of decimals. */
export function formatNumber(
  value: number | null | undefined,
  decimals = 3,
): string {
  if (isAbsent(value)) return NOT_MEASURED;
  return value.toFixed(decimals);
}

/** A value already expressed in percent (e.g. 4.501) as "4.50%". */
export function formatPercent(
  value: number | null | undefined,
  decimals = 2,
): string {
  if (isAbsent(value)) return NOT_MEASURED;
  return `${value.toFixed(decimals)}%`;
}

/** A proportion in 0..1 (e.g. 0.0553) as "5.53%". */
export function formatProportionAsPercent(
  value: number | null | undefined,
  decimals = 2,
): string {
  if (isAbsent(value)) return NOT_MEASURED;
  return `${(value * 100).toFixed(decimals)}%`;
}

/** Thousands separators, for order counts. */
export function formatCount(value: number | null | undefined): string {
  if (isAbsent(value)) return NOT_MEASURED;
  return value.toLocaleString('en-GB');
}

/**
 * A lift, with the no-skill floor made explicit.
 *
 * "2.25x the no-skill floor" rather than "0.1477", because PR-AUC's floor is
 * the prevalence rather than 0.5, and a bare PR-AUC of 0.1477 looks terrible
 * to anyone who assumes otherwise.
 */
export function formatLift(value: number | null | undefined): string {
  if (isAbsent(value)) return NOT_MEASURED;
  return `${value.toFixed(2)}x`;
}

/** A signed value, so a change of -1.09 reads as a fall and +0.3 as a rise. */
export function formatSigned(
  value: number | null | undefined,
  decimals = 2,
): string {
  if (isAbsent(value)) return NOT_MEASURED;
  const sign = value > 0 ? '+' : '';
  return `${sign}${value.toFixed(decimals)}`;
}

/** An ISO timestamp as a readable date and time, or the raw string if unparseable. */
export function formatTimestamp(value: string | null | undefined): string {
  if (!value) return 'unknown';
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return value;
  return parsed.toLocaleString('en-GB', {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}

/** A bootstrap interval as "0.142 (0.126 to 0.159)". */
export function formatInterval(
  point: number | null | undefined,
  low: number | null | undefined,
  high: number | null | undefined,
  decimals = 3,
): string {
  if (isAbsent(point)) return NOT_MEASURED;
  if (isAbsent(low) || isAbsent(high)) return point.toFixed(decimals);
  return `${point.toFixed(decimals)} (${low.toFixed(decimals)} to ${high.toFixed(
    decimals,
  )})`;
}

/* -------------------------------------------------------------------------
 * Vocabulary shared with the charts and tables
 * ---------------------------------------------------------------------- */

export const BAND_LABEL: Record<string, string> = {
  stable: 'Stable',
  moderate: 'Moderate',
  major: 'Major',
};

export const ACTION_LABEL: Record<string, string> = {
  none: 'No action',
  investigate: 'Investigate',
  recalibrate: 'Recalibrate',
  retrain: 'Retrain',
};

/**
 * How severe an action is, for ordering and colouring.
 *
 * Mirrors `ACTION_PRECEDENCE` in monitoring/triggers.py. Duplicating the
 * order here is a real (if small) risk of the two drifting apart, which is
 * why `format.test.ts` asserts the exact list - if the Python precedence
 * changes, the test is the thing that notices.
 */
export const ACTION_SEVERITY: Record<string, number> = {
  none: 0,
  investigate: 1,
  recalibrate: 2,
  retrain: 3,
};
