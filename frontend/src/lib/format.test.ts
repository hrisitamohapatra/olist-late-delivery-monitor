/**
 * The formatting rule these tests exist to defend:
 * **a missing number renders as "not measured", never as 0.**
 *
 * This is not cosmetic. The Python withholds a metric when a batch has too
 * few late orders to measure one, and sends null. If the dashboard turned
 * that into 0.00, a withheld lift would read as "the model has no skill" -
 * a far stronger and quite different claim from "we could not measure this".
 */

import { describe, expect, it } from 'vitest';

import {
  ACTION_SEVERITY,
  NOT_MEASURED,
  formatCount,
  formatInterval,
  formatLift,
  formatNumber,
  formatPercent,
  formatProportionAsPercent,
  formatSigned,
  formatTimestamp,
} from './format';

describe('absent values', () => {
  const formatters = [
    ['formatNumber', formatNumber],
    ['formatPercent', formatPercent],
    ['formatProportionAsPercent', formatProportionAsPercent],
    ['formatCount', formatCount],
    ['formatLift', formatLift],
    ['formatSigned', formatSigned],
  ] as const;

  it.each(formatters)('%s renders null as "not measured"', (_name, format) => {
    expect(format(null)).toBe(NOT_MEASURED);
  });

  it.each(formatters)('%s renders undefined as "not measured"', (_name, format) => {
    expect(format(undefined)).toBe(NOT_MEASURED);
  });

  it.each(formatters)('%s renders NaN as "not measured"', (_name, format) => {
    expect(format(Number.NaN)).toBe(NOT_MEASURED);
  });

  it.each(formatters)('%s never renders an absent value as a zero', (_name, format) => {
    expect(format(null)).not.toMatch(/0/);
  });

  it('distinguishes a real zero from a missing value', () => {
    // The whole point: zero is a measurement, null is the absence of one.
    expect(formatNumber(0)).toBe('0.000');
    expect(formatNumber(null)).toBe(NOT_MEASURED);
  });
});

describe('numbers', () => {
  it('formats to the requested precision', () => {
    expect(formatNumber(0.141612, 4)).toBe('0.1416');
    expect(formatNumber(1.9555, 2)).toBe('1.96');
  });

  it('treats a percent value as already scaled', () => {
    expect(formatPercent(4.501)).toBe('4.50%');
  });

  it('scales a proportion into a percent', () => {
    expect(formatProportionAsPercent(0.02277)).toBe('2.28%');
  });

  it('groups thousands', () => {
    expect(formatCount(32150)).toBe('32,150');
  });

  it('marks a lift as a multiple of the no-skill floor', () => {
    expect(formatLift(1.226)).toBe('1.23x');
  });

  it('signs a positive change and leaves a negative one alone', () => {
    expect(formatSigned(0.3)).toBe('+0.30');
    expect(formatSigned(-1.09)).toBe('-1.09');
    expect(formatSigned(0)).toBe('0.00');
  });
});

describe('intervals', () => {
  it('shows the point estimate with its bounds', () => {
    expect(formatInterval(0.07589, 0.05, 0.1, 4)).toBe(
      '0.0759 (0.0500 to 0.1000)',
    );
  });

  it('falls back to the point estimate when bounds are missing', () => {
    expect(formatInterval(0.0759, null, null, 4)).toBe('0.0759');
  });

  it('is "not measured" without a point estimate', () => {
    expect(formatInterval(null, 0.1, 0.2)).toBe(NOT_MEASURED);
  });
});

describe('timestamps', () => {
  it('returns "unknown" for a missing timestamp', () => {
    expect(formatTimestamp(null)).toBe('unknown');
    expect(formatTimestamp(undefined)).toBe('unknown');
  });

  it('passes an unparseable string through rather than showing "Invalid Date"', () => {
    expect(formatTimestamp('not a date')).toBe('not a date');
  });

  it('renders a real timestamp', () => {
    const rendered = formatTimestamp('2026-12-05T15:10:39');
    expect(rendered).toContain('2026');
    expect(rendered).not.toContain('Invalid');
  });
});

describe('action severity', () => {
  it('matches ACTION_PRECEDENCE in monitoring/triggers.py', () => {
    // If the Python precedence changes, this is what notices. The order
    // there is retrain, recalibrate, investigate, none - most severe first.
    expect(
      Object.entries(ACTION_SEVERITY)
        .sort(([, a], [, b]) => b - a)
        .map(([name]) => name),
    ).toEqual(['retrain', 'recalibrate', 'investigate', 'none']);
  });

  it('ranks a retrain above a recalibration', () => {
    // Refitting the model refits the calibrator, so a retrain subsumes it.
    expect(ACTION_SEVERITY['retrain']).toBeGreaterThan(
      ACTION_SEVERITY['recalibrate'] ?? 0,
    );
  });
});
