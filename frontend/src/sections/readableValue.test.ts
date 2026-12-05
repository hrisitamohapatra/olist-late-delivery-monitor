/**
 * The API sends a feature's value as a string, because it can be a number, a
 * category or missing and `str()` is the only representation covering all
 * three. That is the right call on the server and it puts the formatting
 * problem here: a derived float arrives in full precision.
 */

import { describe, expect, it } from 'vitest';

import { readableValue } from './PredictSection';

describe('readableValue', () => {
  it('trims a long derived float', () => {
    // The real case: promised_days came back from a live request as
    // "20.354166666666668", which is accurate and unreadable.
    expect(readableValue('20.354166666666668')).toBe('20.354');
  });

  it('leaves a whole number without decimals', () => {
    expect(readableValue('2')).toBe('2');
    expect(readableValue('357.0')).toBe('357');
  });

  it('passes a category code through untouched', () => {
    // A number formatter must never get near these.
    expect(readableValue('RJ')).toBe('RJ');
    expect(readableValue('bed_bath_table')).toBe('bed_bath_table');
  });

  it('says "missing" for an imputed feature', () => {
    // distance_km and the seller-history features are optional, so this is
    // a normal outcome, not an error.
    expect(readableValue(null)).toBe('missing');
  });

  it('does not mistake an empty string for zero', () => {
    expect(readableValue('')).toBe('');
    expect(readableValue('   ')).toBe('   ');
  });

  it('keeps a negative value negative', () => {
    expect(readableValue('-0.2161')).toBe('-0.216');
  });
});
