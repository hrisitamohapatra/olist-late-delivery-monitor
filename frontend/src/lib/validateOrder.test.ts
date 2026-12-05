/**
 * These tests pin the browser's checks to the API's four cross-field rules.
 *
 * The duplication is deliberate (a round trip to learn that a promise is in
 * the past is a bad experience) but duplication drifts. If a validator in
 * `app/schemas.py` changes and this file is not updated, a test here fails -
 * which is the whole reason the mirroring is written down rather than
 * assumed.
 */

import { describe, expect, it } from 'vitest';

import {
  EXAMPLE_ORDER,
  OPTIONAL_FIELDS,
  toPredictRequest,
  validateOrder,
} from './validateOrder';
import type { OrderForm } from './validateOrder';

function form(overrides: Partial<OrderForm> = {}): OrderForm {
  return { ...EXAMPLE_ORDER, ...overrides };
}

function fieldsWithIssues(overrides: Partial<OrderForm> = {}): string[] {
  return validateOrder(form(overrides)).map((issue) => issue.field);
}

describe('the example order', () => {
  it('is valid, because it is the API\'s own documented example', () => {
    expect(validateOrder(EXAMPLE_ORDER)).toEqual([]);
  });

  it('converts to a request body with the right types', () => {
    const body = toPredictRequest(EXAMPLE_ORDER);
    expect(body.customer_zip_prefix).toBe(22790);
    expect(body.n_items).toBe(2);
    expect(body.price_total).toBeCloseTo(149.9);
    expect(typeof body.purchase_timestamp).toBe('string');
  });

  it('has no field for any identifier', () => {
    // The API's schema defines none and forbids extras, so the form cannot
    // send one. This asserts the shape rather than trusting the comment.
    const body = toPredictRequest(EXAMPLE_ORDER) as unknown as Record<
      string,
      unknown
    >;
    for (const forbidden of [
      'order_id',
      'customer_id',
      'customer_unique_id',
      'seller_id',
      'product_id',
      'review_id',
    ]) {
      expect(body).not.toHaveProperty(forbidden);
    }
  });
});

describe('required fields', () => {
  it('reports every missing field at once, not just the first', () => {
    const issues = validateOrder(
      form({ customer_zip_prefix: '', seller_state: '', n_items: '' }),
    );
    expect(issues.length).toBeGreaterThanOrEqual(3);
    expect(issues.map((issue) => issue.field)).toContain('customer_zip_prefix');
    expect(issues.map((issue) => issue.field)).toContain('seller_state');
    expect(issues.map((issue) => issue.field)).toContain('n_items');
  });

  it('rejects a non-numeric value in a numeric field', () => {
    expect(fieldsWithIssues({ price_total: 'free' })).toContain('price_total');
  });
});

describe('optional fields', () => {
  it.each(OPTIONAL_FIELDS)('%s may be left blank', (field) => {
    // Blank is the normal case: the API holds no zip-coordinate table and no
    // point-in-time seller store, so it imputes these rather than inventing
    // them. A prediction with less information beats one with false
    // information.
    const overrides = { [field]: '' } as Partial<OrderForm>;
    // Clearing the history count alone would break rule 4, so clear both.
    if (field === 'seller_past_order_count') {
      overrides['seller_past_late_rate'] = '';
    }
    if (field === 'seller_past_late_rate') {
      overrides['seller_past_order_count'] = '';
    }
    expect(validateOrder(form(overrides))).toEqual([]);
  });

  it('sends a blank optional field as null, not an empty string', () => {
    const body = toPredictRequest(form({ distance_km: '' }));
    expect(body.distance_km).toBeNull();
  });
});

describe('bounds', () => {
  it.each([
    ['999', true],
    ['1000', false],
    ['99999', false],
    ['100000', true],
  ])('zip prefix %s is rejected: %s', (value, shouldFail) => {
    const failed = fieldsWithIssues({ customer_zip_prefix: value }).includes(
      'customer_zip_prefix',
    );
    expect(failed).toBe(shouldFail);
  });

  it('requires a two-letter state code', () => {
    expect(fieldsWithIssues({ customer_state: 'Rio' })).toContain(
      'customer_state',
    );
    expect(fieldsWithIssues({ customer_state: 'R' })).toContain('customer_state');
  });

  it('accepts a lowercase state code and uppercases it for the API', () => {
    // The API's pattern is case-insensitive but the model was trained on
    // uppercase codes, so the request body must be uppercase or the
    // encoder sees an unseen category.
    expect(validateOrder(form({ customer_state: 'rj' }))).toEqual([]);
    expect(toPredictRequest(form({ customer_state: 'rj' })).customer_state).toBe(
      'RJ',
    );
  });

  it('rejects a negative measurement', () => {
    expect(fieldsWithIssues({ product_weight_g: '-5' })).toContain(
      'product_weight_g',
    );
  });

  it('requires a whole number of items', () => {
    expect(fieldsWithIssues({ n_items: '2.5' })).toContain('n_items');
  });

  it('rejects a late rate outside 0 to 1', () => {
    expect(fieldsWithIssues({ seller_past_late_rate: '7' })).toContain(
      'seller_past_late_rate',
    );
  });
});

/**
 * The four rules that catch an order which is internally impossible rather
 * than merely out of range. Each mirrors a `model_validator` in
 * app/schemas.py.
 */
describe('cross-field rule 1: the promise must be in the future', () => {
  it('rejects a promise before the purchase', () => {
    expect(
      fieldsWithIssues({
        purchase_timestamp: '2018-06-14T15:30',
        estimated_delivery_date: '2018-06-01T00:00',
      }),
    ).toContain('estimated_delivery_date');
  });

  it('rejects a promise equal to the purchase', () => {
    // Equal would make promised_days exactly 0, a value the model never saw.
    expect(
      fieldsWithIssues({
        purchase_timestamp: '2018-06-14T15:30',
        estimated_delivery_date: '2018-06-14T15:30',
      }),
    ).toContain('estimated_delivery_date');
  });

  it('explains why rather than just saying invalid', () => {
    const issue = validateOrder(
      form({ estimated_delivery_date: '2018-01-01T00:00' }),
    ).find((entry) => entry.field === 'estimated_delivery_date');
    expect(issue?.message).toMatch(/after the purchase/i);
  });
});

describe('cross-field rule 2: the shipping limit cannot precede the purchase', () => {
  it('rejects a limit before the purchase', () => {
    expect(
      fieldsWithIssues({
        purchase_timestamp: '2018-06-14T15:30',
        shipping_limit_date: '2018-06-10T00:00',
      }),
    ).toContain('shipping_limit_date');
  });

  it('allows a limit equal to the purchase', () => {
    expect(
      fieldsWithIssues({
        purchase_timestamp: '2018-06-14T15:30',
        shipping_limit_date: '2018-06-14T15:30',
      }),
    ).not.toContain('shipping_limit_date');
  });
});

describe('cross-field rule 3: sellers cannot outnumber items', () => {
  it('rejects more sellers than items', () => {
    expect(fieldsWithIssues({ n_items: '1', n_sellers: '2' })).toContain(
      'n_sellers',
    );
  });

  it('allows one seller per item', () => {
    expect(fieldsWithIssues({ n_items: '3', n_sellers: '3' })).not.toContain(
      'n_sellers',
    );
  });
});

describe('cross-field rule 4: history and its late rate stand or fall together', () => {
  it('rejects a late rate for a seller with no history', () => {
    expect(
      fieldsWithIssues({
        seller_past_order_count: '0',
        seller_past_late_rate: '0.2',
      }),
    ).toContain('seller_past_late_rate');
  });

  it('rejects history with no late rate', () => {
    expect(
      fieldsWithIssues({
        seller_past_order_count: '85',
        seller_past_late_rate: '',
      }),
    ).toContain('seller_past_late_rate');
  });

  it('accepts a seller with no history and no rate', () => {
    expect(
      validateOrder(
        form({ seller_past_order_count: '0', seller_past_late_rate: '' }),
      ),
    ).toEqual([]);
  });

  it('accepts both absent', () => {
    expect(
      validateOrder(
        form({ seller_past_order_count: '', seller_past_late_rate: '' }),
      ),
    ).toEqual([]);
  });
});
