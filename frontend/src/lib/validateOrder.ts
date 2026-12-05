/**
 * Client-side checks on the predict form.
 *
 * ### What this is, and what it is not
 *
 * This is a **convenience**, not a guarantee. The API is the only authority
 * on whether an order is valid: `app/schemas.py` forbids unknown fields,
 * bounds every number and runs four cross-field validators, and it does so
 * whatever a browser sends. Nothing here is a security measure, and removing
 * it would change no outcome - only the speed of the feedback.
 *
 * It exists because a round trip to be told "promised delivery is before
 * purchase" is a worse experience than being told immediately, and because
 * the four cross-field rules are the ones a person actually trips over.
 *
 * The rules below mirror the Pydantic validators deliberately and are
 * therefore a duplication, with the usual risk that the two drift apart.
 * `validateOrder.test.ts` pins each one against the API's own wording, so a
 * change on the Python side shows up as a failing test rather than as a form
 * that accepts something the server will reject.
 */

import type { PredictRequest } from '../api/types';

/** Raw form state: every field a string, as an input element gives it. */
export type OrderForm = Record<keyof PredictRequest, string>;

export interface FieldIssue {
  field: keyof PredictRequest | 'form';
  message: string;
}

const ZIP_MIN = 1000;
const ZIP_MAX = 99_999;
const STATE_PATTERN = /^[A-Za-z]{2}$/;

/** Fields that may be left blank, because the API imputes them. */
export const OPTIONAL_FIELDS: readonly (keyof PredictRequest)[] = [
  'distance_km',
  'seller_past_order_count',
  'seller_past_late_rate',
];

function isBlank(value: string | undefined): boolean {
  return value === undefined || value.trim() === '';
}

function toNumber(value: string | undefined): number | null {
  if (isBlank(value)) return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function toDate(value: string | undefined): Date | null {
  if (isBlank(value)) return null;
  const parsed = new Date(value as string);
  return Number.isNaN(parsed.getTime()) ? null : parsed;
}

/**
 * Check a form and return every problem found, not just the first.
 *
 * All issues at once, because fixing one field and resubmitting to discover
 * the next is the behaviour that makes forms hateful. The API does the same:
 * its 422 lists every failing field.
 */
export function validateOrder(form: OrderForm): FieldIssue[] {
  const issues: FieldIssue[] = [];
  const add = (field: FieldIssue['field'], message: string) =>
    issues.push({ field, message });

  // --- required fields are present and parse ---------------------------
  const requiredNumbers: (keyof PredictRequest)[] = [
    'customer_zip_prefix',
    'seller_zip_prefix',
    'product_weight_g',
    'product_length_cm',
    'product_height_cm',
    'product_width_cm',
    'n_items',
    'n_sellers',
    'price_total',
    'freight_total',
  ];

  for (const field of requiredNumbers) {
    if (isBlank(form[field])) {
      add(field, 'Required.');
    } else if (toNumber(form[field]) === null) {
      add(field, 'Must be a number.');
    }
  }

  for (const field of ['customer_state', 'seller_state'] as const) {
    const value = form[field];
    if (isBlank(value)) add(field, 'Required.');
    else if (!STATE_PATTERN.test(value.trim()))
      add(field, 'Two letters, e.g. SP.');
  }

  if (isBlank(form.product_category)) add('product_category', 'Required.');

  // --- bounds -----------------------------------------------------------
  for (const field of ['customer_zip_prefix', 'seller_zip_prefix'] as const) {
    const value = toNumber(form[field]);
    if (value !== null && (value < ZIP_MIN || value > ZIP_MAX)) {
      add(field, `Between ${ZIP_MIN} and ${ZIP_MAX}.`);
    }
  }

  for (const field of [
    'product_weight_g',
    'product_length_cm',
    'product_height_cm',
    'product_width_cm',
    'price_total',
    'freight_total',
  ] as const) {
    const value = toNumber(form[field]);
    if (value !== null && value < 0) add(field, 'Cannot be negative.');
  }

  for (const field of ['n_items', 'n_sellers'] as const) {
    const value = toNumber(form[field]);
    if (value !== null && value < 1) add(field, 'Must be at least 1.');
    if (value !== null && !Number.isInteger(value))
      add(field, 'Must be a whole number.');
  }

  const distance = toNumber(form.distance_km);
  if (distance !== null && distance < 0) add('distance_km', 'Cannot be negative.');

  const lateRate = toNumber(form.seller_past_late_rate);
  if (lateRate !== null && (lateRate < 0 || lateRate > 1))
    add('seller_past_late_rate', 'A proportion between 0 and 1.');

  const historyCount = toNumber(form.seller_past_order_count);
  if (historyCount !== null && historyCount < 0)
    add('seller_past_order_count', 'Cannot be negative.');

  // --- the four cross-field rules, mirroring app/schemas.py -------------
  const purchase = toDate(form.purchase_timestamp);
  const promised = toDate(form.estimated_delivery_date);
  const shippingLimit = toDate(form.shipping_limit_date);

  if (purchase === null) add('purchase_timestamp', 'Required, as a date and time.');
  if (promised === null)
    add('estimated_delivery_date', 'Required, as a date and time.');
  if (shippingLimit === null)
    add('shipping_limit_date', 'Required, as a date and time.');

  // 1. A promise in the past is a data error, and would make promised_days
  //    negative - a value the model never saw in training.
  if (purchase !== null && promised !== null && promised <= purchase) {
    add(
      'estimated_delivery_date',
      'Must be after the purchase. A promise in the past is a data error.',
    );
  }

  // 2. The seller cannot be required to ship before the order exists.
  if (purchase !== null && shippingLimit !== null && shippingLimit < purchase) {
    add('shipping_limit_date', 'Cannot be before the purchase.');
  }

  // 3. Each seller contributes at least one item.
  const items = toNumber(form.n_items);
  const sellers = toNumber(form.n_sellers);
  if (items !== null && sellers !== null && sellers > items) {
    add('n_sellers', 'Cannot exceed the number of items.');
  }

  // 4. History and its late rate stand or fall together. A seller with no
  //    past orders has no late rate, and one with past orders must have one.
  if (historyCount === 0 && lateRate !== null) {
    add(
      'seller_past_late_rate',
      'A seller with no past orders cannot have a late rate.',
    );
  }
  if (historyCount !== null && historyCount > 0 && lateRate === null) {
    add(
      'seller_past_late_rate',
      'A seller with past orders needs a late rate.',
    );
  }

  return issues;
}

/**
 * Turn a validated form into the JSON body the API expects.
 *
 * Blank optional fields become `null` rather than being omitted or sent as
 * empty strings: `null` is what the API's schema declares, and an empty
 * string would be rejected by it as the wrong type.
 */
export function toPredictRequest(form: OrderForm): PredictRequest {
  const number = (value: string): number => Number(value);
  const optional = (value: string): number | null =>
    isBlank(value) ? null : Number(value);

  return {
    customer_zip_prefix: number(form.customer_zip_prefix),
    customer_state: form.customer_state.trim().toUpperCase(),
    seller_zip_prefix: number(form.seller_zip_prefix),
    seller_state: form.seller_state.trim().toUpperCase(),
    distance_km: optional(form.distance_km),
    product_category: form.product_category.trim(),
    product_weight_g: number(form.product_weight_g),
    product_length_cm: number(form.product_length_cm),
    product_height_cm: number(form.product_height_cm),
    product_width_cm: number(form.product_width_cm),
    n_items: number(form.n_items),
    n_sellers: number(form.n_sellers),
    price_total: number(form.price_total),
    freight_total: number(form.freight_total),
    purchase_timestamp: form.purchase_timestamp,
    estimated_delivery_date: form.estimated_delivery_date,
    shipping_limit_date: form.shipping_limit_date,
    seller_past_order_count: optional(form.seller_past_order_count),
    seller_past_late_rate: optional(form.seller_past_late_rate),
  };
}

/** The example order from the API's own OpenAPI schema, as form strings. */
export const EXAMPLE_ORDER: OrderForm = {
  customer_zip_prefix: '22790',
  customer_state: 'RJ',
  seller_zip_prefix: '14940',
  seller_state: 'SP',
  distance_km: '357',
  product_category: 'bed_bath_table',
  product_weight_g: '1800',
  product_length_cm: '40',
  product_height_cm: '20',
  product_width_cm: '30',
  n_items: '2',
  n_sellers: '1',
  price_total: '149.9',
  freight_total: '27.5',
  purchase_timestamp: '2018-06-14T15:30',
  estimated_delivery_date: '2018-07-05T00:00',
  shipping_limit_date: '2018-06-20T15:30',
  seller_past_order_count: '85',
  seller_past_late_rate: '0.07',
};
