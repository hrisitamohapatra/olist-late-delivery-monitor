/**
 * Score one order, and show why.
 *
 * Three things worth noticing in the design.
 *
 * **There is no identifier field, because there is nowhere to put one.** The
 * API's request schema defines none and forbids extra fields, so this form
 * physically cannot send an order_id or a customer_id. The privacy rule is
 * enforced by the shape of the contract, not by remembering to leave a box
 * empty.
 *
 * **Three fields are optional on purpose.** `distance_km` and the two
 * seller-history fields are blank by default because the API cannot compute
 * them - it holds no zip-to-coordinates table (committing one would mean
 * redistributing zip-level Olist records) and no point-in-time seller store.
 * Left blank, the model imputes them. That is a prediction made with less
 * information, which is better than one made with invented information.
 *
 * **The reasons are ranked by absolute contribution.** A strong reason an
 * order will arrive *on time* is as informative as a strong reason it will
 * be late, and showing only risk-increasing factors would make a safe order
 * look alarming.
 */

import { useState } from 'react';

import { usePredict } from '../api/queries';
import { Caveat, Panel } from '../components/Panel';
import { formatNumber, formatProportionAsPercent } from '../lib/format';
import {
  EXAMPLE_ORDER,
  OPTIONAL_FIELDS,
  toPredictRequest,
  validateOrder,
} from '../lib/validateOrder';
import type { FieldIssue, OrderForm } from '../lib/validateOrder';
import type { PredictRequest } from '../api/types';

interface FieldSpec {
  name: keyof PredictRequest;
  label: string;
  type: 'number' | 'text' | 'datetime-local';
  step?: string;
  hint?: string;
}

const FIELDS: FieldSpec[] = [
  { name: 'customer_zip_prefix', label: 'Customer zip prefix', type: 'number' },
  { name: 'customer_state', label: 'Customer state', type: 'text', hint: 'e.g. RJ' },
  { name: 'seller_zip_prefix', label: 'Seller zip prefix', type: 'number' },
  { name: 'seller_state', label: 'Seller state', type: 'text', hint: 'e.g. SP' },
  {
    name: 'distance_km',
    label: 'Distance (km)',
    type: 'number',
    step: 'any',
    hint: 'optional - imputed if blank',
  },
  { name: 'product_category', label: 'Product category', type: 'text' },
  { name: 'product_weight_g', label: 'Weight (g)', type: 'number', step: 'any' },
  { name: 'product_length_cm', label: 'Length (cm)', type: 'number', step: 'any' },
  { name: 'product_height_cm', label: 'Height (cm)', type: 'number', step: 'any' },
  { name: 'product_width_cm', label: 'Width (cm)', type: 'number', step: 'any' },
  { name: 'n_items', label: 'Items', type: 'number' },
  { name: 'n_sellers', label: 'Sellers', type: 'number' },
  { name: 'price_total', label: 'Price total', type: 'number', step: 'any' },
  { name: 'freight_total', label: 'Freight total', type: 'number', step: 'any' },
  { name: 'purchase_timestamp', label: 'Purchased at', type: 'datetime-local' },
  {
    name: 'estimated_delivery_date',
    label: 'Promised delivery',
    type: 'datetime-local',
  },
  { name: 'shipping_limit_date', label: 'Shipping limit', type: 'datetime-local' },
  {
    name: 'seller_past_order_count',
    label: 'Seller past orders',
    type: 'number',
    hint: 'optional',
  },
  {
    name: 'seller_past_late_rate',
    label: 'Seller past late rate',
    type: 'number',
    step: 'any',
    hint: 'optional - a proportion, 0 to 1',
  },
];

const BLANK_FORM: OrderForm = Object.fromEntries(
  FIELDS.map((field) => [field.name, '']),
) as OrderForm;

/**
 * Show a feature's value readably.
 *
 * The API sends these as strings, because a feature value can be a number, a
 * category or missing, and `str()` is the one representation that covers all
 * three. The cost is that a derived float arrives in full: `promised_days`
 * came back as "20.354166666666668", which is true and unreadable.
 *
 * Trimmed to three decimals when the string is numeric, left exactly as sent
 * when it is not - so a category code is never mangled by a number
 * formatter.
 */
export function readableValue(value: string | null): string {
  if (value === null) return 'missing';
  const asNumber = Number(value);
  if (value.trim() === '' || !Number.isFinite(asNumber)) return value;
  return Number.isInteger(asNumber) ? String(asNumber) : asNumber.toFixed(3);
}

export function PredictSection() {
  const [form, setForm] = useState<OrderForm>(EXAMPLE_ORDER);
  const [issues, setIssues] = useState<FieldIssue[]>([]);
  const predict = usePredict();

  const issueFor = (name: keyof PredictRequest): string | undefined => {
    const serverIssue = predict.error?.fieldErrors.find(
      (entry) => entry.field === name,
    );
    const localIssue = issues.find((entry) => entry.field === name);
    return localIssue?.message ?? serverIssue?.message;
  };

  const submit = (event: React.FormEvent) => {
    event.preventDefault();
    const found = validateOrder(form);
    setIssues(found);
    if (found.length > 0) return;
    predict.mutate(toPredictRequest(form));
  };

  const result = predict.data;

  return (
    <Panel
      id="predict"
      title="Score an order"
      note="One order, as it would be known at the moment of purchase. The API validates everything sent here; the checks in the browser only save a round trip."
    >
      <form onSubmit={submit} noValidate>
        <div className="form-grid">
          {FIELDS.map((field) => {
            const error = issueFor(field.name);
            return (
              <div className="field" key={field.name}>
                <label htmlFor={field.name}>
                  {field.label}
                  {OPTIONAL_FIELDS.includes(field.name) ? (
                    <span style={{ color: 'var(--text-faint)' }}> (optional)</span>
                  ) : null}
                </label>
                <input
                  id={field.name}
                  name={field.name}
                  type={field.type}
                  {...(field.step === undefined ? {} : { step: field.step })}
                  value={form[field.name]}
                  aria-invalid={error === undefined ? undefined : true}
                  onChange={(event) =>
                    setForm((previous) => ({
                      ...previous,
                      [field.name]: event.target.value,
                    }))
                  }
                />
                {field.hint === undefined ? null : (
                  <div className="field-hint">{field.hint}</div>
                )}
                {error === undefined ? null : (
                  <div className="field-error" role="alert">
                    {error}
                  </div>
                )}
              </div>
            );
          })}
        </div>

        <div className="button-row">
          <button type="submit" disabled={predict.isPending}>
            {predict.isPending ? 'Scoring...' : 'Score this order'}
          </button>
          <button
            type="button"
            className="secondary"
            onClick={() => {
              setForm(EXAMPLE_ORDER);
              setIssues([]);
              predict.reset();
            }}
          >
            Reset to example
          </button>
          <button
            type="button"
            className="secondary"
            onClick={() => {
              setForm(BLANK_FORM);
              setIssues([]);
              predict.reset();
            }}
          >
            Clear
          </button>
        </div>
      </form>

      {issues.length === 0 ? null : (
        <div className="state state-error" role="alert" style={{ marginTop: 14 }}>
          <h4>
            {issues.length} field{issues.length === 1 ? '' : 's'} need attention
          </h4>
          <p>Nothing was sent to the API.</p>
        </div>
      )}

      {predict.error && predict.error.fieldErrors.length === 0 ? (
        <div className="state state-error" role="alert" style={{ marginTop: 14 }}>
          <h4>
            {predict.error.status === 0
              ? 'Cannot reach the API'
              : `The API rejected this (HTTP ${predict.error.status})`}
          </h4>
          <p>{predict.error.message}</p>
        </div>
      ) : null}

      {result === undefined ? null : (
        <>
          <h3>Result</h3>
          <div className="stat-grid">
            <div className="stat">
              <div className="stat-label">Probability of being late</div>
              <div className="stat-value">
                {formatProportionAsPercent(result.late_probability)}
              </div>
              <div className="stat-hint">
                calibrated probability, not a score
              </div>
            </div>
            <div className="stat">
              <div className="stat-label">Flagged?</div>
              <div className="stat-value">{result.flagged ? 'yes' : 'no'}</div>
              <div className="stat-hint">
                at the stored threshold of {formatNumber(result.threshold, 4)}
              </div>
            </div>
          </div>

          <h3>Why</h3>
          <p className="chart-caption">
            Exact SHAP contributions in log-odds, largest absolute effect
            first. A strong reason the order will arrive on time is as
            informative as a strong reason it will be late.
          </p>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Value</th>
                  <th className="numeric">Contribution</th>
                  <th>Direction</th>
                </tr>
              </thead>
              <tbody>
                {result.top_reasons.map((reason) => (
                  <tr key={reason.feature}>
                    <td>{reason.feature}</td>
                    <td className={reason.value === null ? 'absent' : ''}>
                      {readableValue(reason.value)}
                    </td>
                    <td className="numeric">
                      {formatNumber(reason.contribution, 4)}
                    </td>
                    <td
                      style={{
                        color:
                          reason.contribution > 0
                            ? 'var(--major)'
                            : 'var(--stable)',
                      }}
                    >
                      {reason.direction}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <Caveat title="The API attaches these to every prediction">
            <ul>
              {result.caveats.map((caveat) => (
                <li key={caveat}>{caveat}</li>
              ))}
            </ul>
          </Caveat>
        </>
      )}
    </Panel>
  );
}
