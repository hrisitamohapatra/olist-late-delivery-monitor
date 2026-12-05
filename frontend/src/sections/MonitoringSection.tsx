/**
 * How the model actually performed, and what to do about it.
 * From /monitoring/performance.
 *
 * The panel is built around the one thing this project insists on about
 * monitoring: **labels arrive late, and the ones that arrive first are the
 * fast deliveries.** So every batch appears twice - "in hindsight" with every
 * label, and "on duty" with only the labels that had arrived by a realistic
 * cut-off - and the gap between them is shown as a number rather than
 * described in a footnote.
 *
 * Ranking and calibration are plotted separately on purpose. The model's
 * known failure is that its ranking held while its calibration broke; a
 * single accuracy line would have hidden exactly that.
 */

import { useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

import { usePerformance } from '../api/queries';
import { Caveat, Panel } from '../components/Panel';
import { QueryState } from '../components/QueryState';
import { ChartTooltip } from '../components/ChartTooltip';
import { ActionBadge } from '../components/Badge';
import { Stat, StatGrid } from '../components/Stat';
import {
  formatCount,
  formatLift,
  formatNumber,
  formatPercent,
  formatSigned,
} from '../lib/format';
import type {
  MetricBlock,
  PerformanceBatch,
  PerformanceReport,
} from '../api/types';

type View = 'complete' | 'as_of';

export function MonitoringSection() {
  const performance = usePerformance();

  return (
    <Panel
      id="monitoring"
      title="Rolling performance and verdicts"
      note="The frozen model replayed over the months after training. Nothing was refitted at any point."
    >
      <QueryState query={performance} what="performance">
        {(data) => <MonitoringBody data={data} />}
      </QueryState>
    </Panel>
  );
}

function MonitoringBody({ data }: { data: PerformanceReport }) {
  const [view, setView] = useState<View>('complete');
  const timing = data.label_delay.timing_over_replay_window;
  const summary = data.summary;

  const series = data.batches.map((batch) => {
    const block: MetricBlock = view === 'complete' ? batch.complete : batch.as_of;
    return {
      batch: batch.batch,
      lift: block.lift,
      ece: block.ece,
      prevalence: block.prevalence_pct,
      predicted: block.mean_predicted_pct,
      coverage: batch.as_of.label_coverage_pct,
    };
  });

  return (
    <>
      <StatGrid>
        <Stat
          label="Batches"
          value={summary.batches}
          hint={`${summary.batches_with_metrics} with a usable metric`}
        />
        <Stat
          label="Mean lift"
          value={formatLift(summary.mean_lift ?? null)}
          hint={`training mean was ${formatNumber(
            data.trigger_rules.training_mean_lift,
            3,
          )}`}
        />
        <Stat
          label="Worst batch"
          value={formatLift(summary.min_lift ?? null)}
          hint={`in ${summary.min_lift_batch ?? '-'}`}
        />
        <Stat
          label="Worst calibration"
          value={`${formatNumber(summary.worst_calibration_ratio ?? null, 2)}x`}
          hint={`predicted over observed, in ${
            summary.worst_calibration_batch ?? '-'
          }`}
        />
        <Stat
          label="Median label delay"
          value={`${formatNumber(timing.median_days ?? null, 1)} days`}
          hint={`${formatNumber(
            timing.pct_labelled_within_30_days ?? null,
            1,
          )}% of outcomes known within 30 days`}
        />
        <Stat
          label="Refitted during replay"
          value={data.model.refitted_during_replay ? 'yes' : 'no'}
          hint="the same frozen artifact scored every batch"
        />
      </StatGrid>

      <Caveat title="Why each batch is reported twice">
        <p style={{ margin: '6px 0 0' }}>{data.label_delay.why_it_matters}</p>
        <p style={{ margin: '8px 0 0' }}>
          In this replay the bias turned out to be small - Olist delivers fast
          enough that label coverage reached{' '}
          {formatPercent(
            Math.min(...data.batches.map((b) => b.as_of.label_coverage_pct)),
          )}{' '}
          or better in every batch, and the on-duty and hindsight verdicts
          agree everywhere. The machinery is still correct, and it would matter
          in a business with slower fulfilment, but it changed no decision
          here.
        </p>
      </Caveat>

      <div className="button-row">
        <button
          type="button"
          className={view === 'complete' ? '' : 'secondary'}
          onClick={() => setView('complete')}
        >
          In hindsight
        </button>
        <button
          type="button"
          className={view === 'as_of' ? '' : 'secondary'}
          onClick={() => setView('as_of')}
        >
          On duty ({data.label_delay.lag_days_for_as_of_view} days later)
        </button>
      </div>

      <h3>Ranking: lift over the no-skill floor</h3>
      <p className="chart-caption">
        A lift of 1.0 is no skill at all. The dashed line is the retrain floor
        used by the trigger rules, set below every lift measured during
        development.
      </p>
      <div className="chart">
        <ResponsiveContainer>
          <LineChart data={series} margin={{ top: 6, right: 12, bottom: 4, left: 4 }}>
            <CartesianGrid stroke="#2a333d" />
            <XAxis dataKey="batch" />
            <YAxis domain={[0, 'auto']} />
            <Tooltip content={<ChartTooltip format={(v) => `${v.toFixed(3)}x`} />} />
            <ReferenceLine
              y={1.4}
              stroke="#f85149"
              strokeDasharray="4 4"
              label={{ value: 'retrain floor', fill: '#f85149', fontSize: 11 }}
            />
            <ReferenceLine y={1} stroke="#6d7a87" strokeDasharray="2 4" />
            <Line
              type="monotone"
              dataKey="lift"
              name="Lift"
              stroke="#4b9fd5"
              strokeWidth={2}
              connectNulls={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <h3>Calibration: predicted against observed</h3>
      <p className="chart-caption">
        The two lines should sit on top of each other. They do not: the model
        predicts far more late delivery than occurs, in every month.
      </p>
      <div className="chart">
        <ResponsiveContainer>
          <LineChart data={series} margin={{ top: 6, right: 12, bottom: 4, left: 4 }}>
            <CartesianGrid stroke="#2a333d" />
            <XAxis dataKey="batch" />
            <YAxis unit="%" />
            <Tooltip content={<ChartTooltip format={(v) => `${v.toFixed(2)}%`} />} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Line
              type="monotone"
              dataKey="predicted"
              name="Mean predicted"
              stroke="#d29922"
              strokeWidth={2}
              connectNulls={false}
            />
            <Line
              type="monotone"
              dataKey="prevalence"
              name="Observed late rate"
              stroke="#3fb950"
              strokeWidth={2}
              connectNulls={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <h3>Every batch, both views</h3>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Batch</th>
              <th className="numeric">Orders</th>
              <th className="numeric">Late</th>
              <th className="numeric">Late rate</th>
              <th className="numeric">Predicted</th>
              <th className="numeric">Lift</th>
              <th className="numeric">ECE</th>
              <th className="numeric">Coverage</th>
              <th className="numeric">Bias</th>
              <th>On duty</th>
              <th>Hindsight</th>
            </tr>
          </thead>
          <tbody>
            {data.batches.map((batch) => (
              <BatchRow key={batch.batch} batch={batch} />
            ))}
          </tbody>
        </table>
      </div>
      <p className="chart-caption">
        "Coverage" is the share of this batch's labels that had arrived by{' '}
        {data.label_delay.lag_days_for_as_of_view} days after it closed.
        "Bias" is how far the late rate among those early labels sits below the
        batch's true rate, in percentage points - negative means the on-duty
        view flattered the model.
      </p>

      <h3>Verdicts</h3>
      {data.batches.map((batch) => (
        <VerdictCard key={batch.batch} batch={batch} />
      ))}

      <h3>The rules, and what they watch</h3>
      <p className="chart-caption">{data.trigger_rules.how_to_read}</p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Rule</th>
              <th>Action</th>
              <th>Needs labels</th>
              <th>Bound</th>
            </tr>
          </thead>
          <tbody>
            {data.trigger_rules.rules.map((rule) => (
              <tr key={rule.name}>
                <td>{rule.name}</td>
                <td>
                  <ActionBadge action={rule.action} />
                </td>
                <td>{rule.needs_labels ? 'yes' : 'no'}</td>
                <td style={{ whiteSpace: 'normal' }}>{rule.bound}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h3>Limitation</h3>
      <p className="chart-caption">{data.label_delay.limitation}</p>
    </>
  );
}

function BatchRow({ batch }: { batch: PerformanceBatch }) {
  const complete = batch.complete;
  const asOf = batch.as_of;

  return (
    <tr>
      <td>{batch.batch}</td>
      <td className="numeric">{formatCount(complete.orders)}</td>
      <td className="numeric">{formatCount(complete.late_orders)}</td>
      <td className="numeric">{formatPercent(complete.prevalence_pct)}</td>
      <td className="numeric">{formatPercent(complete.mean_predicted_pct)}</td>
      <td className={complete.lift === null ? 'absent' : 'numeric'}>
        {complete.lift === null ? 'withheld' : formatLift(complete.lift)}
      </td>
      <td className={complete.ece === null ? 'absent' : 'numeric'}>
        {complete.ece === null ? 'withheld' : formatNumber(complete.ece, 4)}
      </td>
      <td className="numeric">{formatPercent(asOf.label_coverage_pct, 1)}</td>
      <td className="numeric">{formatSigned(asOf.prevalence_bias_pp)}</td>
      <td>
        <ActionBadge action={batch.triggers_on_duty.decision.action} />
      </td>
      <td>
        <ActionBadge action={batch.triggers_in_hindsight.decision.action} />
      </td>
    </tr>
  );
}

function VerdictCard({ batch }: { batch: PerformanceBatch }) {
  const onDuty = batch.triggers_on_duty;
  const hindsight = batch.triggers_in_hindsight;
  const disagree = onDuty.decision.action !== hindsight.decision.action;

  return (
    <div className="verdict">
      <div className="verdict-head">
        <strong>{batch.batch}</strong>
        <ActionBadge action={onDuty.decision.action} />
        {disagree ? (
          <span style={{ fontSize: '0.8rem', color: 'var(--moderate)' }}>
            on duty disagreed with hindsight (
            {hindsight.decision.action})
          </span>
        ) : null}
      </div>
      <p>{onDuty.decision.reason}</p>

      <div className="rule-list">
        {onDuty.rules.map((rule) => (
          <span
            key={rule.name}
            className={`rule-chip${rule.fired ? ' fired' : ''}${
              rule.evaluated ? '' : ' skipped'
            }`}
            title={rule.detail}
          >
            {rule.name}
            {rule.evaluated ? '' : ' (skipped)'}
          </span>
        ))}
      </div>

      {batch.warnings.length === 0 ? null : (
        <p style={{ marginTop: 8, color: 'var(--moderate)' }}>
          {batch.warnings.join('; ')}
        </p>
      )}
    </div>
  );
}
