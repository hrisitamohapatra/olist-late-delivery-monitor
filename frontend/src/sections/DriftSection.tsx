/**
 * Has the incoming data changed shape? From /monitoring/drift.
 *
 * Two things this panel works hard to get right.
 *
 * First, it shows the **score PSI** series next to the feature drift,
 * because score drift is the signal that needs no labels and therefore
 * arrives first. On the real replay it rose from 0.03 to 0.58 across three
 * months and corroborated a performance collapse that labels only confirmed
 * later.
 *
 * Second, it is explicit about the features whose drift is guaranteed by the
 * batching rather than caused by anything. `purchase_month` scores a PSI of
 * 12 to 14 in every batch simply because each batch is one month and the
 * reference spans fifteen. Those rows are shown, greyed and labelled, rather
 * than hidden - a reader can see the number and see why it is set aside.
 */

import { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

import { useDrift } from '../api/queries';
import { Panel } from '../components/Panel';
import { QueryState } from '../components/QueryState';
import { ChartTooltip } from '../components/ChartTooltip';
import { BandBadge, SyntheticBadge } from '../components/Badge';
import { ActionBadge } from '../components/Badge';
import { Stat, StatGrid } from '../components/Stat';
import { formatCount, formatNumber, formatPercent } from '../lib/format';
import type { DriftBatch, DriftReport, FeatureDriftRow } from '../api/types';

const BAND_COLOUR: Record<string, string> = {
  stable: '#3fb950',
  moderate: '#d29922',
  major: '#f85149',
};

export function DriftSection() {
  const drift = useDrift();

  return (
    <Panel
      id="drift"
      title="Data drift"
      note="Each month after the training cut-off, compared with the training window using the frozen model. A monitoring simulation, not a re-evaluation of the model."
    >
      <QueryState query={drift} what="drift">
        {(data) => <DriftBody data={data} />}
      </QueryState>
    </Panel>
  );
}

function DriftBody({ data }: { data: DriftReport }) {
  const measured = data.batches.filter(
    (batch): batch is DriftBatch & { summary: NonNullable<DriftBatch['summary']> } =>
      batch.status === 'measured' && batch.summary !== undefined,
  );

  const [selected, setSelected] = useState<string>(
    measured.at(-1)?.batch ?? '',
  );

  const series = measured.map((batch) => ({
    batch: batch.batch,
    maxPsi: batch.summary.max_psi,
    scorePsi: batch.score_drift?.psi ?? null,
    major: batch.summary.major,
    worst: batch.summary.worst_feature,
  }));

  const chosen = measured.find((batch) => batch.batch === selected);

  return (
    <>
      <StatGrid>
        <Stat
          label="Reference window"
          value={formatCount(data.reference_window.orders)}
          hint={data.reference_window.rule}
        />
        <Stat
          label="Replayed orders"
          value={formatCount(data.replay_window.orders)}
          hint={`${data.replay_window.start} to ${data.replay_window.end}, by ${data.replay_window.batching}`}
        />
        <Stat
          label="Watched features"
          value={data.method.watched_features.length}
          hint={`highest-importance features: ${data.method.watched_features.join(', ')}`}
        />
        <Stat
          label="PSI bands"
          value={`${data.method.psi_bands['moderate'] ?? ''}`}
          hint={data.method.psi_band_provenance}
        />
      </StatGrid>

      <h3>Drift over time</h3>
      <p className="chart-caption">
        Worst watchable feature PSI and the PSI of the model's own score
        distribution, by batch. The dashed line is the "major" band at 0.25.
        Score drift needs no labels, which makes it the earliest warning
        available.
      </p>
      <div className="chart">
        <ResponsiveContainer>
          <LineChart data={series} margin={{ top: 6, right: 12, bottom: 4, left: 4 }}>
            <CartesianGrid stroke="#2a333d" />
            <XAxis dataKey="batch" />
            <YAxis />
            <Tooltip content={<ChartTooltip />} />
            <ReferenceLine
              y={0.25}
              stroke="#f85149"
              strokeDasharray="4 4"
              label={{ value: 'major', fill: '#f85149', fontSize: 11 }}
            />
            <Line
              type="monotone"
              dataKey="maxPsi"
              name="Worst feature PSI"
              stroke="#4b9fd5"
              strokeWidth={2}
            />
            <Line
              type="monotone"
              dataKey="scorePsi"
              name="Score PSI"
              stroke="#a371f7"
              strokeWidth={2}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Batch</th>
              <th className="numeric">Orders</th>
              <th>Worst watchable feature</th>
              <th className="numeric">Max PSI</th>
              <th className="numeric">Major</th>
              <th className="numeric">Moderate</th>
              <th className="numeric">Score PSI</th>
              <th>Score band</th>
            </tr>
          </thead>
          <tbody>
            {measured.map((batch) => (
              <tr key={batch.batch}>
                <td>{batch.batch}</td>
                <td className="numeric">{formatCount(batch.orders)}</td>
                <td>{batch.summary.worst_feature ?? '-'}</td>
                <td className="numeric">{formatNumber(batch.summary.max_psi, 3)}</td>
                <td className="numeric">{batch.summary.major}</td>
                <td className="numeric">{batch.summary.moderate}</td>
                <td className="numeric">
                  {formatNumber(batch.score_drift?.psi ?? null, 3)}
                </td>
                <td>
                  {batch.score_drift ? (
                    <BandBadge band={batch.score_drift.band} />
                  ) : (
                    '-'
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h3>Per-feature drift</h3>
      <div className="button-row">
        <label htmlFor="drift-batch" style={{ color: 'var(--text-dim)', fontSize: '0.85rem' }}>
          Batch
        </label>
        <select
          id="drift-batch"
          value={selected}
          onChange={(event) => setSelected(event.target.value)}
          style={{ maxWidth: 160 }}
        >
          {measured.map((batch) => (
            <option key={batch.batch} value={batch.batch}>
              {batch.batch}
            </option>
          ))}
        </select>
      </div>

      {chosen?.features ? (
        <FeatureDriftView
          features={chosen.features}
          excluded={data.method.excluded_from_summary_by_construction}
          whyExcluded={data.method.why_excluded}
        />
      ) : (
        <p className="chart-caption">No per-feature detail for this batch.</p>
      )}

      <ShiftedBatchView data={data} />
    </>
  );
}

function FeatureDriftView({
  features,
  excluded,
  whyExcluded,
}: {
  features: FeatureDriftRow[];
  excluded: string[];
  whyExcluded: string;
}) {
  const watchable = features.filter((row) => !row.expected_by_construction);
  const setAside = features.filter((row) => row.expected_by_construction);

  const chartData = watchable.slice(0, 14).map((row) => ({
    feature: row.feature,
    psi: row.psi,
    band: row.band,
  }));

  return (
    <>
      <div className="chart chart-tall">
        <ResponsiveContainer>
          <BarChart
            data={chartData}
            layout="vertical"
            margin={{ top: 6, right: 16, bottom: 4, left: 150 }}
          >
            <CartesianGrid stroke="#2a333d" horizontal={false} />
            <XAxis type="number" />
            <YAxis type="category" dataKey="feature" width={145} />
            <Tooltip content={<ChartTooltip />} />
            <ReferenceLine x={0.1} stroke="#d29922" strokeDasharray="3 3" />
            <ReferenceLine x={0.25} stroke="#f85149" strokeDasharray="3 3" />
            <Bar dataKey="psi" name="PSI">
              {chartData.map((row) => (
                <Cell
                  key={row.feature}
                  fill={BAND_COLOUR[row.band] ?? '#4b9fd5'}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Feature</th>
              <th>Kind</th>
              <th className="numeric">PSI</th>
              <th>Band</th>
              <th className="numeric">KS</th>
              <th className="numeric">Ref mean</th>
              <th className="numeric">Now</th>
              <th className="numeric">Missing change</th>
            </tr>
          </thead>
          <tbody>
            {watchable.map((row) => (
              <tr key={row.feature}>
                <td>{row.feature}</td>
                <td>{row.kind}</td>
                <td className="numeric">{formatNumber(row.psi, 4)}</td>
                <td>
                  <BandBadge band={row.band} />
                </td>
                <td className={row.ks_statistic === null ? 'absent' : 'numeric'}>
                  {row.ks_statistic === null
                    ? 'not applicable'
                    : `${formatNumber(row.ks_statistic, 3)}${
                        row.ks_significant ? ' *' : ''
                      }`}
                </td>
                <td className={row.reference_mean === null ? 'absent' : 'numeric'}>
                  {row.reference_mean === null ? '-' : formatNumber(row.reference_mean, 2)}
                </td>
                <td className={row.current_mean === null ? 'absent' : 'numeric'}>
                  {row.current_mean === null ? '-' : formatNumber(row.current_mean, 2)}
                </td>
                <td className="numeric">{formatPercent(row.missing_pct_change)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="chart-caption">
        KS is marked "not applicable" for categorical features rather than
        shown as zero: it is a test on a continuous distribution. An asterisk
        marks a statistically significant KS result.
      </p>

      {setAside.length === 0 ? null : (
        <>
          <h3>Set aside: drift guaranteed by the batching</h3>
          <p className="chart-caption">{whyExcluded}</p>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Feature</th>
                  <th className="numeric">PSI</th>
                  <th>Why it is excluded</th>
                </tr>
              </thead>
              <tbody>
                {setAside.map((row) => (
                  <tr key={row.feature}>
                    <td className="absent">{row.feature}</td>
                    <td className="numeric">{formatNumber(row.psi, 2)}</td>
                    <td className="absent">
                      {excluded.includes(row.feature)
                        ? 'measures the calendar, not the world'
                        : 'flagged by the generator'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  );
}

function ShiftedBatchView({ data }: { data: DriftReport }) {
  const shifted = data.shifted_synthetic_batch;
  if (shifted.status !== 'measured' || !shifted.summary) return null;

  return (
    <>
      <h3>
        Does the detector actually fire?{' '}
        <SyntheticBadge />
      </h3>
      <p className="chart-caption">{shifted.why_it_exists}</p>

      <StatGrid>
        <Stat
          label="Detector fired"
          value={shifted.detector_fired ? 'yes' : 'no'}
          hint={`${shifted.summary.major} watchable features in the major band`}
        />
        <Stat
          label="Max PSI"
          value={formatNumber(shifted.summary.max_psi, 3)}
          hint={`worst: ${shifted.summary.worst_feature ?? '-'}`}
        />
        <Stat
          label="Score PSI"
          value={formatNumber(shifted.score_drift?.psi ?? null, 3)}
          hint={`mean score moved by ${formatNumber(
            shifted.score_drift?.mean_score_change ?? null,
            4,
          )}`}
        />
        <Stat
          label="Verdict"
          value={
            shifted.decision ? (
              <ActionBadge action={shifted.decision.action} />
            ) : (
              '-'
            )
          }
          hint="no target is invented for this batch, so only the label-free rules apply"
        />
      </StatGrid>

      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Feature</th>
              <th>What was changed</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(shifted.what_was_changed ?? {}).map(
              ([feature, change]) => (
                <tr key={feature}>
                  <td>{feature}</td>
                  <td style={{ whiteSpace: 'normal' }}>{change}</td>
                </tr>
              ),
            )}
          </tbody>
        </table>
      </div>
      <p className="chart-caption">
        Built from {formatCount(shifted.orders ?? null)} orders of{' '}
        {shifted.built_from_batch}. This is invented data, marked as such
        wherever it appears.
      </p>
    </>
  );
}
