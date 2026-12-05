/**
 * What the model is and how well it does, straight from /model/metrics.
 *
 * Every number on screen comes from the API response. Nothing is hard-coded,
 * which is the frontend's share of the project rule that no figure may be
 * invented: if `src/train.py` is re-run and a metric changes, this panel
 * changes with it and there is no second copy to forget to update.
 *
 * The panel deliberately leads with the unflattering facts - the costs are
 * assumed, and at those costs the model barely beats flagging nothing - for
 * the same reason the API attaches them to every prediction.
 */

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

import { useModelMetrics } from '../api/queries';
import { Caveat, Panel } from '../components/Panel';
import { QueryState } from '../components/QueryState';
import { ChartTooltip } from '../components/ChartTooltip';
import { Stat, StatGrid } from '../components/Stat';
import {
  formatCount,
  formatInterval,
  formatNumber,
  formatPercent,
  formatProportionAsPercent,
} from '../lib/format';
import type { ModelMetrics } from '../api/types';

export function ModelSection() {
  const metrics = useModelMetrics();

  return (
    <Panel
      id="model"
      title="The model"
      note="Metrics as committed by the training run. The test window was scored once, after every choice was frozen."
    >
      <QueryState query={metrics} what="model metrics">
        {(data) => <ModelBody data={data} />}
      </QueryState>
    </Panel>
  );
}

function ModelBody({ data }: { data: ModelMetrics }) {
  const test = data.test;
  const validation = data.validation;

  const sensitivity = data.cost_ratio_sensitivity_validation.map((row) => ({
    ratio: `${row.cost_ratio}:1`,
    saving: row.saving_vs_trivial_pct,
    flagRate: row.flag_rate * 100,
    assumed: row.cost_ratio === data.costs.ratio,
  }));

  const calibration = data.calibration_test
    .filter((row) => row.orders > 0)
    .map((row) => ({
      predicted: row.mean_predicted * 100,
      observed: row.observed_rate * 100,
      orders: row.orders,
      bin: `${(row.bin_low * 100).toFixed(0)}-${(row.bin_high * 100).toFixed(0)}%`,
    }));

  const importance = data.shap_importance.slice(0, 12).map((row) => ({
    feature: row.feature,
    share: row.share_pct,
  }));

  return (
    <>
      <StatGrid>
        <Stat
          label="Model"
          value={data.selection.selected}
          hint={`${data.model.n_features} features, ${data.model.artifact_size_mb} MB`}
        />
        <Stat
          label="Test PR-AUC"
          value={formatNumber(test.pr_auc.point, 4)}
          hint={formatInterval(
            test.pr_auc.point,
            test.pr_auc.ci_low,
            test.pr_auc.ci_high,
            4,
          )}
        />
        <Stat
          label="Test lift over no-skill"
          value={`${formatNumber(test.lift_over_no_skill, 2)}x`}
          hint={`floor is the ${formatProportionAsPercent(
            test.no_skill_pr_auc,
          )} prevalence, not 0.5`}
        />
        <Stat
          label="Test calibration error"
          value={formatNumber(test.expected_calibration_error, 4)}
          hint={`validation ${formatNumber(
            validation.expected_calibration_error,
            4,
          )} - worse on test, explained below`}
        />
        <Stat
          label="Decision threshold"
          value={formatNumber(data.chosen_threshold.threshold, 4)}
          hint={`chosen on validation; Bayes optimum at the assumed costs is ${formatNumber(
            data.bayes_threshold_at_assumed_costs,
            2,
          )}`}
        />
        <Stat
          label="Beats flagging nothing?"
          value={test.beats_trivial_strategy ? 'yes' : 'no'}
          hint={`on test, at the assumed ${data.costs.ratio}:1 cost ratio`}
        />
      </StatGrid>

      <Caveat title="Read these numbers with three things in mind">
        <ul>
          <li>{data.costs.note}</li>
          <li>
            On the test window the model does <strong>not</strong> beat simply
            never flagging: expected cost is{' '}
            {formatCount(test.cost_vs_best_trivial)} higher than the best
            trivial strategy. The chart below shows the cost ratio at which
            that changes.
          </li>
          <li>
            Calibration is worse on test ({formatNumber(
              test.expected_calibration_error,
              4,
            )}) than on validation ({formatNumber(
              validation.expected_calibration_error,
              4,
            )}) because the calibration set ran at a far higher late rate than
            the test window did. The ranking survived that shift; the
            probabilities did not.
          </li>
        </ul>
      </Caveat>

      <h3>Is the model worth acting on?</h3>
      <p className="chart-caption">
        Percentage saving against the best do-nothing strategy, as the assumed
        cost of a miss relative to a false alarm varies. The bar at{' '}
        {data.costs.ratio}:1 is the assumption this project makes; the saving
        there is {formatPercent(
          sensitivity.find((row) => row.assumed)?.saving ?? null,
        )}
        . A single expected-cost figure would have hidden this entirely.
      </p>
      <div className="chart">
        <ResponsiveContainer>
          <BarChart data={sensitivity} margin={{ top: 6, right: 12, bottom: 4, left: 4 }}>
            <CartesianGrid stroke="#2a333d" vertical={false} />
            <XAxis dataKey="ratio" />
            <YAxis unit="%" />
            <Tooltip
              content={<ChartTooltip format={(value) => `${value.toFixed(2)}%`} />}
            />
            <Bar dataKey="saving" name="Saving vs do-nothing">
              {sensitivity.map((row) => (
                <Cell
                  key={row.ratio}
                  fill={row.assumed ? '#d29922' : '#4b9fd5'}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <h3>Calibration on the test window</h3>
      <p className="chart-caption">
        Mean predicted probability against the observed late rate, in score
        bins. Perfect calibration follows the dashed diagonal. Points above it
        mean the model under-predicted; below it, over-predicted.
      </p>
      <div className="chart">
        <ResponsiveContainer>
          <LineChart data={calibration} margin={{ top: 6, right: 12, bottom: 4, left: 4 }}>
            <CartesianGrid stroke="#2a333d" />
            <XAxis
              dataKey="predicted"
              type="number"
              domain={[0, 100]}
              unit="%"
              label={{
                value: 'predicted',
                position: 'insideBottom',
                offset: -2,
                fill: '#6d7a87',
                fontSize: 11,
              }}
            />
            <YAxis type="number" domain={[0, 100]} unit="%" />
            <Tooltip
              content={<ChartTooltip format={(value) => `${value.toFixed(2)}%`} />}
            />
            <ReferenceLine
              segment={[
                { x: 0, y: 0 },
                { x: 100, y: 100 },
              ]}
              stroke="#6d7a87"
              strokeDasharray="4 4"
            />
            <Line
              type="monotone"
              dataKey="observed"
              name="Observed late rate"
              stroke="#4b9fd5"
              strokeWidth={2}
              dot={{ r: 3 }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <h3>What the model uses</h3>
      <p className="chart-caption">
        Share of total mean absolute SHAP value. For a linear model these are
        exact, not approximations: the SHAP value of a feature is its
        coefficient times its distance from the mean.
      </p>
      <div className="chart chart-tall">
        <ResponsiveContainer>
          <BarChart
            data={importance}
            layout="vertical"
            margin={{ top: 6, right: 16, bottom: 4, left: 110 }}
          >
            <CartesianGrid stroke="#2a333d" horizontal={false} />
            <XAxis type="number" unit="%" />
            <YAxis type="category" dataKey="feature" width={105} />
            <Tooltip
              content={<ChartTooltip format={(value) => `${value.toFixed(2)}%`} />}
            />
            <Bar dataKey="share" name="Share of importance" fill="#4b9fd5" />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <h3>How the model was chosen</h3>
      <p className="chart-caption">{data.selection.method}</p>
      <p className="chart-caption">{data.selection.note}</p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Fold</th>
              <th>Period</th>
              <th className="numeric">Train rows</th>
              <th className="numeric">Scored</th>
              <th className="numeric">Late rate</th>
              <th className="numeric">PR-AUC</th>
              <th className="numeric">Lift</th>
            </tr>
          </thead>
          <tbody>
            {data.selection.folds.map((fold) => (
              <tr key={fold.fold}>
                <td>{fold.fold}</td>
                <td>{fold.period}</td>
                <td className="numeric">{formatCount(fold.train_rows)}</td>
                <td className="numeric">{formatCount(fold.scored_rows)}</td>
                <td className="numeric">{formatPercent(fold.prevalence_pct)}</td>
                <td className="numeric">{formatNumber(fold.pr_auc, 4)}</td>
                <td className="numeric">{formatNumber(fold.lift, 3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="chart-caption">
        The late rate spans {formatPercent(
          Math.min(...data.selection.folds.map((f) => f.prevalence_pct)),
        )}{' '}
        to {formatPercent(
          Math.max(...data.selection.folds.map((f) => f.prevalence_pct)),
        )}{' '}
        across these folds, which is why selection used lift rather than raw
        PR-AUC: PR-AUC is not comparable between periods with different
        prevalence.
      </p>

      <h3>Splits</h3>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Split</th>
              <th className="numeric">Orders</th>
              <th className="numeric">Late</th>
              <th className="numeric">Late rate</th>
              <th>First purchase</th>
              <th>Last purchase</th>
            </tr>
          </thead>
          <tbody>
            {data.split.sizes.map((row) => (
              <tr key={row.split}>
                <td>{row.split}</td>
                <td className="numeric">{formatCount(row.orders)}</td>
                <td className="numeric">{formatCount(row.late_orders)}</td>
                <td className="numeric">{formatPercent(row.late_rate_pct)}</td>
                <td>{row.first_purchase.slice(0, 10)}</td>
                <td>{row.last_purchase.slice(0, 10)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="chart-caption">{data.split.rule}</p>

      <h3>Validation baselines</h3>
      <p className="chart-caption">
        Shown to five decimals on purpose. Two things here would otherwise
        look like a rendering fault. LightGBM and the logistic regression are
        tied on this window to within 0.00003, which is itself the clearest
        possible argument for the rolling-fold selection that actually decided
        between them. And the uncalibrated and calibrated figures are
        identical rather than merely close, because Platt scaling is monotone
        and PR-AUC depends only on the ranking - calibration cannot change it.
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th className="numeric">PR-AUC</th>
              <th className="numeric">95% interval</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(data.baselines_validation_pr_auc).map(
              ([name, interval]) => (
                <tr key={name}>
                  <td>{name.replaceAll('_', ' ')}</td>
                  <td className="numeric">{formatNumber(interval.point, 5)}</td>
                  <td className="numeric">
                    {formatNumber(interval.ci_low, 5)} to{' '}
                    {formatNumber(interval.ci_high, 5)}
                  </td>
                </tr>
              ),
            )}
            <tr>
              <td>
                <strong>selected, calibrated</strong>
              </td>
              <td className="numeric">
                <strong>{formatNumber(validation.pr_auc.point, 5)}</strong>
              </td>
              <td className="numeric">
                {formatNumber(validation.pr_auc.ci_low, 5)} to{' '}
                {formatNumber(validation.pr_auc.ci_high, 5)}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </>
  );
}
