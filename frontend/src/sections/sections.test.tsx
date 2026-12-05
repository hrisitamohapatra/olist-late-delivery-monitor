/**
 * Component tests for the three behaviours a dashboard can most easily get
 * quietly wrong.
 *
 * 1. **A 503 for an ungenerated output must read as a designed state**, with
 *    the command to produce it, not as a red failure. The API returns a
 *    machine-readable code and the generator name for exactly this purpose;
 *    if the dashboard throws that away, the effort was wasted.
 * 2. **A withheld metric must not render as zero.** The Python sends null
 *    when a batch has too few late orders to measure a lift. Rendered as
 *    0.00x, that would read as "no skill" - a stronger and different claim.
 * 3. **Drift that is guaranteed by the batching must not dominate.**
 *    `purchase_month` scores a PSI of 12+ in every batch for reasons that
 *    have nothing to do with the world, and it must appear set aside rather
 *    than as the headline.
 */

import { afterEach, describe, expect, it, vi } from 'vitest';
import { screen, waitFor } from '@testing-library/react';

import { renderWithQuery, stubFetch } from '../test/render';
import { DriftSection } from './DriftSection';
import { MonitoringSection } from './MonitoringSection';
import { HealthBar } from './HealthBar';
import type {
  DriftReport,
  FeatureDriftRow,
  PerformanceReport,
} from '../api/types';

afterEach(() => {
  vi.unstubAllGlobals();
});

/* ---------------------------------------------------------------- fixtures */

function featureRow(overrides: Partial<FeatureDriftRow>): FeatureDriftRow {
  return {
    feature: 'promised_days',
    kind: 'numeric',
    expected_by_construction: false,
    psi: 0.05,
    band: 'stable',
    ks_statistic: 0.04,
    ks_pvalue: 0.3,
    ks_significant: false,
    reference_missing_pct: 0,
    current_missing_pct: 0,
    missing_pct_change: 0,
    reference_mean: 24.68,
    current_mean: 24.1,
    ...overrides,
  };
}

const DRIFT_FIXTURE: DriftReport = {
  generated_at: '2026-12-05T16:00:00',
  what_this_is: 'a monitoring simulation',
  reference_window: { rule: 'purchase < 2018-04-01', orders: 64320, features: 23 },
  replay_window: {
    start: '2018-04-01',
    end: '2018-09-01',
    orders: 32150,
    batching: 'calendar month of purchase date',
  },
  method: {
    psi_bins: 10,
    psi_bands: { stable: '< 0.1', moderate: '0.1 to 0.25', major: '>= 0.25' },
    psi_band_provenance: 'Conventional credit-scoring cut-offs. Borrowed, not derived.',
    ks_alpha: 0.01,
    nulls: 'counted as their own bin',
    watched_features: ['seller_state', 'promised_days'],
    excluded_from_summary_by_construction: ['purchase_month'],
    why_excluded: 'purchase_month measures the calendar, not the world.',
  },
  batches: [
    {
      batch: '2018-08',
      orders: 6351,
      status: 'measured',
      summary: {
        features_measured: 3,
        features_watched: 2,
        major: 1,
        moderate: 0,
        stable: 1,
        max_psi: 1.44642,
        worst_feature: 'promised_days',
        features_major: ['promised_days'],
        excluded_by_construction: [{ feature: 'purchase_month', psi: 12.08877 }],
      },
      score_drift: {
        psi: 0.57716,
        band: 'major',
        ks_statistic: 0.3,
        ks_pvalue: 0.0,
        ks_significant: true,
        reference_mean_score: 0.1,
        current_mean_score: 0.17965,
        mean_score_change: 0.07965,
        bins: 11,
      },
      features: [
        featureRow({ feature: 'promised_days', psi: 1.44642, band: 'major' }),
        featureRow({
          feature: 'purchase_month',
          psi: 12.08877,
          band: 'major',
          expected_by_construction: true,
        }),
        featureRow({
          feature: 'customer_state',
          kind: 'categorical',
          psi: 0.04162,
          band: 'stable',
          ks_statistic: null,
          ks_pvalue: null,
          reference_mean: null,
          current_mean: null,
        }),
      ],
    },
  ],
  shifted_synthetic_batch: { status: 'not built' },
};

function performanceFixture(liftIsNull: boolean): PerformanceReport {
  const complete = {
    orders: 6096,
    late_orders: liftIsNull ? 4 : 393,
    prevalence_pct: 1.165,
    mean_predicted_pct: 11.414,
    flag_rate_pct: 2.247,
    pr_auc: liftIsNull ? null : 0.0759,
    no_skill_pr_auc: liftIsNull ? null : 0.0619,
    lift: liftIsNull ? null : 1.226,
    roc_auc: liftIsNull ? null : 0.6,
    brier: liftIsNull ? null : 0.04,
    ece: liftIsNull ? null : 0.1178,
    calibration_ratio: liftIsNull ? null : 2.903,
    expected_cost: liftIsNull ? null : 100,
    cost_vs_best_trivial: liftIsNull ? null : 10,
    beats_trivial_strategy: liftIsNull ? null : false,
    metric_withheld_reason: liftIsNull
      ? 'only 4 late orders; fewer than 10 makes the metric unstable'
      : null,
  };

  return {
    generated_at: '2026-12-05T16:00:00',
    what_this_is: 'rolling performance',
    model: {
      trained_at: '2026-12-05T15:10:39',
      type: 'logistic regression',
      threshold: 0.3374,
      threshold_costs_are_placeholders: true,
      refitted_during_replay: false,
    },
    label_delay: {
      why_it_matters: 'Labels arrive late and the early ones are the fast deliveries.',
      lag_days_for_as_of_view: 30,
      min_coverage_to_act_pct: 90,
      limitation: 'Undelivered orders are absent from this replay.',
      timing_over_replay_window: {
        orders: 32150,
        labelled: 32150,
        median_days: 8.05,
        pct_labelled_within_30_days: 98.13,
      },
    },
    // `exactOptionalPropertyTypes` is on, so an optional field must be
    // absent rather than explicitly undefined - which matches what the API
    // actually sends: a summary with no usable metric omits these keys.
    summary: {
      batches: 1,
      batches_with_metrics: liftIsNull ? 0 : 1,
      ...(liftIsNull
        ? { note: 'no batch had enough late orders for a stable metric' }
        : {
            mean_lift: 1.226,
            min_lift: 1.226,
            min_lift_batch: '2018-08',
            worst_calibration_ratio: 2.903,
            worst_calibration_batch: '2018-08',
          }),
    },
    batches: [
      {
        batch: '2018-08',
        orders_scored: 6096,
        complete,
        as_of: {
          ...complete,
          as_of_date: '2018-10-01',
          label_lag_days: 30,
          label_coverage_pct: 100,
          prevalence_bias_pp: 0,
        },
        warnings: [],
        triggers_on_duty: {
          view: 'as-of',
          rules: [
            {
              name: 'ranking_below_floor',
              action: 'retrain',
              fired: true,
              evaluated: true,
              observed: 1.226,
              bound: 'lift < 1.4',
              detail: 'lift 1.226 against a floor of 1.4',
            },
            {
              name: 'prevalence_shift',
              action: null,
              fired: false,
              evaluated: false,
              observed: null,
              bound: 'ratio off by more than 2.0x',
              detail: 'the metric this rule watches is not available',
            },
          ],
          decision: {
            action: 'retrain',
            fired_rules: ['ranking_below_floor'],
            fired_count: 1,
            rules_evaluated: 1,
            rules_skipped: [
              { name: 'prevalence_shift', reason: 'metric not available' },
            ],
            rests_on_labels: true,
            reason: 'Retrain: ranking_below_floor.',
          },
        },
        triggers_in_hindsight: {
          view: 'complete',
          rules: [],
          decision: {
            action: 'retrain',
            fired_rules: ['ranking_below_floor'],
            fired_count: 1,
            rules_evaluated: 1,
            rules_skipped: [],
            rests_on_labels: true,
            reason: 'Retrain: ranking_below_floor.',
          },
        },
      },
    ],
    trigger_rules: {
      how_to_read: 'Recalibrate and retrain are different answers.',
      calibration_set_prevalence_pct: 9.1,
      training_mean_lift: 1.956,
      rules: [
        {
          name: 'ranking_below_floor',
          watches: 'PR-AUC lift',
          action: 'retrain',
          needs_labels: true,
          bound: 'lift < 1.4',
          rationale: 'Below anything measured in development.',
        },
      ],
    },
  };
}

/* ------------------------------------------------------- the 503 behaviour */

describe('an output that has not been generated yet', () => {
  it('renders as a designed state, naming the command that produces it', async () => {
    stubFetch({
      '/monitoring/drift': {
        status: 503,
        body: {
          error: 'monitoring_data_unavailable',
          detail:
            'drift is not available: drift.json has not been generated. Run `python -m monitoring.replay` to create it.',
          fields: [
            { output: 'drift', generator: 'python -m monitoring.replay' },
          ],
        },
      },
    });

    renderWithQuery(<DriftSection />);

    await waitFor(() => {
      expect(screen.getByText('Not generated yet')).toBeInTheDocument();
    });
    expect(screen.getByText('python -m monitoring.replay')).toBeInTheDocument();
  });

  it('does not claim there is no drift', async () => {
    // The reason the API uses 503 rather than an empty object: an empty
    // drift report would be read as "no drift", which is a much stronger
    // claim than "not measured yet".
    stubFetch({
      '/monitoring/drift': {
        status: 503,
        body: {
          error: 'monitoring_data_unavailable',
          detail: 'drift.json has not been generated.',
          fields: [{ generator: 'python -m monitoring.replay' }],
        },
      },
    });

    renderWithQuery(<DriftSection />);

    await waitFor(() => {
      expect(screen.getByText('Not generated yet')).toBeInTheDocument();
    });
    expect(screen.queryByText(/stable/i)).not.toBeInTheDocument();
  });

  it('tells the user how to start the API when it cannot be reached', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('failed')));

    renderWithQuery(<DriftSection />);

    // A longer timeout than the default 1s on purpose: `shouldRetry` allows
    // one retry when the request never reached the API, because the user may
    // be starting the server at that moment. So this state is reached after
    // two attempts and a backoff, not one.
    await waitFor(
      () => {
        expect(screen.getByText('Cannot reach the API')).toBeInTheDocument();
      },
      { timeout: 5_000 },
    );
    expect(screen.getByText(/uvicorn/)).toBeInTheDocument();
  });
});

/* ------------------------------------------- withheld metrics are not zeros */

describe('a batch whose metric was withheld', () => {
  it('says "withheld" rather than showing a lift of zero', async () => {
    stubFetch({
      '/monitoring/performance': { body: performanceFixture(true) },
    });

    renderWithQuery(<MonitoringSection />);

    await waitFor(() => {
      expect(screen.getAllByText('withheld').length).toBeGreaterThan(0);
    });
    expect(screen.queryByText('0.00x')).not.toBeInTheDocument();
  });

  it('shows the real lift when there is one', async () => {
    stubFetch({
      '/monitoring/performance': { body: performanceFixture(false) },
    });

    renderWithQuery(<MonitoringSection />);

    await waitFor(() => {
      expect(screen.getAllByText('1.23x').length).toBeGreaterThan(0);
    });
    expect(screen.queryByText('withheld')).not.toBeInTheDocument();
  });

  it('marks a rule that could not be checked as skipped, not as passed', async () => {
    stubFetch({
      '/monitoring/performance': { body: performanceFixture(false) },
    });

    renderWithQuery(<MonitoringSection />);

    await waitFor(() => {
      expect(
        screen.getByText('prevalence_shift (skipped)'),
      ).toBeInTheDocument();
    });
  });

  it('reports that nothing was refitted during the replay', async () => {
    stubFetch({
      '/monitoring/performance': { body: performanceFixture(false) },
    });

    renderWithQuery(<MonitoringSection />);

    await waitFor(() => {
      expect(screen.getByText('Refitted during replay')).toBeInTheDocument();
    });
  });
});

/* ------------------------------------- drift guaranteed by the batching */

describe('drift that is guaranteed by the batching', () => {
  it('does not let purchase_month be the headline', async () => {
    stubFetch({ '/monitoring/drift': { body: DRIFT_FIXTURE } });

    renderWithQuery(<DriftSection />);

    await waitFor(() => {
      expect(screen.getAllByText('promised_days').length).toBeGreaterThan(0);
    });

    // The summary's worst feature is the real one, not the artefact.
    const summaryRow = screen.getByText('1.446');
    expect(summaryRow).toBeInTheDocument();
    expect(screen.queryByText('12.089')).not.toBeInTheDocument();
  });

  it('still shows it, in a set-aside table with the reason', async () => {
    stubFetch({ '/monitoring/drift': { body: DRIFT_FIXTURE } });

    renderWithQuery(<DriftSection />);

    await waitFor(() => {
      expect(
        screen.getByText('Set aside: drift guaranteed by the batching'),
      ).toBeInTheDocument();
    });
    expect(screen.getByText('12.09')).toBeInTheDocument();
    expect(
      screen.getByText('measures the calendar, not the world'),
    ).toBeInTheDocument();
  });

  it('publishes where the PSI bands came from', async () => {
    stubFetch({ '/monitoring/drift': { body: DRIFT_FIXTURE } });

    renderWithQuery(<DriftSection />);

    await waitFor(() => {
      expect(screen.getByText(/Borrowed, not derived/)).toBeInTheDocument();
    });
  });

  it('marks KS as not applicable for a categorical feature', async () => {
    stubFetch({ '/monitoring/drift': { body: DRIFT_FIXTURE } });

    renderWithQuery(<DriftSection />);

    await waitFor(() => {
      expect(screen.getByText('not applicable')).toBeInTheDocument();
    });
  });
});

/* ------------------------------------------------------------ health strip */

describe('the health strip', () => {
  it('reports degraded when the API is up but has no model', async () => {
    // A 200 that nonetheless means nothing will score. A green tick here
    // would be exactly the wrong reassurance.
    stubFetch({
      '/health': {
        body: {
          status: 'degraded',
          model_loaded: false,
          model_trained_at: null,
          threshold: null,
          n_features: null,
          monitoring_outputs_available: {
            model_metrics: true,
            drift: false,
            performance: false,
          },
        },
      },
    });

    renderWithQuery(<HealthBar />);

    await waitFor(() => {
      expect(screen.getByText('degraded')).toBeInTheDocument();
    });
    expect(screen.getByText('not loaded')).toBeInTheDocument();
    expect(screen.getByText('missing: drift, performance')).toBeInTheDocument();
  });

  it('shows "not measured" for a threshold that is absent', async () => {
    stubFetch({
      '/health': {
        body: {
          status: 'degraded',
          model_loaded: false,
          model_trained_at: null,
          threshold: null,
          n_features: null,
          monitoring_outputs_available: {},
        },
      },
    });

    renderWithQuery(<HealthBar />);

    await waitFor(() => {
      expect(screen.getByText('not measured')).toBeInTheDocument();
    });
  });

  it('reports all outputs present when they are', async () => {
    stubFetch({
      '/health': {
        body: {
          status: 'ok',
          model_loaded: true,
          model_trained_at: '2026-12-05T15:10:39',
          threshold: 0.3374375203364963,
          n_features: 23,
          monitoring_outputs_available: {
            model_metrics: true,
            drift: true,
            performance: true,
          },
        },
      },
    });

    renderWithQuery(<HealthBar />);

    await waitFor(() => {
      expect(screen.getByText('all 3 present')).toBeInTheDocument();
    });
    expect(screen.getByText('loaded')).toBeInTheDocument();
    expect(screen.getByText('0.3374')).toBeInTheDocument();
  });
});
