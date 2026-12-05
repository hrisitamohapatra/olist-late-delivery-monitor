/**
 * TypeScript mirrors of what the API actually returns.
 *
 * These were written against the real JSON, not from memory: the key names
 * and shapes below were read out of `monitoring/outputs/*.json` and off live
 * responses from the running API. That matters because a hand-written type
 * that disagrees with the server is worse than no type at all - it makes the
 * compiler confidently wrong.
 *
 * There is no code generation step. For five endpoints that would be more
 * machinery than it saves, and `src/api/types.test.ts` pins the shapes
 * against fixtures copied from real responses so a drift between these types
 * and the API fails a test rather than surfacing as a blank panel.
 *
 * Note what is deliberately absent: no identifier field appears anywhere,
 * because the API has none to send. Nothing in this dashboard can display an
 * order_id, customer_id or seller_id, because no such value ever reaches it.
 */

/* -------------------------------------------------------------------------
 * Shared
 * ---------------------------------------------------------------------- */

/** A point estimate with a percentile bootstrap interval. */
export interface Interval {
  point: number;
  ci_low: number;
  ci_high: number;
  confidence: number;
  resamples_used: number;
}

/** The error envelope every failure uses, including 422 and 503. */
export interface ApiErrorBody {
  error: string;
  detail: string;
  fields?: Record<string, unknown>[] | null;
}

/* -------------------------------------------------------------------------
 * /health
 * ---------------------------------------------------------------------- */

export interface HealthResponse {
  status: 'ok' | 'degraded';
  model_loaded: boolean;
  model_trained_at: string | null;
  threshold: number | null;
  n_features: number | null;
  monitoring_outputs_available: Record<string, boolean>;
}

/* -------------------------------------------------------------------------
 * /predict
 * ---------------------------------------------------------------------- */

/**
 * One order as the API wants it: the 19 facts knowable at purchase time.
 *
 * `distance_km` and the two seller-history fields are optional for the
 * reasons in docs/decisions.md section 13 - the API holds neither a
 * zip-to-coordinates table nor a point-in-time seller store, so it imputes
 * them rather than inventing them.
 */
export interface PredictRequest {
  customer_zip_prefix: number;
  customer_state: string;
  seller_zip_prefix: number;
  seller_state: string;
  distance_km?: number | null;
  product_category: string;
  product_weight_g: number;
  product_length_cm: number;
  product_height_cm: number;
  product_width_cm: number;
  n_items: number;
  n_sellers: number;
  price_total: number;
  freight_total: number;
  purchase_timestamp: string;
  estimated_delivery_date: string;
  shipping_limit_date: string;
  seller_past_order_count?: number | null;
  seller_past_late_rate?: number | null;
}

export interface Reason {
  feature: string;
  contribution: number;
  direction: string;
  value: string | null;
}

export interface PredictResponse {
  late_probability: number;
  flagged: boolean;
  threshold: number;
  top_reasons: Reason[];
  model_trained_at: string;
  caveats: string[];
}

/* -------------------------------------------------------------------------
 * /model/metrics
 * ---------------------------------------------------------------------- */

export interface SplitEvaluation {
  split: string;
  n_orders: number;
  n_positives: number;
  prevalence: number;
  pr_auc: Interval;
  roc_auc: Interval;
  brier: number;
  expected_calibration_error: number;
  no_skill_pr_auc: number;
  lift_over_no_skill: number;
  threshold: number | null;
  cost_baselines: {
    flag_nothing: number;
    flag_everything: number;
    best_trivial: number;
  };
  cost_vs_best_trivial: number;
  beats_trivial_strategy: boolean;
}

export interface CalibrationRow {
  bin_low: number;
  bin_high: number;
  orders: number;
  mean_predicted: number;
  observed_rate: number;
}

export interface CostSensitivityRow {
  cost_ratio: number;
  bayes_threshold: number;
  chosen_threshold: number;
  model_cost: number;
  flag_nothing_cost: number;
  best_trivial_cost: number;
  saving_vs_trivial_pct: number;
  recall: number;
  flag_rate: number;
}

export interface FoldRow {
  fold: number;
  period: string;
  train_rows: number;
  scored_rows: number;
  prevalence_pct: number;
  pr_auc: number;
  lift: number;
  roc_auc: number;
}

export interface ShapRow {
  feature: string;
  mean_abs_shap: number;
  share_pct: number;
}

export interface SplitSizeRow {
  split: string;
  orders: number;
  late_orders: number;
  first_purchase: string;
  last_purchase: string;
  share_pct: number;
  late_rate_pct: number;
}

export interface ThresholdChoice {
  threshold: number;
  expected_cost: number;
  cost_per_order: number;
  true_positives: number;
  false_positives: number;
  false_negatives: number;
  true_negatives: number;
  precision: number;
  recall: number;
  flag_rate: number;
  costs_are_placeholders: boolean;
}

export interface ModelMetrics {
  generated_at: string;
  primary_metric: string;
  costs: {
    cost_false_negative: number;
    cost_false_positive: number;
    ratio: number;
    are_placeholders: boolean;
    note: string;
  };
  split: {
    rule: string;
    train_end: string;
    valid_end: string;
    test_end: string;
    replay_end: string;
    sizes: SplitSizeRow[];
  };
  selection: {
    method: string;
    selected: string;
    note: string;
    folds: FoldRow[];
  };
  baselines_validation_pr_auc: Record<string, Interval>;
  validation: SplitEvaluation;
  test: SplitEvaluation;
  chosen_threshold: ThresholdChoice;
  calibration_validation: CalibrationRow[];
  calibration_test: CalibrationRow[];
  cost_ratio_sensitivity_validation: CostSensitivityRow[];
  bayes_threshold_at_assumed_costs: number;
  shap_importance: ShapRow[];
  model: {
    type: string;
    n_features: number;
    features: string[];
    artifact_size_mb: number;
  };
}

/* -------------------------------------------------------------------------
 * /monitoring/drift
 * ---------------------------------------------------------------------- */

export type DriftBand = 'stable' | 'moderate' | 'major';

export interface FeatureDriftRow {
  feature: string;
  kind: 'numeric' | 'categorical';
  expected_by_construction: boolean;
  psi: number;
  band: DriftBand;
  ks_statistic: number | null;
  ks_pvalue: number | null;
  ks_significant: boolean;
  reference_missing_pct: number;
  current_missing_pct: number;
  missing_pct_change: number;
  reference_mean: number | null;
  current_mean: number | null;
}

export interface DriftSummary {
  features_measured: number;
  features_watched: number;
  major: number;
  moderate: number;
  stable: number;
  max_psi: number | null;
  worst_feature: string | null;
  features_major: string[];
  excluded_by_construction: { feature: string; psi: number }[];
}

export interface ScoreDrift {
  psi: number;
  band: DriftBand;
  ks_statistic: number | null;
  ks_pvalue: number | null;
  ks_significant: boolean;
  reference_mean_score: number;
  current_mean_score: number;
  mean_score_change: number;
  bins: number;
}

export interface DriftBatch {
  batch: string;
  orders: number;
  status: string;
  summary?: DriftSummary;
  score_drift?: ScoreDrift;
  features?: FeatureDriftRow[];
}

export interface ShiftedBatch {
  status: string;
  synthetic?: boolean;
  built_from_batch?: string;
  orders?: number;
  what_was_changed?: Record<string, string>;
  why_it_exists?: string;
  summary?: DriftSummary;
  score_drift?: ScoreDrift;
  detector_fired?: boolean;
  triggers?: TriggerResult[];
  decision?: TriggerDecision;
  features?: FeatureDriftRow[];
}

export interface DriftReport {
  generated_at: string;
  what_this_is: string;
  reference_window: { rule: string; orders: number; features: number };
  replay_window: {
    start: string;
    end: string;
    orders: number;
    batching: string;
  };
  method: {
    psi_bins: number;
    psi_bands: Record<string, string>;
    psi_band_provenance: string;
    ks_alpha: number;
    nulls: string;
    watched_features: string[];
    excluded_from_summary_by_construction: string[];
    why_excluded: string;
  };
  batches: DriftBatch[];
  shifted_synthetic_batch: ShiftedBatch;
}

/* -------------------------------------------------------------------------
 * /monitoring/performance
 * ---------------------------------------------------------------------- */

export type TriggerAction = 'none' | 'investigate' | 'recalibrate' | 'retrain';

export interface TriggerResult {
  name: string;
  action: string | null;
  fired: boolean;
  evaluated: boolean;
  observed: unknown;
  bound: string;
  detail: string;
}

export interface TriggerDecision {
  action: TriggerAction;
  fired_rules: string[];
  fired_count: number;
  rules_evaluated: number;
  rules_skipped: { name: string; reason: string }[];
  rests_on_labels: boolean;
  reason: string;
}

/**
 * One batch's metrics. Every metric is nullable, and that is load-bearing
 * rather than defensive: a batch with too few late orders has its metric
 * withheld with a reason, so the dashboard must be able to draw a gap in the
 * line instead of a zero.
 */
export interface MetricBlock {
  orders: number;
  late_orders: number;
  prevalence_pct: number | null;
  mean_predicted_pct: number | null;
  flag_rate_pct: number | null;
  pr_auc: number | null;
  no_skill_pr_auc: number | null;
  lift: number | null;
  roc_auc: number | null;
  brier: number | null;
  ece: number | null;
  calibration_ratio: number | null;
  expected_cost: number | null;
  cost_vs_best_trivial: number | null;
  beats_trivial_strategy: boolean | null;
  metric_withheld_reason: string | null;
}

export interface AsOfBlock extends MetricBlock {
  as_of_date: string;
  label_lag_days: number;
  label_coverage_pct: number;
  prevalence_bias_pp: number | null;
}

export interface TriggerView {
  view: string;
  rules: TriggerResult[];
  decision: TriggerDecision;
}

export interface PerformanceBatch {
  batch: string;
  orders_scored: number;
  complete: MetricBlock;
  as_of: AsOfBlock;
  warnings: string[];
  triggers_on_duty: TriggerView;
  triggers_in_hindsight: TriggerView;
}

export interface LabelTiming {
  orders: number;
  labelled: number;
  median_days?: number;
  mean_days?: number;
  p90_days?: number;
  p99_days?: number;
  max_days?: number;
  pct_labelled_within_15_days?: number;
  pct_labelled_within_30_days?: number;
  pct_labelled_within_60_days?: number;
}

export interface PerformanceSummary {
  batches: number;
  batches_with_metrics: number;
  note?: string;
  mean_lift?: number;
  min_lift?: number;
  min_lift_batch?: string;
  first_batch_lift?: number;
  last_batch_lift?: number;
  lift_change_last_vs_first?: number;
  mean_calibration_ratio?: number;
  worst_calibration_ratio?: number;
  worst_calibration_batch?: string;
}

export interface TriggerRule {
  name: string;
  watches: string;
  action: string;
  needs_labels: boolean;
  bound: string;
  rationale: string;
}

export interface PerformanceReport {
  generated_at: string;
  what_this_is: string;
  model: {
    trained_at: string | null;
    type: string | null;
    threshold: number;
    threshold_costs_are_placeholders: boolean;
    refitted_during_replay: boolean;
  };
  label_delay: {
    why_it_matters: string;
    lag_days_for_as_of_view: number;
    min_coverage_to_act_pct: number;
    limitation: string;
    timing_over_replay_window: LabelTiming;
  };
  summary: PerformanceSummary;
  batches: PerformanceBatch[];
  trigger_rules: {
    how_to_read: string;
    calibration_set_prevalence_pct: number;
    training_mean_lift: number;
    rules: TriggerRule[];
  };
}

/* -------------------------------------------------------------------------
 * /monitoring/outputs
 * ---------------------------------------------------------------------- */

export interface OutputAvailability {
  available: boolean;
  description: string;
  generator: string;
}

export type OutputsReport = Record<string, OutputAvailability>;
