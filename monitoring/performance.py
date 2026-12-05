"""Tracking how well the model actually did, once the answers arrived.

### The thing this module exists to take seriously: labels are late

The model scores an order the moment it is bought. Whether that order was late
is only knowable when it is delivered, which in this dataset takes a median of
about 10 days and sometimes months. So on any given day a monitor is looking
at a *partially labelled* recent past, and the most recent weeks - the ones a
monitor most wants to know about - are the least labelled.

That is not just an inconvenience, it is a source of bias, and it points the
wrong way. Among orders bought in a given month, the ones already delivered by
a cut-off date are **the fast ones**. Late orders are, by definition, the ones
still in transit. Conditioning on "we have a label by now" therefore
under-counts late orders and makes the recent past look better than it was.

This module reports the problem rather than smoothing it:

* a **complete** view per batch, computed once every label is in - the honest
  retrospective score, available only in hindsight;
* an **as-of** view per batch, computed from only the labels that had arrived
  by a realistic cut-off - what a monitor on duty would actually have seen;
* `label_coverage_pct` and `prevalence_bias_pp` alongside the as-of numbers,
  so the gap between the two views is a reported quantity and not a surprise.

A monitoring dashboard that showed only the as-of view would be lying gently.
One that showed only the complete view would be useless on duty, since it
cannot be computed on duty.

### Why this matters for this project specifically

Stage 3 found that the model's *ranking* survived a prevalence collapse from
~9% late to 2.28% while its *calibration* did not. Ranking and calibration
therefore have to be tracked separately here: PR-AUC lift for ranking, ECE and
the predicted-versus-observed rate for calibration. A single "accuracy" number
would have hidden the exact failure this project knows it has.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.config import COSTS, CostConfig
from src.metrics import (
    brier,
    cost_baselines,
    evaluate_at_threshold,
    expected_calibration_error,
    no_skill_pr_auc,
    pr_auc,
    roc_auc,
)

DEFAULT_LABEL_LAG_DAYS: int = 30
"""How long after a batch closes the as-of view is taken.

30 days is a judgement, and the basis for it is in the data: the median
purchase-to-delivery gap is about 10 days, so a month gives most of a batch
time to resolve while still being a cut-off an on-call analyst would recognise.
`label_coverage_pct` reports what it actually buys, per batch."""

MIN_POSITIVES_FOR_METRIC: int = 10
"""Below ten late orders, PR-AUC is dominated by which individual orders
happen to be in the batch. Such a batch is reported with its counts and a
null metric rather than a number nobody should act on."""


# ---------------------------------------------------------------------------
# Label timing
# ---------------------------------------------------------------------------


def label_delay_days(meta: pd.DataFrame) -> pd.Series:
    """Days from purchase to the moment the label becomes knowable.

    The label is knowable at delivery, because `is_late` compares the actual
    delivery date with the promised one. An undelivered order has no label and
    no delay - it is NaT, not a large number.
    """
    delivered = pd.to_datetime(meta["order_delivered_customer_date"])
    purchased = pd.to_datetime(meta["order_purchase_timestamp"])
    return (delivered - purchased).dt.total_seconds() / 86400.0


def label_known_at(meta: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series:
    """Whether each order's outcome had arrived by `as_of`.

    Deliberately strict: delivered, and delivered on or before the cut-off.
    An order whose delivery date is missing is unknown however old it is.
    """
    delivered = pd.to_datetime(meta["order_delivered_customer_date"])
    return delivered.notna() & (delivered <= pd.Timestamp(as_of))


def label_timing_summary(meta: pd.DataFrame) -> dict[str, Any]:
    """Aggregate description of the label delay, for the docs and dashboard."""
    delay = label_delay_days(meta).dropna()
    if delay.empty:
        return {"orders": int(len(meta)), "labelled": 0}

    return {
        "orders": int(len(meta)),
        "labelled": int(len(delay)),
        "median_days": round(float(delay.median()), 2),
        "mean_days": round(float(delay.mean()), 2),
        "p90_days": round(float(delay.quantile(0.90)), 2),
        "p99_days": round(float(delay.quantile(0.99)), 2),
        "max_days": round(float(delay.max()), 2),
        "pct_labelled_within_15_days": round(100.0 * float((delay <= 15).mean()), 2),
        "pct_labelled_within_30_days": round(100.0 * float((delay <= 30).mean()), 2),
        "pct_labelled_within_60_days": round(100.0 * float((delay <= 60).mean()), 2),
    }


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Batch:
    """One monitoring period, by purchase date. Left-inclusive, right-exclusive."""

    label: str
    start: pd.Timestamp
    end: pd.Timestamp

    def mask(self, purchase: pd.Series) -> pd.Series:
        timestamps = pd.to_datetime(purchase)
        return (timestamps >= self.start) & (timestamps < self.end)


def monthly_batches(start: str | pd.Timestamp, end: str | pd.Timestamp) -> list[Batch]:
    """Calendar-month batches from `start` up to (not including) `end`.

    Months, not fixed-size chunks, because that is the cadence a retraining
    decision is actually taken on and because Olist's order volume grew
    steadily - equal-sized chunks would span wildly different time spans and
    make the drift series hard to read.
    """
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    if end_ts <= start_ts:
        raise ValueError(f"end ({end_ts.date()}) must be after start ({start_ts.date()})")

    batches: list[Batch] = []
    cursor = start_ts.replace(day=1)
    while cursor < end_ts:
        following = (cursor + pd.offsets.MonthBegin(1)).normalize()
        batches.append(
            Batch(label=cursor.strftime("%Y-%m"), start=cursor, end=min(following, end_ts))
        )
        cursor = following
    return batches


# ---------------------------------------------------------------------------
# Scoring one batch
# ---------------------------------------------------------------------------


@dataclass
class BatchPerformance:
    """What one batch looked like, in both the complete and the as-of view."""

    label: str
    n_scored: int
    complete: dict[str, Any]
    as_of: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "batch": self.label,
            "orders_scored": self.n_scored,
            "complete": self.complete,
            "as_of": self.as_of,
            "warnings": self.warnings,
        }


def _metric_block(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    costs: CostConfig = COSTS,
) -> dict[str, Any]:
    """Ranking, calibration and decision quality for one labelled sample.

    Returns nulls - not zeros, and not a silently omitted key - when the
    sample cannot support a metric. A dashboard needs to be able to draw a gap
    in the line.
    """
    n = int(len(y_true))
    positives = int(np.sum(y_true))
    prevalence = float(np.mean(y_true)) if n else float("nan")

    block: dict[str, Any] = {
        "orders": n,
        "late_orders": positives,
        "prevalence_pct": None if n == 0 else round(100.0 * prevalence, 3),
        "mean_predicted_pct": None if n == 0 else round(100.0 * float(np.mean(scores)), 3),
        "flag_rate_pct": None
        if n == 0
        else round(100.0 * float(np.mean(scores >= threshold)), 3),
    }

    if n == 0 or positives < MIN_POSITIVES_FOR_METRIC or positives == n:
        block.update(
            {
                "pr_auc": None,
                "no_skill_pr_auc": None,
                "lift": None,
                "roc_auc": None,
                "brier": None,
                "ece": None,
                "calibration_ratio": None,
                "expected_cost": None,
                "cost_vs_best_trivial": None,
                "beats_trivial_strategy": None,
                "metric_withheld_reason": (
                    "no orders in batch"
                    if n == 0
                    else f"only {positives} late orders; fewer than "
                    f"{MIN_POSITIVES_FOR_METRIC} makes the metric unstable"
                ),
            }
        )
        return block

    average_precision = pr_auc(y_true, scores)
    floor = no_skill_pr_auc(y_true)
    decision = evaluate_at_threshold(y_true, scores, threshold, costs)
    trivial = cost_baselines(y_true, costs)
    best_trivial = trivial["best_trivial"]

    block.update(
        {
            "pr_auc": round(average_precision, 5),
            "no_skill_pr_auc": round(floor, 5),
            "lift": round(average_precision / floor, 3) if floor > 0 else None,
            "roc_auc": round(roc_auc(y_true, scores), 5),
            "brier": round(brier(y_true, scores), 6),
            "ece": round(expected_calibration_error(y_true, scores), 5),
            # Mean predicted divided by observed rate. 1.0 is calibrated in
            # aggregate; 3.0 means the model predicts three times as much late
            # delivery as happened. This is the number that moved in Stage 3.
            "calibration_ratio": round(float(np.mean(scores)) / prevalence, 3)
            if prevalence > 0
            else None,
            "expected_cost": round(decision.expected_cost, 2),
            "cost_vs_best_trivial": round(decision.expected_cost - best_trivial, 2),
            "beats_trivial_strategy": bool(decision.expected_cost < best_trivial),
            "metric_withheld_reason": None,
        }
    )
    return block


def batch_performance(
    batch: Batch,
    y: pd.Series,
    scores: pd.Series,
    meta: pd.DataFrame,
    threshold: float,
    label_lag_days: int = DEFAULT_LABEL_LAG_DAYS,
    costs: CostConfig = COSTS,
) -> BatchPerformance:
    """Score one batch twice: with every label, and with the labels in time.

    `y`, `scores` and `meta` must share an index. The as-of cut-off is the
    batch's end plus `label_lag_days`.
    """
    mask = batch.mask(meta["order_purchase_timestamp"])
    batch_meta = meta.loc[mask]
    batch_y = y.loc[mask]
    batch_scores = scores.loc[mask]

    n_scored = int(len(batch_meta))
    warnings: list[str] = []

    complete = _metric_block(
        batch_y.to_numpy(), batch_scores.to_numpy(), threshold, costs
    )

    as_of_date = batch.end + pd.Timedelta(days=label_lag_days)
    known = label_known_at(batch_meta, as_of_date)
    as_of = _metric_block(
        batch_y.loc[known].to_numpy(),
        batch_scores.loc[known].to_numpy(),
        threshold,
        costs,
    )

    coverage = 100.0 * float(known.mean()) if n_scored else 0.0
    as_of["as_of_date"] = as_of_date.date().isoformat()
    as_of["label_lag_days"] = label_lag_days
    as_of["label_coverage_pct"] = round(coverage, 2)

    # The bias, measured rather than asserted: how far the prevalence among
    # early-labelled orders sits below the batch's true prevalence, in
    # percentage points. Negative means the as-of view flatters the model,
    # which is the direction to expect, because slow deliveries are missing.
    if complete["prevalence_pct"] is not None and as_of["prevalence_pct"] is not None:
        bias = as_of["prevalence_pct"] - complete["prevalence_pct"]
        as_of["prevalence_bias_pp"] = round(bias, 3)
    else:
        as_of["prevalence_bias_pp"] = None

    if n_scored == 0:
        warnings.append("no orders in this batch")
    if 0 < coverage < 90.0:
        warnings.append(
            f"only {coverage:.1f}% of labels had arrived by {as_of_date.date()}; "
            "the as-of view is biased towards fast deliveries"
        )
    if complete.get("lift") is None and n_scored > 0:
        warnings.append("too few late orders for a stable ranking metric")

    return BatchPerformance(
        label=batch.label,
        n_scored=n_scored,
        complete=complete,
        as_of=as_of,
        warnings=warnings,
    )


def rolling_performance(
    batches: list[Batch],
    y: pd.Series,
    scores: pd.Series,
    meta: pd.DataFrame,
    threshold: float,
    label_lag_days: int = DEFAULT_LABEL_LAG_DAYS,
    costs: CostConfig = COSTS,
) -> list[BatchPerformance]:
    """Every batch, in time order. No batch sees another batch's data."""
    return [
        batch_performance(
            batch, y, scores, meta, threshold, label_lag_days=label_lag_days, costs=costs
        )
        for batch in batches
    ]


def performance_summary(results: list[BatchPerformance]) -> dict[str, Any]:
    """Trend across batches, on the complete view.

    The complete view is used here because the summary is a retrospective
    statement about the replay, not something a monitor computes live. The
    per-batch as-of numbers are where the live story is told.
    """
    lifts = [
        (result.label, result.complete["lift"])
        for result in results
        if result.complete.get("lift") is not None
    ]
    ratios = [
        (result.label, result.complete["calibration_ratio"])
        for result in results
        if result.complete.get("calibration_ratio") is not None
    ]

    if not lifts:
        return {
            "batches": len(results),
            "batches_with_metrics": 0,
            "note": "no batch had enough late orders for a stable metric",
        }

    lift_values = [value for _, value in lifts]
    worst_label, worst_lift = min(lifts, key=lambda item: item[1])

    summary: dict[str, Any] = {
        "batches": len(results),
        "batches_with_metrics": len(lifts),
        "mean_lift": round(float(np.mean(lift_values)), 3),
        "min_lift": round(float(worst_lift), 3),
        "min_lift_batch": worst_label,
        "first_batch_lift": round(float(lift_values[0]), 3),
        "last_batch_lift": round(float(lift_values[-1]), 3),
        "lift_change_last_vs_first": round(
            float(lift_values[-1] - lift_values[0]), 3
        ),
    }

    if ratios:
        ratio_values = [value for _, value in ratios]
        worst_ratio_label, worst_ratio = max(
            ratios, key=lambda item: abs(item[1] - 1.0)
        )
        summary.update(
            {
                "mean_calibration_ratio": round(float(np.mean(ratio_values)), 3),
                "worst_calibration_ratio": round(float(worst_ratio), 3),
                "worst_calibration_batch": worst_ratio_label,
            }
        )

    return summary
