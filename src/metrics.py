"""Evaluation: PR-AUC, bootstrap intervals, calibration and the cost threshold.

Kept apart from the models on purpose. The rules about *how* this project is
judged - PR-AUC first, intervals not bare point estimates, thresholds chosen
on validation only - are policy, and policy should not be buried inside a
training script where it is easy to bend.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)

from src.config import (
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    COSTS,
    RANDOM_SEED,
    CostConfig,
)


# ---------------------------------------------------------------------------
# Point metrics
# ---------------------------------------------------------------------------


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average precision - the project's primary metric.

    Note what the floor is: a model with no skill scores roughly the positive
    class prevalence, not 0.5. So a PR-AUC of 0.20 on a 6.8%-late dataset is
    about three times the no-skill baseline, whereas an ROC-AUC of 0.70 sounds
    better and says less.
    """
    return float(average_precision_score(y_true, y_score))


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Reported for comparability with other write-ups, never for selection."""
    return float(roc_auc_score(y_true, y_score))


def brier(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Mean squared error of the probabilities. Lower is better.

    Unlike PR-AUC this punishes badly *calibrated* scores, not just badly
    ranked ones - which matters here because the cost threshold is applied to
    the probability itself.
    """
    return float(brier_score_loss(y_true, y_score))


def no_skill_pr_auc(y_true: np.ndarray) -> float:
    """The PR-AUC a constant predictor achieves: the prevalence."""
    return float(np.mean(y_true))


# ---------------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Interval:
    """A point estimate with a percentile bootstrap interval."""

    point: float
    low: float
    high: float
    confidence: float
    resamples_used: int

    def __str__(self) -> str:
        return f"{self.point:.4f} [{self.low:.4f}, {self.high:.4f}]"

    def as_dict(self) -> dict[str, float | int]:
        return {
            "point": round(self.point, 5),
            "ci_low": round(self.low, 5),
            "ci_high": round(self.high, 5),
            "confidence": self.confidence,
            "resamples_used": self.resamples_used,
        }


def bootstrap_interval(
    metric,
    y_true: np.ndarray,
    y_score: np.ndarray,
    resamples: int = BOOTSTRAP_RESAMPLES,
    confidence: float = BOOTSTRAP_CONFIDENCE,
    seed: int = RANDOM_SEED,
) -> Interval:
    """Percentile bootstrap interval for any metric(y_true, y_score).

    Why this matters more than usual here: the approved test window contains
    only 279 late orders. A bare PR-AUC from 279 positives invites the reader
    to believe a precision it cannot support, and two models whose point
    estimates differ by 0.02 may be indistinguishable. The interval is the
    honest version of the number.

    Resampling is over orders, with replacement, at the same size as the
    original sample. A draw containing only one class is discarded rather
    than counted as 0, because average precision is undefined there;
    `resamples_used` records how many draws survived.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    rng = np.random.default_rng(seed)
    n = len(y_true)

    estimates: list[float] = []
    for _ in range(resamples):
        index = rng.integers(0, n, size=n)
        sample_true = y_true[index]
        if sample_true.min() == sample_true.max():
            continue  # single-class draw: the metric has no meaning
        estimates.append(metric(sample_true, y_score[index]))

    if not estimates:
        raise ValueError(
            "every bootstrap draw was single-class; the sample has too few "
            "positives to support an interval"
        )

    tail = (1.0 - confidence) / 2.0
    return Interval(
        point=float(metric(y_true, y_score)),
        low=float(np.quantile(estimates, tail)),
        high=float(np.quantile(estimates, 1.0 - tail)),
        confidence=confidence,
        resamples_used=len(estimates),
    )


# ---------------------------------------------------------------------------
# Costs and the decision threshold
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThresholdChoice:
    """A chosen cut-off and what it does, on the data it was chosen on."""

    threshold: float
    expected_cost: float
    cost_per_order: float
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    precision: float
    recall: float
    flag_rate: float
    costs_are_placeholders: bool = True

    def as_dict(self) -> dict[str, object]:
        return {
            "threshold": round(self.threshold, 5),
            "expected_cost": round(self.expected_cost, 2),
            "cost_per_order": round(self.cost_per_order, 4),
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "true_negatives": self.true_negatives,
            "precision": round(self.precision, 5),
            "recall": round(self.recall, 5),
            "flag_rate": round(self.flag_rate, 5),
            "costs_are_placeholders": self.costs_are_placeholders,
        }


def confusion_at_threshold(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float
) -> tuple[int, int, int, int]:
    """(tp, fp, fn, tn) for scores >= threshold counted as flagged."""
    y_true = np.asarray(y_true).astype(bool)
    flagged = np.asarray(y_score) >= threshold
    tp = int(np.sum(flagged & y_true))
    fp = int(np.sum(flagged & ~y_true))
    fn = int(np.sum(~flagged & y_true))
    tn = int(np.sum(~flagged & ~y_true))
    return tp, fp, fn, tn


def expected_cost(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    costs: CostConfig = COSTS,
) -> float:
    """Total assumed cost of acting on this threshold.

    Only the two error types carry cost. A correctly flagged late order still
    costs something in reality (somebody intervenes), but that cost is
    incurred whenever we flag, and including it would just add a constant
    multiple of the flag rate; the placeholder figures are not precise enough
    to justify the extra moving part.
    """
    _, fp, fn, _ = confusion_at_threshold(y_true, y_score, threshold)
    return fn * costs.cost_false_negative + fp * costs.cost_false_positive


def cost_baselines(
    y_true: np.ndarray, costs: CostConfig = COSTS
) -> dict[str, float]:
    """The two do-nothing-clever strategies, as a yardstick for any threshold.

    This is the comparison that stops a cost-based threshold from flattering
    itself. "Expected cost 5,920" sounds like an achievement until you notice
    that flagging *nothing at all* costs 5,580 on the same orders - at which
    point the honest conclusion is that acting on the model would lose money
    under the assumed costs, however good its ranking is.

    * `flag_nothing` - never intervene: every late order is a false negative.
    * `flag_everything` - always intervene: every on-time order is a false
      positive.

    A threshold is only worth acting on if it beats both.
    """
    y_true = np.asarray(y_true)
    positives = float(y_true.sum())
    negatives = float(len(y_true) - positives)
    nothing = positives * costs.cost_false_negative
    everything = negatives * costs.cost_false_positive
    return {
        "flag_nothing": nothing,
        "flag_everything": everything,
        "best_trivial": min(nothing, everything),
    }


def bayes_threshold(costs: CostConfig = COSTS) -> float:
    """The threshold a perfectly calibrated model should use: c_FP / (c_FP + c_FN).

    Derivation, because this single line explains most of this project's
    cost findings. For an order with true late probability p:

        expected cost of not flagging = p * c_FN
        expected cost of flagging     = (1 - p) * c_FP

    Flagging is worth it when `p * c_FN > (1 - p) * c_FP`, i.e. when
    `p > c_FP / (c_FP + c_FN)`. At the assumed 20/5 placeholders that is
    **p > 0.20**.

    The consequence is worth stating plainly: in a population where only
    2.28% of orders are late, an order needs to be nearly ten times riskier
    than average before intervening pays. A model with ROC-AUC near 0.71
    simply does not push many orders that far. "Flag nothing" winning on the
    test window is therefore the arithmetic working correctly, not the model
    failing.
    """
    return costs.cost_false_positive / (
        costs.cost_false_positive + costs.cost_false_negative
    )


def cost_ratio_sensitivity(
    y_true: np.ndarray,
    y_score: np.ndarray,
    ratios: tuple[float, ...] = (1.0, 2.0, 4.0, 6.0, 10.0, 15.0, 20.0, 30.0, 50.0),
) -> pd.DataFrame:
    """How much the model beats "flag nothing" by, across cost ratios.

    The costs in this project are invented, so any single expected-cost number
    is only as meaningful as the guess behind it. This sweep replaces that one
    number with the shape of the answer: at each ratio of miss-cost to
    false-alarm-cost, it re-chooses the optimal threshold and reports the
    saving against doing nothing, as a percentage.

    Run on **validation**, so it is a forward-looking statement about when the
    model becomes worth acting on - not a retrospective search over the test
    window for a ratio that would have flattered it.

    Reading it: if the saving is around 1% at the assumed 4:1, the honest
    conclusion is that the model is on the edge of useless as a decision rule,
    and that conclusion holds however the placeholder costs are dressed up.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    rows = []
    for ratio in ratios:
        costs = CostConfig(
            cost_false_negative=ratio, cost_false_positive=1.0, is_placeholder=True
        )
        choice = choose_threshold(y_true, y_score, costs)
        baselines = cost_baselines(y_true, costs)
        trivial = baselines["best_trivial"]
        rows.append(
            {
                "cost_ratio": ratio,
                "bayes_threshold": round(bayes_threshold(costs), 4),
                "chosen_threshold": round(choice.threshold, 4),
                "model_cost": round(choice.expected_cost, 1),
                "flag_nothing_cost": round(baselines["flag_nothing"], 1),
                "best_trivial_cost": round(trivial, 1),
                "saving_vs_trivial_pct": round(
                    100.0 * (trivial - choice.expected_cost) / trivial, 2
                )
                if trivial
                else np.nan,
                "recall": round(choice.recall, 4),
                "flag_rate": round(choice.flag_rate, 4),
            }
        )
    return pd.DataFrame(rows)


def cost_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    costs: CostConfig = COSTS,
    grid: np.ndarray | None = None,
) -> pd.DataFrame:
    """Expected cost across candidate thresholds.

    This table, not the single chosen number, is the honest output of a
    cost-based threshold built on invented costs: it shows how sharp or flat
    the optimum is. A flat curve means the exact threshold hardly matters,
    which is useful to know and invisible from the chosen value alone.
    """
    if grid is None:
        grid = np.round(np.arange(0.01, 1.00, 0.01), 2)

    rows = []
    for threshold in grid:
        tp, fp, fn, tn = confusion_at_threshold(y_true, y_score, float(threshold))
        total = fn * costs.cost_false_negative + fp * costs.cost_false_positive
        flagged = tp + fp
        rows.append(
            {
                "threshold": float(threshold),
                "expected_cost": total,
                "cost_per_order": total / len(y_true),
                "precision": tp / flagged if flagged else np.nan,
                "recall": tp / (tp + fn) if (tp + fn) else np.nan,
                "flag_rate": flagged / len(y_true),
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    costs: CostConfig = COSTS,
) -> ThresholdChoice:
    """Pick the expected-cost-minimising threshold. Validation data only.

    Candidates are the distinct predicted scores rather than a fixed grid, so
    the true optimum cannot fall between grid points. The search is over the
    precision-recall curve's thresholds, which are exactly the points where
    the confusion matrix changes.

    Calling this on test data would make the test score a best case rather
    than an estimate. Stage 3 calls it once, on validation.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    _, _, curve_thresholds = precision_recall_curve(y_true, y_score)
    candidates = np.unique(np.concatenate([curve_thresholds, [0.0, 1.0]]))

    best_threshold = 0.5
    best_cost = np.inf
    for threshold in candidates:
        cost = expected_cost(y_true, y_score, float(threshold), costs)
        if cost < best_cost:
            best_cost = cost
            best_threshold = float(threshold)

    tp, fp, fn, tn = confusion_at_threshold(y_true, y_score, best_threshold)
    flagged = tp + fp
    positives = tp + fn
    return ThresholdChoice(
        threshold=best_threshold,
        expected_cost=float(best_cost),
        cost_per_order=float(best_cost / len(y_true)),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        precision=float(tp / flagged) if flagged else float("nan"),
        recall=float(tp / positives) if positives else float("nan"),
        flag_rate=float(flagged / len(y_true)),
        costs_are_placeholders=costs.is_placeholder,
    )


def evaluate_at_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    costs: CostConfig = COSTS,
) -> ThresholdChoice:
    """Apply a threshold chosen elsewhere and report what it does here.

    The counterpart to `choose_threshold`: this is how the validation-chosen
    threshold is scored on the test set without being re-tuned.
    """
    tp, fp, fn, tn = confusion_at_threshold(y_true, y_score, threshold)
    total = fn * costs.cost_false_negative + fp * costs.cost_false_positive
    flagged = tp + fp
    positives = tp + fn
    return ThresholdChoice(
        threshold=float(threshold),
        expected_cost=float(total),
        cost_per_order=float(total / len(y_true)),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        precision=float(tp / flagged) if flagged else float("nan"),
        recall=float(tp / positives) if positives else float("nan"),
        flag_rate=float(flagged / len(y_true)),
        costs_are_placeholders=costs.is_placeholder,
    )


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def calibration_table(
    y_true: np.ndarray, y_score: np.ndarray, bins: int = 10
) -> pd.DataFrame:
    """Predicted probability against observed frequency, in score bins.

    Equal-width bins on the score, not equal-count: the dashboard plots this
    against the diagonal, and equal-width keeps the x-axis readable. Bins
    with no orders are dropped rather than shown as zero.

    A well-calibrated model sits on the diagonal. It matters here because the
    cost threshold is a cut on the probability: if the model says 0.3 when the
    truth is 0.1, the threshold is acting on a number that does not mean what
    it claims.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(y_score, edges[1:-1], right=False), 0, bins - 1)

    rows = []
    for b in range(bins):
        mask = index == b
        count = int(mask.sum())
        if count == 0:
            continue
        rows.append(
            {
                "bin_low": round(float(edges[b]), 3),
                "bin_high": round(float(edges[b + 1]), 3),
                "orders": count,
                "mean_predicted": round(float(y_score[mask].mean()), 5),
                "observed_rate": round(float(y_true[mask].mean()), 5),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(
    y_true: np.ndarray, y_score: np.ndarray, bins: int = 10
) -> float:
    """Weighted mean gap between predicted and observed, across bins.

    One number summarising the calibration plot: 0 is perfect. Useful for
    comparing a raw model against its calibrated version.
    """
    table = calibration_table(y_true, y_score, bins=bins)
    if table.empty:
        return float("nan")
    weights = table["orders"] / table["orders"].sum()
    gaps = (table["mean_predicted"] - table["observed_rate"]).abs()
    return float((weights * gaps).sum())


# ---------------------------------------------------------------------------
# Reporting bundle
# ---------------------------------------------------------------------------


@dataclass
class SplitEvaluation:
    """Every headline number for one split, with intervals where it counts."""

    split: str
    n_orders: int
    n_positives: int
    prevalence: float
    pr_auc: Interval
    roc_auc: Interval
    brier: float
    ece: float
    no_skill_pr_auc: float
    threshold: ThresholdChoice | None = None
    calibration: pd.DataFrame = field(default_factory=pd.DataFrame)
    cost_baselines: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "split": self.split,
            "n_orders": self.n_orders,
            "n_positives": self.n_positives,
            "prevalence": round(self.prevalence, 5),
            "pr_auc": self.pr_auc.as_dict(),
            "roc_auc": self.roc_auc.as_dict(),
            "brier": round(self.brier, 5),
            "expected_calibration_error": round(self.ece, 5),
            "no_skill_pr_auc": round(self.no_skill_pr_auc, 5),
            "lift_over_no_skill": round(
                self.pr_auc.point / self.no_skill_pr_auc, 3
            )
            if self.no_skill_pr_auc
            else None,
        }
        if self.threshold is not None:
            payload["threshold"] = self.threshold.as_dict()
        if self.cost_baselines:
            payload["cost_baselines"] = {
                k: round(v, 2) for k, v in self.cost_baselines.items()
            }
            if self.threshold is not None:
                trivial = self.cost_baselines["best_trivial"]
                payload["beats_trivial_strategy"] = bool(
                    self.threshold.expected_cost < trivial
                )
                payload["cost_vs_best_trivial"] = round(
                    self.threshold.expected_cost - trivial, 2
                )
        return payload


def evaluate_split(
    split: str,
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float | None = None,
    costs: CostConfig = COSTS,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> SplitEvaluation:
    """Compute the full metric bundle for one split."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    return SplitEvaluation(
        split=split,
        n_orders=len(y_true),
        n_positives=int(y_true.sum()),
        prevalence=float(y_true.mean()),
        pr_auc=bootstrap_interval(pr_auc, y_true, y_score, resamples=resamples),
        roc_auc=bootstrap_interval(roc_auc, y_true, y_score, resamples=resamples),
        brier=brier(y_true, y_score),
        ece=expected_calibration_error(y_true, y_score),
        no_skill_pr_auc=no_skill_pr_auc(y_true),
        threshold=(
            evaluate_at_threshold(y_true, y_score, threshold, costs)
            if threshold is not None
            else None
        ),
        calibration=calibration_table(y_true, y_score),
        cost_baselines=cost_baselines(y_true, costs),
    )
