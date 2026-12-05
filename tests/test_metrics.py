"""Tests for the evaluation logic.

A bug here would not crash anything - it would just quietly report a better
number than the truth, which is the worst kind of bug a project like this can
have. So the tests pin the metrics to cases whose answers are known by hand.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config import CostConfig
from src.metrics import (
    bootstrap_interval,
    calibration_table,
    choose_threshold,
    confusion_at_threshold,
    cost_baselines,
    cost_curve,
    evaluate_at_threshold,
    evaluate_split,
    expected_calibration_error,
    expected_cost,
    no_skill_pr_auc,
    pr_auc,
    roc_auc,
)

COSTS_4_TO_1 = CostConfig(cost_false_negative=20.0, cost_false_positive=5.0)


class TestPointMetrics:
    def test_perfect_ranking_scores_one(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.1, 0.2, 0.8, 0.9])
        assert pr_auc(y_true, y_score) == pytest.approx(1.0)
        assert roc_auc(y_true, y_score) == pytest.approx(1.0)

    def test_reversed_ranking_scores_badly(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.9, 0.8, 0.2, 0.1])
        assert roc_auc(y_true, y_score) == pytest.approx(0.0)
        assert pr_auc(y_true, y_score) < 0.6

    def test_no_skill_pr_auc_is_the_prevalence(self) -> None:
        """The floor PR-AUC must be compared against, and the reason a
        PR-AUC of 0.05 can still be three times better than guessing."""
        y_true = np.array([0] * 95 + [1] * 5)
        assert no_skill_pr_auc(y_true) == pytest.approx(0.05)

    def test_a_constant_predictor_scores_about_the_prevalence(self) -> None:
        rng = np.random.default_rng(0)
        y_true = (rng.random(4000) < 0.05).astype(int)
        constant = np.full(4000, 0.05)
        assert pr_auc(y_true, constant) == pytest.approx(y_true.mean(), abs=0.01)


class TestBootstrapInterval:
    def test_the_point_estimate_lies_inside_the_interval(self) -> None:
        rng = np.random.default_rng(1)
        y_true = (rng.random(2000) < 0.1).astype(int)
        y_score = rng.random(2000) * 0.5 + y_true * 0.3

        interval = bootstrap_interval(pr_auc, y_true, y_score, resamples=200)

        assert interval.low <= interval.point <= interval.high

    def test_the_interval_is_deterministic_for_a_fixed_seed(self) -> None:
        """Reported numbers must be reproducible, not re-rolled each run."""
        rng = np.random.default_rng(2)
        y_true = (rng.random(500) < 0.2).astype(int)
        y_score = rng.random(500)

        first = bootstrap_interval(pr_auc, y_true, y_score, resamples=100, seed=7)
        second = bootstrap_interval(pr_auc, y_true, y_score, resamples=100, seed=7)

        assert first.low == second.low
        assert first.high == second.high

    def test_a_smaller_sample_gives_a_wider_interval(self) -> None:
        """The property that makes the 279-positive test window honest.

        Fewer positives must visibly widen the interval, or the interval is
        not doing its job.
        """
        rng = np.random.default_rng(3)
        big_true = (rng.random(8000) < 0.1).astype(int)
        big_score = rng.random(8000) * 0.5 + big_true * 0.3

        small_true = big_true[:400]
        small_score = big_score[:400]

        wide = bootstrap_interval(pr_auc, small_true, small_score, resamples=300)
        narrow = bootstrap_interval(pr_auc, big_true, big_score, resamples=300)

        assert (wide.high - wide.low) > (narrow.high - narrow.low)

    def test_single_class_draws_are_discarded_not_counted_as_zero(self) -> None:
        """With very few positives most draws are degenerate.

        Scoring them as 0 would drag the lower bound to nonsense, so they are
        skipped and the survivor count is reported.
        """
        y_true = np.array([0] * 60 + [1, 1])
        y_score = np.concatenate([np.linspace(0, 0.5, 60), [0.9, 0.95]])

        interval = bootstrap_interval(pr_auc, y_true, y_score, resamples=200)

        assert interval.resamples_used <= 200
        assert interval.resamples_used > 0
        assert interval.low > 0.0

    def test_a_sample_with_no_positives_raises(self) -> None:
        with pytest.raises(ValueError, match="too few positives"):
            bootstrap_interval(pr_auc, np.zeros(50), np.random.random(50))


class TestConfusionAndCost:
    def test_confusion_counts_at_a_threshold(self) -> None:
        y_true = np.array([1, 1, 0, 0])
        y_score = np.array([0.9, 0.4, 0.8, 0.1])

        tp, fp, fn, tn = confusion_at_threshold(y_true, y_score, 0.5)

        assert (tp, fp, fn, tn) == (1, 1, 1, 1)

    def test_the_threshold_is_inclusive(self) -> None:
        """A score exactly at the threshold counts as flagged."""
        tp, _, fn, _ = confusion_at_threshold(np.array([1]), np.array([0.5]), 0.5)
        assert (tp, fn) == (1, 0)

    def test_expected_cost_weights_misses_four_times_a_false_alarm(self) -> None:
        y_true = np.array([1, 1, 0, 0])
        y_score = np.array([0.9, 0.4, 0.8, 0.1])

        # One FN at 20 and one FP at 5.
        assert expected_cost(y_true, y_score, 0.5, COSTS_4_TO_1) == pytest.approx(25.0)

    def test_flagging_nothing_costs_only_false_negatives(self) -> None:
        y_true = np.array([1, 1, 0, 0, 0])
        baselines = cost_baselines(y_true, COSTS_4_TO_1)
        assert baselines["flag_nothing"] == pytest.approx(40.0)

    def test_flagging_everything_costs_only_false_positives(self) -> None:
        y_true = np.array([1, 1, 0, 0, 0])
        baselines = cost_baselines(y_true, COSTS_4_TO_1)
        assert baselines["flag_everything"] == pytest.approx(15.0)

    def test_best_trivial_is_the_cheaper_of_the_two(self) -> None:
        """The yardstick a threshold has to beat to be worth acting on.

        This is the comparison that revealed the model's chosen threshold
        costs more than doing nothing on the test window.
        """
        y_true = np.array([1, 1, 0, 0, 0])
        baselines = cost_baselines(y_true, COSTS_4_TO_1)
        assert baselines["best_trivial"] == pytest.approx(15.0)


class TestChooseThreshold:
    def test_it_finds_the_cost_minimising_cut(self) -> None:
        """A clean separation: the optimum should split the two groups."""
        y_true = np.array([0] * 50 + [1] * 10)
        y_score = np.concatenate([np.full(50, 0.1), np.full(10, 0.9)])

        choice = choose_threshold(y_true, y_score, COSTS_4_TO_1)

        assert 0.1 < choice.threshold <= 0.9
        assert choice.expected_cost == pytest.approx(0.0)
        assert choice.recall == pytest.approx(1.0)
        assert choice.precision == pytest.approx(1.0)

    def test_it_never_returns_a_worse_cost_than_flagging_nothing_on_the_same_data(
        self,
    ) -> None:
        """On the data it is chosen on, the optimum is at least as good as
        the trivial strategies. (That guarantee does *not* carry to other
        data, which is the whole point of also reporting the baselines.)"""
        rng = np.random.default_rng(4)
        y_true = (rng.random(2000) < 0.07).astype(int)
        y_score = rng.random(2000) * 0.4 + y_true * 0.2

        choice = choose_threshold(y_true, y_score, COSTS_4_TO_1)
        baselines = cost_baselines(y_true, COSTS_4_TO_1)

        assert choice.expected_cost <= baselines["best_trivial"] + 1e-9

    def test_a_higher_miss_cost_lowers_the_threshold(self) -> None:
        """More expensive misses should make the model flag more readily.

        If this inverted, the cost model would be wired backwards.
        """
        rng = np.random.default_rng(5)
        y_true = (rng.random(3000) < 0.1).astype(int)
        y_score = rng.random(3000) * 0.5 + y_true * 0.25

        cheap_miss = choose_threshold(
            y_true, y_score, CostConfig(cost_false_negative=6.0, cost_false_positive=5.0)
        )
        costly_miss = choose_threshold(
            y_true, y_score, CostConfig(cost_false_negative=100.0, cost_false_positive=5.0)
        )

        assert costly_miss.threshold < cheap_miss.threshold
        assert costly_miss.flag_rate > cheap_miss.flag_rate

    def test_placeholder_flag_is_carried_through(self) -> None:
        """Every reported threshold must admit the costs are invented."""
        y_true = np.array([0] * 20 + [1] * 5)
        y_score = np.concatenate([np.full(20, 0.2), np.full(5, 0.8)])
        assert choose_threshold(y_true, y_score).costs_are_placeholders is True


class TestBayesThresholdAndSensitivity:
    def test_the_bayes_threshold_is_the_cost_ratio_formula(self) -> None:
        """c_FP / (c_FP + c_FN). At the assumed 20/5 placeholders, 0.20.

        One line that explains most of this project's cost findings: an order
        must exceed 20% true risk before intervening pays, and in a 2.28%-late
        population very few do.
        """
        from src.metrics import bayes_threshold

        assert bayes_threshold(COSTS_4_TO_1) == pytest.approx(0.20)
        assert bayes_threshold(
            CostConfig(cost_false_negative=9.0, cost_false_positive=1.0)
        ) == pytest.approx(0.10)

    def test_a_costlier_miss_lowers_the_bayes_threshold(self) -> None:
        from src.metrics import bayes_threshold

        cheap = bayes_threshold(CostConfig(cost_false_negative=2.0, cost_false_positive=1.0))
        dear = bayes_threshold(CostConfig(cost_false_negative=50.0, cost_false_positive=1.0))
        assert dear < cheap

    def test_sensitivity_sweep_covers_every_requested_ratio(self) -> None:
        from src.metrics import cost_ratio_sensitivity

        rng = np.random.default_rng(21)
        y_true = (rng.random(3000) < 0.06).astype(int)
        y_score = rng.random(3000) * 0.5 + y_true * 0.2

        table = cost_ratio_sensitivity(y_true, y_score, ratios=(2.0, 4.0, 10.0))

        assert list(table["cost_ratio"]) == [2.0, 4.0, 10.0]
        assert (table["saving_vs_trivial_pct"] >= -1e-9).all()

    def test_the_saving_grows_as_misses_get_more_expensive(self) -> None:
        """The shape that makes an invented cost ratio honest to report.

        Replacing one expected-cost figure with a curve says "here is when
        this becomes worth acting on", which survives the costs being guesses.
        """
        from src.metrics import cost_ratio_sensitivity

        rng = np.random.default_rng(22)
        y_true = (rng.random(4000) < 0.05).astype(int)
        y_score = rng.random(4000) * 0.4 + y_true * 0.3

        table = cost_ratio_sensitivity(y_true, y_score, ratios=(2.0, 10.0))
        cheap, dear = table.iloc[0], table.iloc[1]

        assert dear["saving_vs_trivial_pct"] >= cheap["saving_vs_trivial_pct"]
        assert dear["recall"] >= cheap["recall"]

    def test_at_a_low_ratio_the_optimum_can_be_to_do_nothing(self) -> None:
        """With misses barely costlier than false alarms, a weak model should
        decline to act - and the sweep should show a 0% saving rather than
        pretending otherwise."""
        from src.metrics import cost_ratio_sensitivity

        rng = np.random.default_rng(23)
        y_true = (rng.random(2000) < 0.03).astype(int)
        y_score = rng.random(2000)  # pure noise: no skill at all

        table = cost_ratio_sensitivity(y_true, y_score, ratios=(1.0,))

        assert table.iloc[0]["saving_vs_trivial_pct"] == pytest.approx(0.0, abs=0.01)


class TestEvaluateAtThreshold:
    def test_it_applies_a_given_threshold_without_retuning(self) -> None:
        """How the validation-chosen cut is scored on test.

        The returned threshold must be exactly the one passed in - if this
        function re-optimised, the test score would silently become a best
        case.
        """
        y_true = np.array([0] * 40 + [1] * 10)
        y_score = np.concatenate([np.full(40, 0.3), np.full(10, 0.6)])

        applied = evaluate_at_threshold(y_true, y_score, 0.95, COSTS_4_TO_1)

        assert applied.threshold == 0.95
        assert applied.true_positives == 0
        assert applied.false_negatives == 10


class TestCostCurve:
    def test_the_curve_spans_the_threshold_range(self) -> None:
        rng = np.random.default_rng(6)
        y_true = (rng.random(800) < 0.1).astype(int)
        y_score = rng.random(800)

        curve = cost_curve(y_true, y_score, COSTS_4_TO_1)

        assert curve["threshold"].min() <= 0.02
        assert curve["threshold"].max() >= 0.98
        assert (curve["flag_rate"] <= 1.0).all()

    def test_flag_rate_falls_as_the_threshold_rises(self) -> None:
        rng = np.random.default_rng(7)
        y_true = (rng.random(800) < 0.1).astype(int)
        y_score = rng.random(800)

        curve = cost_curve(y_true, y_score, COSTS_4_TO_1)
        flag_rates = curve["flag_rate"].to_numpy()

        assert (np.diff(flag_rates) <= 1e-12).all()


class TestCalibration:
    def test_a_perfectly_calibrated_model_has_near_zero_error(self) -> None:
        rng = np.random.default_rng(8)
        probabilities = rng.random(40000)
        outcomes = (rng.random(40000) < probabilities).astype(int)

        assert expected_calibration_error(outcomes, probabilities) < 0.02

    def test_a_systematically_overconfident_model_shows_error(self) -> None:
        """The failure actually observed on the test window: predictions
        around 0.14 where the real rate is 0.04."""
        y_score = np.full(2000, 0.40)
        y_true = np.zeros(2000, dtype=int)
        y_true[:200] = 1  # true rate 0.10, predicted 0.40

        assert expected_calibration_error(y_true, y_score) == pytest.approx(0.30, abs=0.01)

    def test_the_table_reports_predicted_against_observed(self) -> None:
        y_score = np.concatenate([np.full(100, 0.05), np.full(100, 0.95)])
        y_true = np.concatenate([np.zeros(100), np.ones(100)]).astype(int)

        table = calibration_table(y_true, y_score, bins=10)

        assert len(table) == 2
        assert table.iloc[0]["observed_rate"] == pytest.approx(0.0)
        assert table.iloc[-1]["observed_rate"] == pytest.approx(1.0)

    def test_empty_bins_are_omitted_not_shown_as_zero(self) -> None:
        y_score = np.full(50, 0.55)
        y_true = np.zeros(50, dtype=int)
        table = calibration_table(y_true, y_score, bins=10)
        assert len(table) == 1


class TestEvaluateSplit:
    def test_it_bundles_everything_needed_for_a_report(self) -> None:
        rng = np.random.default_rng(9)
        y_true = (rng.random(3000) < 0.06).astype(int)
        y_score = rng.random(3000) * 0.5 + y_true * 0.25

        evaluation = evaluate_split(
            "valid", y_true, y_score, threshold=0.3, resamples=100
        )
        payload = evaluation.as_dict()

        assert payload["split"] == "valid"
        assert payload["n_positives"] == int(y_true.sum())
        assert "pr_auc" in payload and "ci_low" in payload["pr_auc"]
        assert "threshold" in payload
        assert "cost_baselines" in payload
        assert "beats_trivial_strategy" in payload

    def test_lift_over_no_skill_is_reported(self) -> None:
        """PR-AUC alone is unreadable without the prevalence beside it."""
        rng = np.random.default_rng(10)
        y_true = (rng.random(2000) < 0.05).astype(int)
        y_score = rng.random(2000) * 0.4 + y_true * 0.4

        payload = evaluate_split("test", y_true, y_score, resamples=100).as_dict()

        assert payload["lift_over_no_skill"] > 1.0
