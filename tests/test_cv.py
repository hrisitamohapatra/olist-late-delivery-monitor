"""Tests for rolling-origin cross-validation.

These matter because the folds are what selection now rests on. A fold that
leaks, or one whose scoring block is empty, would corrupt every comparison
made from it - and, as Stage 3 found out the hard way, a selection design that
looks fine can still pick the wrong model. So the folds are checked for the
properties the design claims: time-ordered, expanding, non-overlapping, and
entirely inside the training window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.cv import (
    FOLD_BOUNDARIES,
    Fold,
    FoldScore,
    calibration_splits,
    make_folds,
    summarise_fold_scores,
    verify_folds_are_time_ordered,
)


@pytest.fixture
def monthly_purchases() -> pd.Series:
    """Two years of orders, 400 per month, so every fold has data."""
    months = pd.date_range("2016-10-01", "2018-03-01", freq="MS")
    stamps = []
    for month in months:
        stamps.extend(pd.date_range(month, periods=400, freq="h"))
    return pd.Series(pd.to_datetime(stamps))


@pytest.fixture
def alternating_target(monthly_purchases: pd.Series) -> pd.Series:
    """One late order in every ten, so prevalence is never zero."""
    return pd.Series((np.arange(len(monthly_purchases)) % 10 == 0).astype(int))


class TestMakeFolds:
    def test_it_builds_a_fold_for_each_boundary_pair(
        self, monthly_purchases: pd.Series, alternating_target: pd.Series
    ) -> None:
        folds = make_folds(monthly_purchases, alternating_target)
        assert len(folds) == len(FOLD_BOUNDARIES)

    def test_training_data_always_precedes_the_scoring_block(
        self, monthly_purchases: pd.Series, alternating_target: pd.Series
    ) -> None:
        """The guarantee the whole design depends on."""
        folds = make_folds(monthly_purchases, alternating_target)
        purchase = monthly_purchases.to_numpy()

        for train_positions, valid_positions, _ in folds:
            assert purchase[train_positions].max() < purchase[valid_positions].min()

    def test_the_origin_expands_fold_by_fold(
        self, monthly_purchases: pd.Series, alternating_target: pd.Series
    ) -> None:
        """Expanding, not sliding: later folds train on more history, which
        is what actually happens as a project accumulates data."""
        folds = make_folds(monthly_purchases, alternating_target)
        sizes = [len(train) for train, _, _ in folds]
        assert sizes == sorted(sizes)
        assert sizes[0] < sizes[-1]

    def test_scoring_blocks_do_not_overlap(
        self, monthly_purchases: pd.Series, alternating_target: pd.Series
    ) -> None:
        """Overlapping blocks would double-count periods and correlate the
        folds, making the mean look more reliable than it is."""
        folds = make_folds(monthly_purchases, alternating_target)
        seen: set[int] = set()
        for _, valid_positions, _ in folds:
            positions = set(valid_positions.tolist())
            assert not (positions & seen)
            seen |= positions

    def test_an_order_is_never_in_both_sides_of_one_fold(
        self, monthly_purchases: pd.Series, alternating_target: pd.Series
    ) -> None:
        folds = make_folds(monthly_purchases, alternating_target)
        for train_positions, valid_positions, _ in folds:
            assert not (set(train_positions.tolist()) & set(valid_positions.tolist()))

    def test_positions_are_positional_not_label_based(
        self, alternating_target: pd.Series
    ) -> None:
        """Callers slice both DataFrames and numpy target arrays with these.

        If they were label indices, a non-default index would silently
        misalign the features from the labels.
        """
        purchases = pd.Series(
            pd.to_datetime(
                ["2017-01-01"] * 3000 + ["2017-08-01"] * 500 + ["2017-10-01"] * 500
            ),
            index=range(10_000, 14_000),
        )
        target = pd.Series(
            (np.arange(4000) % 5 == 0).astype(int), index=range(10_000, 14_000)
        )

        folds = make_folds(purchases, target)

        for train_positions, valid_positions, _ in folds:
            assert train_positions.max() < len(purchases)
            assert valid_positions.max() < len(purchases)

    def test_a_fold_with_too_little_training_data_is_skipped(self) -> None:
        """A fold that cannot fit anything must not contribute to the mean.

        Only 100 orders exist before July 2017, so fold 1 (which would train
        on them) is dropped while the later, larger folds survive. This is
        why the real data starts at fold 1 in July 2017 rather than in 2016:
        267 orders is not a training set.
        """
        early = pd.date_range("2017-06-01", periods=100, freq="h")
        later = []
        for month in pd.date_range("2017-07-01", "2018-03-01", freq="MS"):
            later.extend(pd.date_range(month, periods=1_500, freq="20min"))

        purchases = pd.Series(pd.to_datetime(list(early) + later))
        target = pd.Series((np.arange(len(purchases)) % 8 == 0).astype(int))

        folds = make_folds(purchases, target, min_train_rows=2_000)

        assert all(fold.train_rows >= 2_000 for _, _, fold in folds)
        assert 1 not in [fold.index for _, _, fold in folds]
        assert len(folds) == len(FOLD_BOUNDARIES) - 1

    def test_no_usable_fold_raises_rather_than_returning_nothing(self) -> None:
        purchases = pd.Series(pd.to_datetime(["2016-10-01"] * 10))
        with pytest.raises(ValueError, match="no usable folds"):
            make_folds(purchases, pd.Series([0] * 10))

    def test_fold_metadata_describes_the_scoring_block(
        self, monthly_purchases: pd.Series, alternating_target: pd.Series
    ) -> None:
        folds = make_folds(monthly_purchases, alternating_target)
        _, valid_positions, fold = folds[0]

        assert fold.valid_rows == len(valid_positions)
        assert fold.valid_positives == int(
            alternating_target.to_numpy()[valid_positions].sum()
        )
        assert 0.0 < fold.valid_prevalence < 1.0

    def test_folds_stay_inside_the_training_window(
        self, monthly_purchases: pd.Series, alternating_target: pd.Series
    ) -> None:
        """Nothing may be read from validation or test. The last boundary
        ends at 2018-04-01, which is exactly the train cutoff.
        """
        from src.config import SPLIT

        folds = make_folds(monthly_purchases, alternating_target)
        purchase = monthly_purchases.to_numpy()
        train_end = np.datetime64(pd.Timestamp(str(SPLIT.train_end)))

        for _, valid_positions, _ in folds:
            assert purchase[valid_positions].max() < train_end


class TestVerifyFoldsAreTimeOrdered:
    def test_correct_folds_pass(
        self, monthly_purchases: pd.Series, alternating_target: pd.Series
    ) -> None:
        folds = make_folds(monthly_purchases, alternating_target)
        verify_folds_are_time_ordered(monthly_purchases, folds)

    def test_a_leaking_fold_is_caught(self, monthly_purchases: pd.Series) -> None:
        """Hand-built leak: training positions that include a later order.

        This is the failure the check exists for, and it is invisible in the
        metrics because leakage only ever improves them.
        """
        purchase = monthly_purchases
        leaking = [
            (
                np.array([0, len(purchase) - 1]),  # includes the very last order
                np.array([5, 6, 7]),
                Fold(
                    index=1,
                    origin="2017-01-01",
                    end="2017-03-01",
                    train_rows=2,
                    valid_rows=3,
                    valid_positives=1,
                    valid_prevalence=0.33,
                ),
            )
        ]

        with pytest.raises(ValueError, match="leaks"):
            verify_folds_are_time_ordered(purchase, leaking)


class TestCalibrationSplits:
    def test_it_yields_sklearn_shaped_pairs(
        self, monthly_purchases: pd.Series
    ) -> None:
        splits = calibration_splits(monthly_purchases)
        assert len(splits) == len(FOLD_BOUNDARIES)
        for train_positions, valid_positions in splits:
            assert isinstance(train_positions, np.ndarray)
            assert isinstance(valid_positions, np.ndarray)

    def test_the_splits_match_the_folds(
        self, monthly_purchases: pd.Series, alternating_target: pd.Series
    ) -> None:
        folds = make_folds(monthly_purchases, alternating_target)
        splits = calibration_splits(monthly_purchases)

        for (fold_train, fold_valid, _), (split_train, split_valid) in zip(
            folds, splits, strict=True
        ):
            assert np.array_equal(fold_train, split_train)
            assert np.array_equal(fold_valid, split_valid)


class TestLiftAndAggregation:
    def test_lift_divides_pr_auc_by_the_folds_prevalence(self) -> None:
        """Why lift rather than raw PR-AUC.

        Two folds, identical skill relative to their base rates: PR-AUC 0.05
        at 2.5% prevalence and 0.20 at 10%. Raw PR-AUC says the second is four
        times better; lift correctly says they are the same.
        """
        easy = Fold(1, "2017-07-01", "2017-09-01", 100, 100, 10, 0.10)
        hard = Fold(2, "2017-09-01", "2017-11-01", 100, 100, 3, 0.025)

        on_easy = FoldScore(fold=easy, pr_auc=0.20, roc_auc=0.7)
        on_hard = FoldScore(fold=hard, pr_auc=0.05, roc_auc=0.7)

        assert on_easy.lift == pytest.approx(2.0)
        assert on_hard.lift == pytest.approx(2.0)

    def test_summary_reports_mean_worst_and_spread(self) -> None:
        folds = [
            Fold(i, "2017-07-01", "2017-09-01", 100, 100, 10, 0.10)
            for i in range(1, 4)
        ]
        scores = [
            FoldScore(fold=folds[0], pr_auc=0.30, roc_auc=0.72),
            FoldScore(fold=folds[1], pr_auc=0.20, roc_auc=0.68),
            FoldScore(fold=folds[2], pr_auc=0.10, roc_auc=0.61),
        ]

        summary = summarise_fold_scores(scores)

        assert summary["mean_lift"] == pytest.approx(2.0)
        assert summary["worst_lift"] == pytest.approx(1.0)
        assert summary["std_lift"] > 0
        assert summary["folds"] == 3

    def test_worst_lift_exposes_an_inconsistent_candidate(self) -> None:
        """Two candidates with the same mean, different reliability.

        The tie-breaker exists because a model that is strong on average but
        poor in the hardest period is the wrong one to deploy into a drifting
        world.
        """
        fold = Fold(1, "2017-07-01", "2017-09-01", 100, 100, 10, 0.10)
        steady = [FoldScore(fold, 0.20, 0.7), FoldScore(fold, 0.20, 0.7)]
        erratic = [FoldScore(fold, 0.35, 0.7), FoldScore(fold, 0.05, 0.7)]

        steady_summary = summarise_fold_scores(steady)
        erratic_summary = summarise_fold_scores(erratic)

        assert steady_summary["mean_lift"] == pytest.approx(
            erratic_summary["mean_lift"]
        )
        assert steady_summary["worst_lift"] > erratic_summary["worst_lift"]
