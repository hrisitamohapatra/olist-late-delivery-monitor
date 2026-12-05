"""Tests for the time-based split.

The mistake these exist to prevent would invalidate every number in the
project: a training order dated after a validation or test order. It is easy
to introduce by accident (one `sort_values` forgotten, one boundary
inclusive where it should be exclusive) and impossible to notice from the
metrics, because the metrics only get better.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.splits import EXCLUDED, TEST, TRAIN, VALID, TimeSplit, verify_no_overlap


@pytest.fixture
def split() -> TimeSplit:
    return TimeSplit(train_end="2018-04-01", valid_end="2018-06-01", test_end="2018-08-01")


@pytest.fixture
def purchases() -> pd.Series:
    """One order in each window, plus both sides of every boundary."""
    return pd.Series(
        pd.to_datetime(
            [
                "2017-01-15 10:00:00",  # train
                "2018-03-31 23:59:59",  # train, last instant
                "2018-04-01 00:00:00",  # valid, first instant
                "2018-05-20 12:00:00",  # valid
                "2018-06-01 00:00:00",  # test, first instant
                "2018-07-31 23:59:59",  # test, last instant
                "2018-08-15 09:00:00",  # beyond the test window
            ]
        )
    )


class TestAssign:
    def test_each_order_lands_in_the_expected_window(
        self, split: TimeSplit, purchases: pd.Series
    ) -> None:
        assert list(split.assign(purchases)) == [
            TRAIN,
            TRAIN,
            VALID,
            VALID,
            TEST,
            TEST,
            EXCLUDED,
        ]

    def test_boundaries_are_left_inclusive_and_right_exclusive(
        self, split: TimeSplit, purchases: pd.Series
    ) -> None:
        """A cutoff date belongs to the window it opens, not the one it closes.

        Without a fixed convention an order exactly on the cutoff could land
        in both windows or neither.
        """
        labels = split.assign(purchases)
        assert labels.iloc[1] == TRAIN  # 2018-03-31 23:59:59
        assert labels.iloc[2] == VALID  # 2018-04-01 00:00:00 exactly

    def test_every_order_gets_exactly_one_label(
        self, split: TimeSplit, purchases: pd.Series
    ) -> None:
        labels = split.assign(purchases)
        assert len(labels) == len(purchases)
        assert labels.notna().all()

    def test_the_result_keeps_the_input_index(self, split: TimeSplit) -> None:
        purchases = pd.Series(
            pd.to_datetime(["2017-01-01", "2018-05-01"]), index=[11, 22]
        )
        assert list(split.assign(purchases).index) == [11, 22]

    def test_assignment_is_deterministic(
        self, split: TimeSplit, purchases: pd.Series
    ) -> None:
        """No randomness: the same input must always give the same split."""
        assert list(split.assign(purchases)) == list(split.assign(purchases))


class TestCutoffValidation:
    def test_out_of_order_cutoffs_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="increase in time"):
            TimeSplit(train_end="2018-06-01", valid_end="2018-04-01", test_end="2018-08-01")

    def test_equal_cutoffs_are_allowed_but_give_an_empty_window(self) -> None:
        """Equal bounds are not a programming error, just an empty window."""
        split = TimeSplit("2018-04-01", "2018-04-01", "2018-08-01")
        purchases = pd.Series(pd.to_datetime(["2018-05-01"]))
        assert split.assign(purchases).iloc[0] == TEST


class TestNoOverlap:
    def test_a_correct_split_passes(
        self, split: TimeSplit, purchases: pd.Series
    ) -> None:
        verify_no_overlap(split, purchases)  # must not raise

    def test_train_never_reaches_past_validation(
        self, split: TimeSplit, purchases: pd.Series
    ) -> None:
        labels = split.assign(purchases)
        latest_train = purchases[labels == TRAIN].max()
        earliest_valid = purchases[labels == VALID].min()
        assert latest_train < earliest_valid

    def test_validation_never_reaches_past_test(
        self, split: TimeSplit, purchases: pd.Series
    ) -> None:
        labels = split.assign(purchases)
        assert purchases[labels == VALID].max() < purchases[labels == TEST].min()


class TestSummarise:
    def test_counts_shares_and_late_rates_are_reported(
        self, split: TimeSplit, purchases: pd.Series
    ) -> None:
        target = pd.Series([0, 1, 0, 0, 1, 1, 0])
        summary = split.summarise(purchases, target)

        train_row = summary.loc[summary["split"] == TRAIN].iloc[0]
        assert train_row["orders"] == 2
        assert train_row["late_orders"] == 1
        assert train_row["late_rate_pct"] == 50.0

    def test_shares_add_up_to_one_hundred_percent(
        self, split: TimeSplit, purchases: pd.Series
    ) -> None:
        target = pd.Series([0] * len(purchases))
        summary = split.summarise(purchases, target)
        assert summary["share_pct"].sum() == pytest.approx(100.0, abs=0.2)

    def test_windows_are_reported_in_time_order(
        self, split: TimeSplit, purchases: pd.Series
    ) -> None:
        """Train first, then valid, test, excluded - so the table reads
        chronologically rather than alphabetically."""
        target = pd.Series([0] * len(purchases))
        summary = split.summarise(purchases, target)
        assert list(summary["split"]) == [TRAIN, VALID, TEST, EXCLUDED]

    def test_first_and_last_purchase_bound_each_window(
        self, split: TimeSplit, purchases: pd.Series
    ) -> None:
        target = pd.Series([0] * len(purchases))
        summary = split.summarise(purchases, target).set_index("split")
        assert summary.loc[TRAIN, "last_purchase"] < summary.loc[VALID, "first_purchase"]
        assert summary.loc[VALID, "last_purchase"] < summary.loc[TEST, "first_purchase"]
