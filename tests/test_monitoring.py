"""Tests for Stage 5: drift, label-delayed performance, and the triggers.

Everything here runs on synthetic data or on the committed aggregate JSON.
Nothing reads data/raw/, so the whole file runs in CI.

The tests worth reading rather than counting are:

* `TestShiftedBatch` - proof the drift detector actually fires. An alarm that
  has never been shown to go off is not evidence of anything.
* `TestLabelDelayBias` - proof the as-of view is biased towards fast
  deliveries, and that the bias is measured and warned about rather than
  asserted in a docstring.
* `TestTriggerTotality` - proof that a rule which cannot be checked is
  reported as skipped, not as passed. This is how a monitor comes to look
  green while measuring nothing.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from monitoring.drift import (
    EXPECTED_BY_CONSTRUCTION,
    KS_ALPHA,
    PSI_MAJOR,
    PSI_MODERATE,
    drift_summary,
    feature_drift,
    frame_drift,
    is_categorical_like,
    ks_test,
    numeric_bin_edges,
    psi_categorical,
    psi_from_shares,
    psi_numeric,
    score_drift,
    watchable,
)
from monitoring.performance import (
    MIN_POSITIVES_FOR_METRIC,
    Batch,
    batch_performance,
    label_delay_days,
    label_known_at,
    label_timing_summary,
    monthly_batches,
    performance_summary,
    rolling_performance,
)
from monitoring.replay import (
    SHIFT_DESCRIPTION,
    _jsonable,
    shift_batch,
)
from monitoring.triggers import (
    CALIBRATION_RATIO_HIGH,
    ECE_BOUND_RECALIBRATE,
    LIFT_FLOOR_RETRAIN,
    MIN_LABEL_COVERAGE_TO_ACT,
    PREVALENCE_RATIO_BOUND,
    RULES,
    SCORE_PSI_BOUND,
    decide,
    evaluate_triggers,
    rules_as_dicts,
)
from src.config import MONITORING_OUTPUTS, RANDOM_SEED

RNG = np.random.default_rng(RANDOM_SEED)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def reference_numeric() -> pd.Series:
    """A stable reference sample: standard normal, 4,000 values."""
    return pd.Series(np.random.default_rng(1).normal(size=4_000), name="feature")


@pytest.fixture
def reference_frame() -> pd.DataFrame:
    """A small feature frame with a numeric, a categorical and a calendar column."""
    rng = np.random.default_rng(7)
    size = 2_000
    return pd.DataFrame(
        {
            "promised_days": rng.normal(24.0, 5.0, size=size),
            "customer_state": pd.Categorical(
                rng.choice(["SP", "RJ", "MG", "BA"], size=size, p=[0.6, 0.2, 0.15, 0.05])
            ),
            "purchase_month": rng.integers(1, 13, size=size).astype("float64"),
        }
    )


def _month_meta(
    n_on_time: int,
    n_late: int,
    on_time_delay_days: int,
    late_delay_days: int,
    month: str = "2018-04",
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Build one month of synthetic orders with controllable delivery delays.

    Returns (meta, y, scores). Scores are deliberately informative - late
    orders score higher - so the ranking metrics are computable.
    """
    purchase = pd.Timestamp(f"{month}-10")
    rows = []
    labels = []
    scores = []

    for _ in range(n_on_time):
        rows.append(
            {
                "order_purchase_timestamp": purchase,
                "order_delivered_customer_date": purchase
                + pd.Timedelta(days=on_time_delay_days),
            }
        )
        labels.append(0)
        scores.append(0.10)

    for _ in range(n_late):
        rows.append(
            {
                "order_purchase_timestamp": purchase,
                "order_delivered_customer_date": purchase
                + pd.Timedelta(days=late_delay_days),
            }
        )
        labels.append(1)
        scores.append(0.80)

    meta = pd.DataFrame(rows)
    return meta, pd.Series(labels, name="is_late"), pd.Series(scores, name="score")


# ---------------------------------------------------------------------------
# PSI mechanics
# ---------------------------------------------------------------------------


class TestPsiMechanics:
    def test_identical_shares_give_zero(self) -> None:
        shares = np.array([0.2, 0.3, 0.5])
        assert psi_from_shares(shares, shares) == pytest.approx(0.0, abs=1e-12)

    def test_psi_is_symmetric(self) -> None:
        left = np.array([0.1, 0.4, 0.5])
        right = np.array([0.3, 0.3, 0.4])
        assert psi_from_shares(left, right) == pytest.approx(
            psi_from_shares(right, left)
        )

    def test_psi_is_never_negative(self) -> None:
        for _ in range(50):
            left = RNG.dirichlet(np.ones(6))
            right = RNG.dirichlet(np.ones(6))
            assert psi_from_shares(left, right) >= -1e-12

    def test_emptied_bin_gives_a_large_but_finite_psi(self) -> None:
        """An emptied bin is floored, not left infinite.

        PSI contains ln(actual/expected), which diverges when a bin empties.
        That is a true observation but an unchartable metric, so the share is
        floored - and the result must still be unmistakably large.
        """
        value = psi_from_shares(np.array([0.5, 0.5]), np.array([1.0, 0.0]))
        assert np.isfinite(value)
        assert value > PSI_MAJOR * 10


class TestBinEdges:
    def test_outer_edges_are_infinite(self, reference_numeric: pd.Series) -> None:
        """Values beyond the training range must land in a bin, not vanish.

        A value outside everything seen in training is exactly the drift
        worth catching, so it cannot be allowed to fall outside every bin.
        """
        edges = numeric_bin_edges(reference_numeric)
        assert edges[0] == -np.inf
        assert edges[-1] == np.inf

    def test_duplicate_edges_are_collapsed(self) -> None:
        """A feature with three distinct values cannot support ten bins."""
        lumpy = pd.Series([1.0] * 900 + [2.0] * 50 + [3.0] * 50)
        edges = numeric_bin_edges(lumpy, bins=10)
        assert len(edges) < 11
        assert len(np.unique(edges)) == len(edges)

    def test_constant_column_returns_no_edges(self) -> None:
        assert numeric_bin_edges(pd.Series([5.0] * 100)).size == 0

    def test_all_null_column_returns_no_edges(self) -> None:
        assert numeric_bin_edges(pd.Series([np.nan] * 100)).size == 0


class TestNumericPsi:
    def test_same_distribution_is_stable(self, reference_numeric: pd.Series) -> None:
        current = pd.Series(np.random.default_rng(2).normal(size=4_000))
        value, _ = psi_numeric(reference_numeric, current)
        assert value < PSI_MODERATE

    def test_shifted_distribution_is_major(self, reference_numeric: pd.Series) -> None:
        current = pd.Series(np.random.default_rng(3).normal(loc=1.5, size=4_000))
        value, _ = psi_numeric(reference_numeric, current)
        assert value >= PSI_MAJOR

    def test_constant_reference_cannot_drift(self) -> None:
        """No bins means no measurement, reported as 0.0 rather than an error."""
        value, table = psi_numeric(pd.Series([1.0] * 500), pd.Series([99.0] * 500))
        assert value == 0.0
        assert table.empty

    def test_missing_values_are_counted_as_a_bin(
        self, reference_numeric: pd.Series
    ) -> None:
        """A feature that stops arriving is drift, and must be detected.

        This is the Stage 4 case: `distance_km` is optional at the API, so a
        caller silently dropping it is a realistic failure. Were nulls
        dropped before measuring, the remaining values would look identical
        and the PSI would be ~0.
        """
        half_null = reference_numeric.copy()
        half_null.iloc[:2_000] = np.nan
        value, _ = psi_numeric(reference_numeric, half_null)
        assert value >= PSI_MAJOR


class TestCategoricalPsi:
    def test_identical_shares_are_stable(self) -> None:
        reference = pd.Series(["SP"] * 600 + ["RJ"] * 300 + ["MG"] * 100)
        current = pd.Series(["SP"] * 300 + ["RJ"] * 150 + ["MG"] * 50)
        value, _ = psi_categorical(reference, current)
        assert value == pytest.approx(0.0, abs=1e-9)

    def test_reversed_shares_are_major(self) -> None:
        reference = pd.Series(["SP"] * 900 + ["RJ"] * 100)
        current = pd.Series(["SP"] * 100 + ["RJ"] * 900)
        value, _ = psi_categorical(reference, current)
        assert value >= PSI_MAJOR

    def test_unseen_level_is_pooled_not_dropped(self) -> None:
        """A brand-new category must register, via the __other__ pool."""
        reference = pd.Series(["SP"] * 800 + ["RJ"] * 200)
        current = pd.Series(["ZZ"] * 1_000)
        value, table = psi_categorical(reference, current)
        assert "__other__" in table.index
        assert value >= PSI_MAJOR

    def test_rare_levels_beyond_max_are_pooled(self) -> None:
        reference = pd.Series([f"cat_{i}" for i in range(100)] * 10)
        current = reference.copy()
        _, table = psi_categorical(reference, current, max_levels=5)
        assert len(table) <= 7  # five kept, plus __other__, plus __missing__


class TestKs:
    def test_same_distribution_is_not_significant(
        self, reference_numeric: pd.Series
    ) -> None:
        current = pd.Series(np.random.default_rng(4).normal(size=4_000))
        _, pvalue = ks_test(reference_numeric, current)
        assert pvalue > KS_ALPHA

    def test_shifted_distribution_is_significant(
        self, reference_numeric: pd.Series
    ) -> None:
        current = pd.Series(np.random.default_rng(5).normal(loc=0.5, size=4_000))
        statistic, pvalue = ks_test(reference_numeric, current)
        assert statistic > 0.0
        assert pvalue < KS_ALPHA

    def test_too_few_values_returns_nan_not_zero(self) -> None:
        """An unmeasurable comparison must not look like a passing one."""
        statistic, pvalue = ks_test(pd.Series([1.0]), pd.Series([1.0, 2.0, 3.0]))
        assert np.isnan(statistic) and np.isnan(pvalue)


# ---------------------------------------------------------------------------
# Feature and frame level
# ---------------------------------------------------------------------------


class TestFeatureKind:
    def test_category_dtype_is_categorical(self) -> None:
        assert is_categorical_like(pd.Series(pd.Categorical(["SP", "RJ"])))

    def test_string_dtype_is_categorical(self) -> None:
        assert is_categorical_like(pd.Series(["SP", "RJ"], dtype="string"))

    def test_zip_prefix_is_treated_as_numeric(self) -> None:
        """High cardinality does not make an integer code categorical.

        Brazilian zip prefixes are ordered geographically, so a numeric PSI on
        them is meaningful: a shift towards higher prefixes is a shift towards
        a different part of the country.
        """
        assert not is_categorical_like(pd.Series([1001, 22790, 90000]))


class TestFeatureDrift:
    def test_numeric_feature_reports_means_and_ks(
        self, reference_numeric: pd.Series
    ) -> None:
        current = pd.Series(np.random.default_rng(6).normal(loc=2.0, size=2_000))
        result = feature_drift(reference_numeric, current, name="promised_days")
        assert result.kind == "numeric"
        assert result.band == "major"
        assert result.ks_significant is True
        assert result.current_mean is not None
        assert result.current_mean > result.reference_mean  # type: ignore[operator]

    def test_categorical_feature_has_no_ks(self) -> None:
        """KS is a test on a continuous distribution; it is not applied here.

        Reported as null rather than as 0.0, so a dashboard cannot plot an
        invented value.
        """
        reference = pd.Series(pd.Categorical(["SP"] * 100 + ["RJ"] * 100))
        current = pd.Series(pd.Categorical(["SP"] * 150 + ["RJ"] * 50))
        result = feature_drift(reference, current, name="customer_state")
        assert result.kind == "categorical"
        assert np.isnan(result.ks_statistic)
        assert result.as_dict()["ks_statistic"] is None
        assert result.as_dict()["ks_pvalue"] is None

    def test_missing_rate_change_is_reported(self) -> None:
        reference = pd.Series([1.0, 2.0, 3.0, 4.0])
        current = pd.Series([1.0, np.nan, 3.0, np.nan])
        result = feature_drift(reference, current, name="distance_km")
        assert result.reference_missing_pct == pytest.approx(0.0)
        assert result.current_missing_pct == pytest.approx(50.0)
        assert result.missing_pct_change == pytest.approx(50.0)


class TestFrameDrift:
    def test_mismatched_columns_raise(self, reference_frame: pd.DataFrame) -> None:
        """A renamed feature must break the monitor, not be skipped.

        A monitor that quietly ignores a column it no longer recognises
        reports "no drift" about something it has stopped looking at.
        """
        with pytest.raises(ValueError, match="same features"):
            frame_drift(reference_frame, reference_frame.drop(columns=["promised_days"]))

        with pytest.raises(ValueError, match="unexpected in current"):
            frame_drift(
                reference_frame, reference_frame.assign(brand_new_feature=1.0)
            )

    def test_sorted_worst_first(self, reference_frame: pd.DataFrame) -> None:
        current = reference_frame.assign(
            promised_days=reference_frame["promised_days"] + 15.0
        )
        table = frame_drift(reference_frame, current)
        assert list(table["psi"]) == sorted(table["psi"], reverse=True)
        assert table.iloc[0]["feature"] == "promised_days"


class TestExpectedByConstruction:
    """The calendar-feature problem, and the fix for it.

    The first real run produced PSI 12-14 for `purchase_month` in every single
    batch, because each monthly batch holds one month and the reference spans
    fifteen. It was the worst feature every time, it inflated the major count,
    and it made the deliberately shifted batch look no worse than the ordinary
    month it was built from. It measures the calendar, not the world.
    """

    def test_purchase_month_is_flagged(self, reference_frame: pd.DataFrame) -> None:
        one_month = reference_frame.assign(purchase_month=4.0)
        table = frame_drift(reference_frame, one_month)
        flags = dict(zip(table["feature"], table["expected_by_construction"]))
        assert flags["purchase_month"] is True
        assert flags["promised_days"] is False

    def test_it_still_gets_measured(self, reference_frame: pd.DataFrame) -> None:
        """Flagged, not hidden: the number is published so it can be checked."""
        one_month = reference_frame.assign(purchase_month=4.0)
        table = frame_drift(reference_frame, one_month)
        row = table.loc[table["feature"] == "purchase_month"].iloc[0]
        assert row["psi"] > PSI_MAJOR
        assert row["band"] == "major"

    def test_watchable_drops_it(self, reference_frame: pd.DataFrame) -> None:
        table = frame_drift(reference_frame, reference_frame.assign(purchase_month=4.0))
        assert "purchase_month" not in set(watchable(table)["feature"])

    def test_summary_sets_it_aside_and_says_so(
        self, reference_frame: pd.DataFrame
    ) -> None:
        table = frame_drift(reference_frame, reference_frame.assign(purchase_month=4.0))
        summary = drift_summary(table)

        assert summary["worst_feature"] != "purchase_month"
        assert "purchase_month" not in summary["features_major"]
        assert summary["features_watched"] == summary["features_measured"] - 1
        excluded = {entry["feature"] for entry in summary["excluded_by_construction"]}
        assert excluded == set(EXPECTED_BY_CONSTRUCTION)

    def test_it_cannot_fire_the_feature_rule(self) -> None:
        """Even if it were among the top features, it must not trigger."""
        table = pd.DataFrame(
            [
                {
                    "feature": "purchase_month",
                    "psi": 14.0,
                    "band": "major",
                    "expected_by_construction": True,
                },
                {
                    "feature": "promised_days",
                    "psi": 0.01,
                    "band": "stable",
                    "expected_by_construction": False,
                },
            ]
        )
        results = evaluate_triggers(
            feature_drift_table=table,
            top_features=["purchase_month", "promised_days"],
        )
        rule = next(r for r in results if r.rule.name == "top_feature_major_drift")
        assert rule.fired is False


class TestScoreDrift:
    def test_shifted_scores_are_detected(self) -> None:
        reference = np.random.default_rng(8).beta(2, 20, size=4_000)
        current = np.random.default_rng(9).beta(6, 20, size=4_000)
        result = score_drift(reference, current)
        assert result["psi"] >= PSI_MAJOR
        assert result["band"] == "major"
        assert result["mean_score_change"] > 0

    def test_stable_scores_are_stable(self) -> None:
        reference = np.random.default_rng(10).beta(2, 20, size=4_000)
        current = np.random.default_rng(11).beta(2, 20, size=4_000)
        result = score_drift(reference, current)
        assert result["band"] == "stable"
        assert abs(result["mean_score_change"]) < 0.02


# ---------------------------------------------------------------------------
# Label timing
# ---------------------------------------------------------------------------


class TestLabelTiming:
    def test_delay_is_purchase_to_delivery(self) -> None:
        meta = pd.DataFrame(
            {
                "order_purchase_timestamp": [pd.Timestamp("2018-04-01")],
                "order_delivered_customer_date": [pd.Timestamp("2018-04-11")],
            }
        )
        assert label_delay_days(meta).iloc[0] == pytest.approx(10.0)

    def test_undelivered_order_has_no_delay(self) -> None:
        """No delivery date means no label, not a large number."""
        meta = pd.DataFrame(
            {
                "order_purchase_timestamp": [pd.Timestamp("2018-04-01")],
                "order_delivered_customer_date": [pd.NaT],
            }
        )
        assert label_delay_days(meta).isna().all()

    def test_label_known_only_once_delivered(self) -> None:
        meta = pd.DataFrame(
            {
                "order_purchase_timestamp": [pd.Timestamp("2018-04-01")] * 3,
                "order_delivered_customer_date": [
                    pd.Timestamp("2018-04-10"),
                    pd.Timestamp("2018-06-10"),
                    pd.NaT,
                ],
            }
        )
        known = label_known_at(meta, pd.Timestamp("2018-05-01"))
        assert list(known) == [True, False, False]

    def test_boundary_is_inclusive(self) -> None:
        """Delivered exactly at the cut-off counts as known."""
        meta = pd.DataFrame(
            {
                "order_purchase_timestamp": [pd.Timestamp("2018-04-01")],
                "order_delivered_customer_date": [pd.Timestamp("2018-05-01")],
            }
        )
        assert bool(label_known_at(meta, pd.Timestamp("2018-05-01")).iloc[0]) is True

    def test_timing_summary_is_aggregate_only(self) -> None:
        meta, _, _ = _month_meta(n_on_time=50, n_late=10, on_time_delay_days=5, late_delay_days=40)
        summary = label_timing_summary(meta)
        assert summary["orders"] == 60
        assert summary["labelled"] == 60
        assert summary["median_days"] == pytest.approx(5.0)
        assert set(summary).isdisjoint({"order_id", "customer_id", "seller_id"})


class TestMonthlyBatches:
    def test_covers_each_month_once(self) -> None:
        batches = monthly_batches("2018-04-01", "2018-09-01")
        assert [b.label for b in batches] == [
            "2018-04",
            "2018-05",
            "2018-06",
            "2018-07",
            "2018-08",
        ]

    def test_end_is_exclusive(self) -> None:
        batches = monthly_batches("2018-04-01", "2018-05-01")
        assert len(batches) == 1
        assert batches[0].end == pd.Timestamp("2018-05-01")

    def test_mask_is_left_inclusive_right_exclusive(self) -> None:
        batch = Batch("2018-04", pd.Timestamp("2018-04-01"), pd.Timestamp("2018-05-01"))
        purchase = pd.Series(
            [
                pd.Timestamp("2018-03-31 23:59"),
                pd.Timestamp("2018-04-01 00:00"),
                pd.Timestamp("2018-04-30 23:59"),
                pd.Timestamp("2018-05-01 00:00"),
            ]
        )
        assert list(batch.mask(purchase)) == [False, True, True, False]

    def test_end_before_start_raises(self) -> None:
        with pytest.raises(ValueError, match="must be after"):
            monthly_batches("2018-09-01", "2018-04-01")


# ---------------------------------------------------------------------------
# The label-delay bias: the finding this module exists for
# ---------------------------------------------------------------------------


class TestLabelDelayBias:
    """Early-arriving labels belong to fast deliveries, so they flatter.

    Among orders bought in a month, the ones already delivered by a cut-off
    are the quick ones; late orders are still in transit. Conditioning on
    "we have a label" therefore under-counts late orders. These tests pin
    both the direction of the bias and the fact that it is reported.
    """

    @pytest.fixture
    def slow_late_batch(self):
        # On-time orders deliver in 5 days; late orders take 80, so they are
        # invisible at an as-of date 30 days after the month closes.
        meta, y, scores = _month_meta(
            n_on_time=200, n_late=200, on_time_delay_days=5, late_delay_days=80
        )
        batch = Batch("2018-04", pd.Timestamp("2018-04-01"), pd.Timestamp("2018-05-01"))
        return batch_performance(batch, y, scores, meta, threshold=0.5)

    def test_complete_view_sees_every_label(self, slow_late_batch) -> None:
        assert slow_late_batch.complete["orders"] == 400
        assert slow_late_batch.complete["late_orders"] == 200
        assert slow_late_batch.complete["prevalence_pct"] == pytest.approx(50.0)

    def test_as_of_view_sees_only_the_fast_ones(self, slow_late_batch) -> None:
        assert slow_late_batch.as_of["orders"] == 200
        assert slow_late_batch.as_of["late_orders"] == 0
        assert slow_late_batch.as_of["label_coverage_pct"] == pytest.approx(50.0)

    def test_the_bias_is_measured_and_negative(self, slow_late_batch) -> None:
        """Negative means the as-of view flatters the model - the expected sign."""
        assert slow_late_batch.as_of["prevalence_bias_pp"] == pytest.approx(-50.0)

    def test_low_coverage_raises_a_warning(self, slow_late_batch) -> None:
        assert any("biased towards fast" in w for w in slow_late_batch.warnings)

    def test_fast_batch_has_full_coverage_and_no_bias(self) -> None:
        meta, y, scores = _month_meta(
            n_on_time=200, n_late=60, on_time_delay_days=4, late_delay_days=9
        )
        batch = Batch("2018-04", pd.Timestamp("2018-04-01"), pd.Timestamp("2018-05-01"))
        result = batch_performance(batch, y, scores, meta, threshold=0.5)

        assert result.as_of["label_coverage_pct"] == pytest.approx(100.0)
        assert result.as_of["prevalence_bias_pp"] == pytest.approx(0.0)
        assert result.warnings == []


class TestMetricBlock:
    def test_too_few_positives_withholds_the_metric(self) -> None:
        """A metric nobody should act on is withheld, with the reason."""
        meta, y, scores = _month_meta(
            n_on_time=500,
            n_late=MIN_POSITIVES_FOR_METRIC - 1,
            on_time_delay_days=4,
            late_delay_days=6,
        )
        batch = Batch("2018-04", pd.Timestamp("2018-04-01"), pd.Timestamp("2018-05-01"))
        result = batch_performance(batch, y, scores, meta, threshold=0.5)

        assert result.complete["pr_auc"] is None
        assert result.complete["lift"] is None
        assert "unstable" in result.complete["metric_withheld_reason"]
        assert result.complete["late_orders"] == MIN_POSITIVES_FOR_METRIC - 1

    def test_empty_batch_is_reported_not_crashed(self) -> None:
        meta, y, scores = _month_meta(
            n_on_time=10, n_late=10, on_time_delay_days=3, late_delay_days=4
        )
        batch = Batch("2018-12", pd.Timestamp("2018-12-01"), pd.Timestamp("2019-01-01"))
        result = batch_performance(batch, y, scores, meta, threshold=0.5)

        assert result.n_scored == 0
        assert result.complete["orders"] == 0
        assert result.complete["pr_auc"] is None
        assert "no orders" in result.warnings[0]

    def test_calibration_ratio_detects_over_prediction(self) -> None:
        """The number that moved in Stage 3: predicted over observed."""
        meta, y, scores = _month_meta(
            n_on_time=900, n_late=100, on_time_delay_days=3, late_delay_days=5
        )
        batch = Batch("2018-04", pd.Timestamp("2018-04-01"), pd.Timestamp("2018-05-01"))
        result = batch_performance(batch, y, scores, meta, threshold=0.5)

        # Mean predicted = 0.9*0.10 + 0.1*0.80 = 0.17; observed = 0.10.
        assert result.complete["mean_predicted_pct"] == pytest.approx(17.0, abs=0.1)
        assert result.complete["calibration_ratio"] == pytest.approx(1.7, abs=0.01)

    def test_perfect_ranking_gives_lift_above_one(self) -> None:
        meta, y, scores = _month_meta(
            n_on_time=800, n_late=200, on_time_delay_days=3, late_delay_days=5
        )
        batch = Batch("2018-04", pd.Timestamp("2018-04-01"), pd.Timestamp("2018-05-01"))
        result = batch_performance(batch, y, scores, meta, threshold=0.5)
        assert result.complete["lift"] > 1.0


class TestRollingAndSummary:
    def test_batches_do_not_borrow_each_others_data(self) -> None:
        april, y_april, scores_april = _month_meta(
            n_on_time=300, n_late=100, on_time_delay_days=3, late_delay_days=5,
            month="2018-04",
        )
        may, y_may, scores_may = _month_meta(
            n_on_time=300, n_late=20, on_time_delay_days=3, late_delay_days=5,
            month="2018-05",
        )
        meta = pd.concat([april, may], ignore_index=True)
        y = pd.concat([y_april, y_may], ignore_index=True)
        scores = pd.concat([scores_april, scores_may], ignore_index=True)

        results = rolling_performance(
            monthly_batches("2018-04-01", "2018-06-01"),
            y,
            scores,
            meta,
            threshold=0.5,
        )
        assert [r.label for r in results] == ["2018-04", "2018-05"]
        assert results[0].complete["orders"] == 400
        assert results[1].complete["orders"] == 320
        assert results[0].complete["late_orders"] == 100
        assert results[1].complete["late_orders"] == 20

    def test_summary_names_the_worst_batch(self) -> None:
        april, y_april, scores_april = _month_meta(
            n_on_time=300, n_late=100, on_time_delay_days=3, late_delay_days=5,
            month="2018-04",
        )
        # May's scores are uninformative, so its lift collapses.
        may, y_may, _ = _month_meta(
            n_on_time=300, n_late=100, on_time_delay_days=3, late_delay_days=5,
            month="2018-05",
        )
        scores_may = pd.Series([0.3] * len(may))

        meta = pd.concat([april, may], ignore_index=True)
        y = pd.concat([y_april, y_may], ignore_index=True)
        scores = pd.concat([scores_april, scores_may], ignore_index=True)

        results = rolling_performance(
            monthly_batches("2018-04-01", "2018-06-01"), y, scores, meta, threshold=0.5
        )
        summary = performance_summary(results)
        assert summary["batches"] == 2
        assert summary["min_lift_batch"] == "2018-05"
        assert summary["last_batch_lift"] < summary["first_batch_lift"]

    def test_summary_survives_a_window_with_no_usable_metric(self) -> None:
        meta, y, scores = _month_meta(
            n_on_time=100, n_late=2, on_time_delay_days=3, late_delay_days=5
        )
        results = rolling_performance(
            monthly_batches("2018-04-01", "2018-05-01"), y, scores, meta, threshold=0.5
        )
        summary = performance_summary(results)
        assert summary["batches_with_metrics"] == 0
        assert "note" in summary


# ---------------------------------------------------------------------------
# Triggers
# ---------------------------------------------------------------------------


def _metrics(**overrides) -> dict[str, object]:
    """A healthy metric block, to be spoiled one field at a time."""
    block = {
        "orders": 5_000,
        "late_orders": 300,
        "prevalence_pct": 6.0,
        "mean_predicted_pct": 6.6,
        "lift": 2.5,
        "ece": 0.02,
        "calibration_ratio": 1.1,
        "metric_withheld_reason": None,
    }
    block.update(overrides)
    return block


class TestTriggerTotality:
    """Every rule appears in every result, evaluated or explicitly skipped.

    A rule that silently vanishes when its input is missing is how a monitor
    comes to look green while measuring nothing.
    """

    def test_all_rules_are_reported(self) -> None:
        results = evaluate_triggers(metrics=_metrics())
        assert len(results) == len(RULES)
        assert {r.rule.name for r in results} == {rule.name for rule in RULES}

    def test_missing_inputs_are_skipped_not_passed(self) -> None:
        results = evaluate_triggers()
        assert all(not r.evaluated for r in results)
        assert all(not r.fired for r in results)
        for result in results:
            assert result.detail  # every skip carries a reason

    def test_skipped_rules_are_listed_in_the_decision(self) -> None:
        verdict = decide(evaluate_triggers())
        assert verdict["action"] == "none"
        assert verdict["rules_evaluated"] == 0
        assert len(verdict["rules_skipped"]) == len(RULES)

    def test_every_rule_publishes_its_bound_and_rationale(self) -> None:
        for entry in rules_as_dicts():
            assert entry["bound"]
            assert entry["rationale"]
            assert entry["action"] in {"retrain", "recalibrate", "investigate"}


class TestTriggerFiring:
    def test_healthy_batch_fires_nothing(self) -> None:
        results = evaluate_triggers(
            score_drift={"psi": 0.02, "mean_score_change": 0.001},
            metrics=_metrics(),
        )
        assert decide(results)["action"] == "none"

    def test_lift_below_floor_asks_for_a_retrain(self) -> None:
        results = evaluate_triggers(metrics=_metrics(lift=LIFT_FLOOR_RETRAIN - 0.1))
        verdict = decide(results)
        assert verdict["action"] == "retrain"
        assert "ranking_below_floor" in verdict["fired_rules"]

    def test_high_ece_asks_for_a_recalibration_only(self) -> None:
        """The Stage 3 situation: calibration gone, ranking intact."""
        results = evaluate_triggers(
            metrics=_metrics(ece=ECE_BOUND_RECALIBRATE + 0.05, lift=2.5)
        )
        verdict = decide(results)
        assert verdict["action"] == "recalibrate"
        assert "calibration_error_high" in verdict["fired_rules"]
        assert "do not retrain" in verdict["reason"]

    def test_retrain_takes_precedence_over_recalibrate(self) -> None:
        """Refitting the model refits the calibrator, so retrain subsumes it."""
        results = evaluate_triggers(
            metrics=_metrics(lift=0.9, ece=0.4, calibration_ratio=5.0)
        )
        assert decide(results)["action"] == "retrain"

    def test_over_prediction_fires_the_ratio_rule(self) -> None:
        results = evaluate_triggers(
            metrics=_metrics(calibration_ratio=CALIBRATION_RATIO_HIGH + 0.5)
        )
        fired = {r.rule.name for r in results if r.fired}
        assert "systematic_over_or_under_prediction" in fired

    @pytest.mark.parametrize(
        "prevalence_pct, should_fire",
        [
            (9.1, False),      # matches the calibration period
            (6.0, False),      # a factor of 1.5, inside the bound
            (2.28, True),      # the real test-window collapse, a factor of 4
            (30.0, True),      # the other direction
        ],
    )
    def test_prevalence_shift_fires_in_both_directions(
        self, prevalence_pct: float, should_fire: bool
    ) -> None:
        results = evaluate_triggers(metrics=_metrics(prevalence_pct=prevalence_pct))
        fired = {r.rule.name for r in results if r.fired}
        assert ("prevalence_shift" in fired) is should_fire

    def test_the_bound_is_a_factor_of_two(self) -> None:
        assert PREVALENCE_RATIO_BOUND == 2.0

    def test_score_drift_alone_only_asks_to_investigate(self) -> None:
        """No labels yet, so no claim of harm - just "find out why"."""
        results = evaluate_triggers(
            score_drift={"psi": SCORE_PSI_BOUND + 0.1, "mean_score_change": 0.05}
        )
        verdict = decide(results)
        assert verdict["action"] == "investigate"
        assert verdict["rests_on_labels"] is False


class TestCoverageGuard:
    """Label-based rules must not fire on a biased sample.

    Recalibrating on early-arriving labels would teach the calibrator that
    late deliveries are rarer than they are - making the problem worse while
    appearing to fix it.
    """

    def test_low_coverage_blocks_label_rules(self) -> None:
        results = evaluate_triggers(
            metrics=_metrics(lift=0.5, ece=0.5),
            label_coverage_pct=MIN_LABEL_COVERAGE_TO_ACT - 20,
        )
        label_rules = [r for r in results if r.rule.needs_labels]
        assert label_rules
        assert all(not r.evaluated for r in label_rules)
        assert all(not r.fired for r in label_rules)
        assert all("biased" in r.detail for r in label_rules)

    def test_label_free_rules_still_work_at_low_coverage(self) -> None:
        results = evaluate_triggers(
            score_drift={"psi": SCORE_PSI_BOUND + 0.3, "mean_score_change": 0.1},
            metrics=_metrics(lift=0.5),
            label_coverage_pct=10.0,
        )
        verdict = decide(results)
        assert verdict["action"] == "investigate"
        assert "score_distribution_shift" in verdict["fired_rules"]

    def test_sufficient_coverage_lets_rules_fire(self) -> None:
        results = evaluate_triggers(
            metrics=_metrics(lift=0.5),
            label_coverage_pct=MIN_LABEL_COVERAGE_TO_ACT + 5,
        )
        assert decide(results)["action"] == "retrain"


# ---------------------------------------------------------------------------
# The deliberately shifted batch
# ---------------------------------------------------------------------------


class TestShiftedBatch:
    """An alarm that has never been shown to go off is not evidence.

    These tests prove the detector fires on a known shift, and that the shift
    is confined to the columns the published description names.
    """

    @pytest.fixture
    def frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        rng = np.random.default_rng(12)
        size = 3_000
        reference = pd.DataFrame(
            {
                "distance_km": rng.gamma(2.0, 300.0, size=size),
                "promised_days": rng.normal(24.0, 5.0, size=size),
                "freight_total": rng.gamma(2.0, 10.0, size=size),
                "product_weight_g": rng.gamma(2.0, 900.0, size=size),
                "customer_state": pd.Categorical(
                    rng.choice(["SP", "RJ", "MG", "AM"], size=size, p=[0.7, 0.2, 0.09, 0.01])
                ),
                "price_total": rng.gamma(2.0, 60.0, size=size),
            }
        )
        return reference, reference.copy()

    def test_every_documented_column_moves(self, frames) -> None:
        reference, current = frames
        shifted = shift_batch(current, reference)
        for column in SHIFT_DESCRIPTION:
            assert column in shifted.columns
            assert not shifted[column].equals(current[column]), column

    def test_undocumented_columns_are_untouched(self, frames) -> None:
        reference, current = frames
        shifted = shift_batch(current, reference)
        for column in set(current.columns) - set(SHIFT_DESCRIPTION):
            pd.testing.assert_series_equal(shifted[column], current[column])

    def test_the_input_is_not_mutated(self, frames) -> None:
        reference, current = frames
        before = current.copy()
        shift_batch(current, reference)
        pd.testing.assert_frame_equal(current, before)

    def test_the_detector_fires(self, frames) -> None:
        reference, current = frames
        table = frame_drift(reference, shift_batch(current, reference))
        summary = drift_summary(table)

        assert summary["major"] > 0
        assert summary["max_psi"] >= PSI_MAJOR
        assert set(summary["features_major"]) & set(SHIFT_DESCRIPTION)

    def test_an_unshifted_batch_does_not_fire(self, frames) -> None:
        """The control: the same comparison against itself must stay quiet."""
        reference, current = frames
        summary = drift_summary(frame_drift(reference, current))
        assert summary["major"] == 0
        assert summary["moderate"] == 0

    def test_the_rarest_state_is_the_one_injected(self, frames) -> None:
        reference, current = frames
        shifted = shift_batch(current, reference)
        share = (shifted["customer_state"].astype("string") == "AM").mean()
        assert share > 0.5  # 60% by construction, plus the original 1%

    def test_it_reaches_the_investigate_verdict_without_labels(self, frames) -> None:
        """No target is invented for it, so only the label-free rules apply."""
        reference, current = frames
        table = frame_drift(reference, shift_batch(current, reference))
        results = evaluate_triggers(
            feature_drift_table=table,
            top_features=["promised_days", "distance_km", "customer_state"],
            metrics=None,
        )
        verdict = decide(results)
        assert verdict["action"] == "investigate"
        assert verdict["rests_on_labels"] is False


# ---------------------------------------------------------------------------
# JSON hygiene and the committed outputs
# ---------------------------------------------------------------------------


class TestJsonable:
    def test_numpy_scalars_become_python(self) -> None:
        payload = _jsonable(
            {"a": np.int64(3), "b": np.float64(1.5), "c": np.bool_(True)}
        )
        assert payload == {"a": 3, "b": 1.5, "c": True}
        assert isinstance(payload["a"], int)
        assert isinstance(payload["c"], bool)

    def test_non_finite_becomes_null(self) -> None:
        """NaN and inf are not valid JSON; they become null, not "NaN"."""
        payload = _jsonable({"a": float("nan"), "b": np.inf, "c": -np.inf})
        assert payload == {"a": None, "b": None, "c": None}

    def test_timestamps_become_iso_strings(self) -> None:
        assert _jsonable(pd.Timestamp("2018-04-01")) == "2018-04-01T00:00:00"

    def test_it_recurses_through_lists_and_dicts(self) -> None:
        payload = _jsonable({"rows": [{"v": np.float64(2.0)}, {"v": float("nan")}]})
        assert payload == {"rows": [{"v": 2.0}, {"v": None}]}

    def test_the_result_actually_serialises(self) -> None:
        payload = _jsonable(
            {"n": np.int64(1), "x": np.float64(np.nan), "t": pd.Timestamp("2018-01-01")}
        )
        assert json.loads(json.dumps(payload)) == {"n": 1, "x": None, "t": "2018-01-01T00:00:00"}


class TestCommittedOutputs:
    """The committed JSON must be aggregate-only and must parse.

    These read the files in the repo, not the Olist CSVs, so they run
    everywhere - which is the point: the licence rule they enforce matters
    most in CI, where the committed artefacts are what a reader would get.
    Each skips if its file is absent, for a clone where the replay has not
    been run.
    """

    @pytest.mark.parametrize("name", ["drift.json", "performance.json"])
    def test_output_is_aggregate_only(self, name: str) -> None:
        from app.monitoring_store import assert_aggregate_only

        path = MONITORING_OUTPUTS / name
        if not path.is_file():
            pytest.skip(f"{name} has not been generated; run python -m monitoring.replay")

        payload = json.loads(path.read_text(encoding="utf-8"))
        assert_aggregate_only(name, payload)  # raises if an identifier appears

    def test_drift_output_has_the_shifted_batch(self) -> None:
        path = MONITORING_OUTPUTS / "drift.json"
        if not path.is_file():
            pytest.skip("drift.json has not been generated")

        payload = json.loads(path.read_text(encoding="utf-8"))
        shifted = payload["shifted_synthetic_batch"]
        assert shifted["synthetic"] is True
        assert shifted["detector_fired"] is True
        assert shifted["what_was_changed"]

    def test_performance_output_reports_both_views(self) -> None:
        path = MONITORING_OUTPUTS / "performance.json"
        if not path.is_file():
            pytest.skip("performance.json has not been generated")

        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["model"]["refitted_during_replay"] is False
        for batch in payload["batches"]:
            assert "complete" in batch
            assert "as_of" in batch
            assert "label_coverage_pct" in batch["as_of"]
            assert batch["triggers_on_duty"]["decision"]["action"] in {
                "none",
                "investigate",
                "recalibrate",
                "retrain",
            }
