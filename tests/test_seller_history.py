"""Proof that seller history contains no future information.

Each test below is constructed so that a naive "group by seller and average"
implementation would fail it. That is the point: these tests are the evidence
that the feature is legitimate, not decoration around code that happens to
work.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.seller_history import (
    PAST_COUNT,
    PAST_LATE_RATE,
    attach_seller_history,
    seller_history_features,
)


def meta_frame(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Build a meta frame from (seller, purchase, delivered) triples.

    `format="ISO8601"` because these fixtures deliberately mix date-only
    strings with full timestamps to probe the boundary cases; without it
    pandas infers one format from the first value and rejects the rest.
    """
    return pd.DataFrame(
        {
            "seller_id": [r[0] for r in rows],
            "order_purchase_timestamp": pd.to_datetime(
                [r[1] for r in rows], format="ISO8601"
            ),
            "order_delivered_customer_date": pd.to_datetime(
                [r[2] for r in rows], format="ISO8601"
            ),
        }
    )


class TestNoFutureLeakage:
    def test_an_order_delivered_after_the_purchase_is_not_counted(self) -> None:
        """The central guarantee.

        Row 0 is placed on 1 March. Row 1 belongs to the same seller, was
        late, and was delivered on 20 March - nineteen days *after* row 0 was
        placed. Row 0 must know nothing about it.

        A whole-dataset groupby would give row 0 a past late rate of 1.0.
        """
        meta = meta_frame(
            [
                ("seller-1", "2018-03-01", "2018-03-10"),
                ("seller-1", "2018-03-05", "2018-03-20"),
            ]
        )
        target = pd.Series([0, 1])

        history = seller_history_features(meta, target)

        assert history.loc[0, PAST_COUNT] == 0
        assert pd.isna(history.loc[0, PAST_LATE_RATE])

    def test_only_deliveries_strictly_before_the_purchase_count(self) -> None:
        """Three prior orders, only two delivered before the purchase.

        Order placed 2018-03-15. Of the seller's other orders, two were
        delivered before that date (one late) and one was still in flight.
        So: count 2, late rate 0.5 - not 3 and not 0.667.
        """
        meta = meta_frame(
            [
                ("seller-1", "2018-01-01", "2018-01-10"),  # delivered, on time
                ("seller-1", "2018-02-01", "2018-02-10"),  # delivered, late
                ("seller-1", "2018-03-01", "2018-03-25"),  # in flight on 03-15
                ("seller-1", "2018-03-15", "2018-03-28"),  # the order of interest
            ]
        )
        target = pd.Series([0, 1, 1, 0])

        history = seller_history_features(meta, target)

        assert history.loc[3, PAST_COUNT] == 2
        assert history.loc[3, PAST_LATE_RATE] == pytest.approx(0.5)

    def test_an_order_never_counts_itself(self) -> None:
        """Its own outcome is the thing being predicted."""
        meta = meta_frame([("seller-1", "2018-03-01", "2018-03-10")])
        history = seller_history_features(meta, pd.Series([1]))

        assert history.loc[0, PAST_COUNT] == 0
        assert pd.isna(history.loc[0, PAST_LATE_RATE])

    def test_delivery_exactly_at_the_purchase_instant_is_excluded(self) -> None:
        """"Strictly before" means strictly. A tie does not count.

        This is the boundary a `<=` instead of a `<` would get wrong, and it
        is invisible in aggregate metrics.
        """
        moment = "2018-03-01 12:00:00"
        meta = meta_frame(
            [
                ("seller-1", "2018-02-01", moment),
                ("seller-1", moment, "2018-03-20"),
            ]
        )
        history = seller_history_features(meta, pd.Series([1, 0]))

        assert history.loc[1, PAST_COUNT] == 0

    def test_one_second_before_the_purchase_does_count(self) -> None:
        """The companion to the tie case: just inside the window counts."""
        meta = meta_frame(
            [
                ("seller-1", "2018-02-01", "2018-03-01 11:59:59"),
                ("seller-1", "2018-03-01 12:00:00", "2018-03-20"),
            ]
        )
        history = seller_history_features(meta, pd.Series([1, 0]))

        assert history.loc[1, PAST_COUNT] == 1
        assert history.loc[1, PAST_LATE_RATE] == pytest.approx(1.0)

    def test_history_is_monotone_in_time_for_one_seller(self) -> None:
        """Later orders can only ever know at least as much as earlier ones.

        Any implementation that mixes in future information tends to break
        this, because knowledge would stop being cumulative.
        """
        rows = [
            ("seller-1", f"2018-0{month}-15", f"2018-0{month}-20")
            for month in range(1, 7)
        ]
        meta = meta_frame(rows)
        target = pd.Series([0, 1, 0, 1, 0, 1])

        counts = seller_history_features(meta, target)[PAST_COUNT].to_numpy()

        assert list(counts) == sorted(counts)
        assert counts[0] == 0
        assert counts[-1] == 5


class TestSellerIsolation:
    def test_one_seller_never_sees_another_sellers_orders(self) -> None:
        meta = meta_frame(
            [
                ("seller-1", "2018-01-01", "2018-01-10"),
                ("seller-2", "2018-02-01", "2018-02-10"),
                ("seller-2", "2018-03-01", "2018-03-10"),
            ]
        )
        target = pd.Series([1, 1, 0])

        history = seller_history_features(meta, target)

        # seller-2's second order sees only seller-2's first order.
        assert history.loc[2, PAST_COUNT] == 1
        assert history.loc[2, PAST_LATE_RATE] == pytest.approx(1.0)

    def test_every_sellers_first_order_has_no_history(self) -> None:
        meta = meta_frame(
            [
                ("seller-1", "2018-01-01", "2018-01-10"),
                ("seller-2", "2018-01-02", "2018-01-11"),
                ("seller-3", "2018-01-03", "2018-01-12"),
            ]
        )
        history = seller_history_features(meta, pd.Series([1, 1, 1]))

        assert (history[PAST_COUNT] == 0).all()
        assert history[PAST_LATE_RATE].isna().all()


class TestUnknownIsNotZero:
    def test_no_history_gives_nan_rate_not_zero(self) -> None:
        """"No evidence" must not be recorded as "never late".

        Filling 0.0 here would tell the model that every new seller is
        perfectly reliable, which is both false and exactly the wrong
        direction of error.
        """
        meta = meta_frame([("seller-1", "2018-03-01", "2018-03-10")])
        history = seller_history_features(meta, pd.Series([0]))

        assert history.loc[0, PAST_COUNT] == 0
        assert pd.isna(history.loc[0, PAST_LATE_RATE])
        assert history.loc[0, PAST_LATE_RATE] is not np.False_

    def test_a_seller_with_only_on_time_history_gets_rate_zero(self) -> None:
        """Genuine evidence of zero lateness *is* recorded as 0.0."""
        meta = meta_frame(
            [
                ("seller-1", "2018-01-01", "2018-01-10"),
                ("seller-1", "2018-02-01", "2018-02-10"),
            ]
        )
        history = seller_history_features(meta, pd.Series([0, 0]))

        assert history.loc[1, PAST_COUNT] == 1
        assert history.loc[1, PAST_LATE_RATE] == 0.0
        assert not pd.isna(history.loc[1, PAST_LATE_RATE])


class TestShape:
    def test_output_is_aligned_to_the_input_index(self) -> None:
        meta = meta_frame(
            [("seller-1", "2018-01-01", "2018-01-10"), ("seller-1", "2018-02-01", "2018-02-10")]
        )
        meta.index = pd.Index([41, 42])
        history = seller_history_features(meta, pd.Series([0, 1], index=[41, 42]))

        assert list(history.index) == [41, 42]
        assert list(history.columns) == [PAST_COUNT, PAST_LATE_RATE]

    def test_count_is_an_integer_type(self) -> None:
        meta = meta_frame([("seller-1", "2018-01-01", "2018-01-10")])
        history = seller_history_features(meta, pd.Series([0]))
        assert history[PAST_COUNT].dtype == "int32"

    def test_misaligned_lengths_raise(self) -> None:
        meta = meta_frame([("seller-1", "2018-01-01", "2018-01-10")])
        with pytest.raises(ValueError, match="must align"):
            seller_history_features(meta, pd.Series([0, 1]))


class TestAttachSellerHistory:
    def test_features_are_appended_and_still_pass_the_leakage_guard(self) -> None:
        """Both new columns are on the approved list, so the gate must pass."""
        from src.leakage import assert_features_allowed

        meta = meta_frame(
            [("seller-1", "2018-01-01", "2018-01-10"), ("seller-1", "2018-02-01", "2018-02-10")]
        )
        X = pd.DataFrame({"promised_days": [10.0, 12.0], "distance_km": [100.0, 200.0]})
        target = pd.Series([0, 1])

        combined = attach_seller_history(X, meta, target)

        assert PAST_COUNT in combined.columns
        assert PAST_LATE_RATE in combined.columns
        assert len(combined) == 2
        assert_features_allowed(combined.columns)

    def test_misaligned_index_raises_rather_than_producing_nonsense(self) -> None:
        meta = meta_frame([("seller-1", "2018-01-01", "2018-01-10")])
        X = pd.DataFrame({"promised_days": [10.0]}, index=[99])
        with pytest.raises(ValueError, match="not aligned"):
            attach_seller_history(X, meta, pd.Series([0]))
