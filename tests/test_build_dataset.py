"""Tests for the join, the target and the feature derivations.

All synthetic. The real build is exercised separately by `src.data_report`;
these tests pin down the logic so a refactor cannot quietly change what
"late" means or how an order's items are collapsed into one row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.build_dataset import (
    aggregate_items,
    build_features,
    build_target,
    translate_categories,
)
from src.config import TARGET


def ts(value: str) -> pd.Timestamp:
    return pd.Timestamp(value)


class TestBuildTarget:
    def test_delivered_after_the_promise_is_late(self) -> None:
        orders = pd.DataFrame(
            {
                "order_delivered_customer_date": [ts("2017-05-20 10:00:00")],
                "order_estimated_delivery_date": [ts("2017-05-18 00:00:00")],
            }
        )
        assert build_target(orders).iloc[0] == 1

    def test_delivered_before_the_promise_is_on_time(self) -> None:
        orders = pd.DataFrame(
            {
                "order_delivered_customer_date": [ts("2017-05-15 10:00:00")],
                "order_estimated_delivery_date": [ts("2017-05-18 00:00:00")],
            }
        )
        assert build_target(orders).iloc[0] == 0

    def test_delivered_on_the_promised_day_is_on_time(self) -> None:
        """Arriving on the promised date is keeping the promise.

        This is the subtle one. The estimated date is midnight, while the
        delivery has a real time of day, so a naive `>` comparison would call
        a 14:00 delivery on the promised day 'late'. Comparing calendar days
        is both correct and how a customer reads the promise.
        """
        orders = pd.DataFrame(
            {
                "order_delivered_customer_date": [ts("2017-05-18 14:00:00")],
                "order_estimated_delivery_date": [ts("2017-05-18 00:00:00")],
            }
        )
        assert build_target(orders).iloc[0] == 0

    def test_one_day_late_counts_even_just_after_midnight(self) -> None:
        orders = pd.DataFrame(
            {
                "order_delivered_customer_date": [ts("2017-05-19 00:10:00")],
                "order_estimated_delivery_date": [ts("2017-05-18 00:00:00")],
            }
        )
        assert build_target(orders).iloc[0] == 1

    def test_target_is_named_and_integer_typed(self) -> None:
        orders = pd.DataFrame(
            {
                "order_delivered_customer_date": [ts("2017-05-19")],
                "order_estimated_delivery_date": [ts("2017-05-18")],
            }
        )
        target = build_target(orders)
        assert target.name == TARGET
        assert target.dtype == "int8"


class TestAggregateItems:
    @pytest.fixture
    def items(self) -> pd.DataFrame:
        """Two orders: one single-item, one with three items and two sellers."""
        return pd.DataFrame(
            {
                "order_id": ["order-A", "order-B", "order-B", "order-B"],
                "order_item_id": [1, 1, 2, 3],
                "product_id": ["prod-1", "prod-1", "prod-2", "prod-3"],
                "seller_id": ["sell-1", "sell-1", "sell-2", "sell-1"],
                "price": [100.0, 10.0, 50.0, 20.0],
                "freight_value": [10.0, 5.0, 7.0, 3.0],
                "shipping_limit_date": [
                    ts("2017-05-10"),
                    ts("2017-05-12"),
                    ts("2017-05-08"),
                    ts("2017-05-15"),
                ],
            }
        )

    @pytest.fixture
    def products(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "product_id": ["prod-1", "prod-2", "prod-3"],
                "product_category_name": ["cama_mesa_banho", "beleza_saude", "brinquedos"],
                "product_weight_g": [1000.0, 500.0, 200.0],
                "product_length_cm": [30.0, 10.0, 20.0],
                "product_height_cm": [10.0, 5.0, 8.0],
                "product_width_cm": [20.0, 8.0, 15.0],
            }
        )

    def test_single_item_order_is_unchanged_in_substance(
        self, items: pd.DataFrame, products: pd.DataFrame
    ) -> None:
        result = aggregate_items(items, products).loc["order-A"]
        assert result["n_items"] == 1
        assert result["n_sellers"] == 1
        assert result["price_total"] == 100.0
        assert result["freight_total"] == 10.0

    def test_money_and_bulk_are_summed(
        self, items: pd.DataFrame, products: pd.DataFrame
    ) -> None:
        result = aggregate_items(items, products).loc["order-B"]
        assert result["n_items"] == 3
        assert result["price_total"] == 80.0
        assert result["freight_total"] == 15.0
        assert result["product_weight_g"] == 1700.0

    def test_distinct_sellers_are_counted_not_summed(
        self, items: pd.DataFrame, products: pd.DataFrame
    ) -> None:
        """Three items but only two sellers: two independent shipments."""
        assert aggregate_items(items, products).loc["order-B", "n_sellers"] == 2

    def test_dimensions_take_the_maximum_not_the_sum(
        self, items: pd.DataFrame, products: pd.DataFrame
    ) -> None:
        """Three small boxes do not make one tall box.

        The largest single item is what constrains handling, so dimensions
        are a max while weight and volume are sums.
        """
        result = aggregate_items(items, products).loc["order-B"]
        assert result["product_length_cm"] == 30.0
        assert result["product_height_cm"] == 10.0
        assert result["product_width_cm"] == 20.0

    def test_volume_is_summed_per_item_not_computed_from_max_dimensions(
        self, items: pd.DataFrame, products: pd.DataFrame
    ) -> None:
        # 30*10*20 + 10*5*8 + 20*8*15 = 6000 + 400 + 2400 = 8800
        assert aggregate_items(items, products).loc["order-B", "product_volume_cm3"] == 8800.0

    def test_category_comes_from_the_most_expensive_item(
        self, items: pd.DataFrame, products: pd.DataFrame
    ) -> None:
        """order-B's priciest line is prod-2 at 50, so beleza_saude wins."""
        result = aggregate_items(items, products)
        assert result.loc["order-B", "product_category_name"] == "beleza_saude"
        assert result.loc["order-A", "product_category_name"] == "cama_mesa_banho"

    def test_shipping_limit_takes_the_earliest_deadline(
        self, items: pd.DataFrame, products: pd.DataFrame
    ) -> None:
        """The tightest deadline is the one that binds the order."""
        result = aggregate_items(items, products)
        assert result.loc["order-B", "shipping_limit_date"] == ts("2017-05-08")

    def test_one_row_per_order(
        self, items: pd.DataFrame, products: pd.DataFrame
    ) -> None:
        result = aggregate_items(items, products)
        assert len(result) == 2
        assert result.index.is_unique

    def test_unknown_product_leaves_attributes_missing(
        self, items: pd.DataFrame, products: pd.DataFrame
    ) -> None:
        """A product absent from the products table must not drop the order."""
        result = aggregate_items(items, products.iloc[:1])
        assert len(result) == 2
        assert pd.isna(result.loc["order-B", "product_category_name"]) or result.loc[
            "order-B", "product_category_name"
        ] == "cama_mesa_banho"


class TestTranslateCategories:
    def test_known_category_is_translated(self) -> None:
        frame = pd.DataFrame({"product_category_name": ["cama_mesa_banho"]})
        translation = pd.DataFrame(
            {
                "product_category_name": ["cama_mesa_banho"],
                "product_category_name_english": ["bed_bath_table"],
            }
        )
        assert translate_categories(frame, translation).iloc[0] == "bed_bath_table"

    def test_untranslated_category_keeps_its_portuguese_name(self) -> None:
        """Two categories in the real data have no translation entry.

        A known Portuguese name is more useful than NaN, so the fallback
        keeps it rather than discarding the information.
        """
        frame = pd.DataFrame({"product_category_name": ["pc_gamer"]})
        translation = pd.DataFrame(
            {
                "product_category_name": ["cama_mesa_banho"],
                "product_category_name_english": ["bed_bath_table"],
            }
        )
        assert translate_categories(frame, translation).iloc[0] == "pc_gamer"

    def test_output_is_named_product_category(self) -> None:
        frame = pd.DataFrame({"product_category_name": ["x"]})
        translation = pd.DataFrame(
            {"product_category_name": [], "product_category_name_english": []}
        )
        assert translate_categories(frame, translation).name == "product_category"


class TestBuildFeatures:
    @pytest.fixture
    def joined(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "customer_zip_prefix": [1001],
                "customer_state": ["SP"],
                "seller_zip_prefix": [2002],
                "seller_state": ["RJ"],
                "distance_km": [357.0],
                "product_category": ["bed_bath_table"],
                "product_weight_g": [1000.0],
                "product_length_cm": [30.0],
                "product_height_cm": [10.0],
                "product_width_cm": [20.0],
                "product_volume_cm3": [6000.0],
                "n_items": [2],
                "n_sellers": [1],
                "price_total": [100.0],
                "freight_total": [25.0],
                "order_estimated_delivery_date": [ts("2017-05-20 00:00:00")],
                "order_purchase_timestamp": [ts("2017-05-04 15:30:00")],
                "shipping_limit_date": [ts("2017-05-08 15:30:00")],
            }
        )

    def test_promised_days_is_the_gap_to_the_estimate(
        self, joined: pd.DataFrame
    ) -> None:
        # 2017-05-04 15:30 to 2017-05-20 00:00 is 15 days and 8.5 hours
        value = build_features(joined)["promised_days"].iloc[0]
        assert value == pytest.approx(15 + 8.5 / 24.0, abs=1e-6)

    def test_shipping_limit_gap_is_measured_from_purchase(
        self, joined: pd.DataFrame
    ) -> None:
        assert build_features(joined)["shipping_limit_gap_days"].iloc[0] == pytest.approx(4.0)

    def test_freight_ratio_is_freight_over_goods_value(
        self, joined: pd.DataFrame
    ) -> None:
        assert build_features(joined)["freight_ratio"].iloc[0] == pytest.approx(0.25)

    def test_zero_price_gives_nan_ratio_not_infinity(
        self, joined: pd.DataFrame
    ) -> None:
        """A handful of real orders are recorded at zero goods value.

        Dividing by it would produce inf, which would poison tree splits and
        any scaling. NaN is the honest answer.
        """
        joined.loc[0, "price_total"] = 0.0
        value = build_features(joined)["freight_ratio"].iloc[0]
        assert np.isnan(value)

    def test_purchase_time_parts_are_extracted(self, joined: pd.DataFrame) -> None:
        features = build_features(joined)
        assert features["purchase_hour"].iloc[0] == 15
        assert features["purchase_weekday"].iloc[0] == 3  # a Thursday
        assert features["purchase_month"].iloc[0] == 5

    def test_no_forbidden_column_survives_into_the_features(
        self, joined: pd.DataFrame
    ) -> None:
        """The joined frame holds timestamps; the features must not.

        build_features consumes the dates to compute gaps and must not pass
        the raw dates through, or the leakage guard would reject the result.
        """
        from src.leakage import assert_features_allowed

        features = build_features(joined)
        assert_features_allowed(features.columns)
        assert "order_purchase_timestamp" not in features.columns
        assert "order_estimated_delivery_date" not in features.columns
        assert "shipping_limit_date" not in features.columns

    def test_categoricals_are_category_dtype_for_lightgbm(
        self, joined: pd.DataFrame
    ) -> None:
        features = build_features(joined)
        for column in ("customer_state", "seller_state", "product_category"):
            assert isinstance(features[column].dtype, pd.CategoricalDtype)
