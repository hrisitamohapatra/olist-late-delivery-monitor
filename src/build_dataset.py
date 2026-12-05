"""Joining nine tables into one row per order, with the target and features.

This is the module where most of the project's honesty lives, so it is worth
reading slowly. Three things happen here, deliberately kept apart:

  1. **The join** - nine tables collapse to one row per order. Orders contain
     many items, so anything item-level has to be aggregated, and every
     aggregation choice is a modelling decision that is documented below.
  2. **The target** - late or not, for delivered orders only, with every
     excluded order counted rather than silently dropped.
  3. **The features** - only columns knowable at purchase time, checked
     against the policy in src/config.py before they are returned.

The split between features, label and metadata is physical, not a convention:
`build_dataset` returns three separate objects. The label and the delivery
date live in `meta`, never in `X`, so a careless `df.drop(columns=[target])`
cannot accidentally leave a leaky column behind.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ALLOWED_FEATURES, DATA_RAW, DELIVERED_STATUS, TARGET
from src.data_load import load_raw
from src.geo import attach_distance, zip_prefix_centroids
from src.leakage import assert_features_allowed

SECONDS_PER_DAY: float = 86_400.0


@dataclass
class ExclusionReport:
    """How many orders were dropped, and why. Reported, never hidden.

    Aggregate counts only - no identifiers - so this is safe to print and to
    write into docs/.
    """

    total_orders: int = 0
    status_counts: dict[str, int] = field(default_factory=dict)
    not_delivered: int = 0
    delivered_missing_delivery_date: int = 0
    missing_estimated_date: int = 0
    missing_purchase_date: int = 0
    no_items: int = 0
    kept: int = 0

    def as_dict(self) -> dict[str, object]:
        return {
            "total_orders": self.total_orders,
            "status_counts": self.status_counts,
            "excluded_not_delivered": self.not_delivered,
            "excluded_delivered_missing_delivery_date": (
                self.delivered_missing_delivery_date
            ),
            "excluded_missing_estimated_date": self.missing_estimated_date,
            "excluded_missing_purchase_date": self.missing_purchase_date,
            "excluded_no_items": self.no_items,
            "kept_for_modelling": self.kept,
        }


@dataclass
class OrderDataset:
    """The Stage 2 output, split so that leakage is structurally impossible.

    X:    approved purchase-time features only. Passed through the leakage
          guard before this object is constructed.
    y:    the binary target, aligned to X by index.
    meta: order_id, the purchase timestamp (for the time-based split) and the
          actual delivery date (needed by Stage 5 to simulate when a label
          would really have arrived). Never fed to the model.
    """

    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame
    exclusions: ExclusionReport

    def __len__(self) -> int:
        return len(self.X)


# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------


def build_target(orders: pd.DataFrame) -> pd.Series:
    """late = delivered strictly after the estimated date.

    Strictly: arriving *on* the promised date is keeping the promise, so
    equality is on time. Olist's estimated date is a date at midnight while
    the delivery timestamp has a time of day, which would make a same-day
    delivery at 14:00 look late. Both sides are therefore compared at
    calendar-date granularity, which is also how a customer reads the promise.
    """
    delivered_day = orders["order_delivered_customer_date"].dt.normalize()
    promised_day = orders["order_estimated_delivery_date"].dt.normalize()
    return (delivered_day > promised_day).astype("int8").rename(TARGET)


# ---------------------------------------------------------------------------
# The join
# ---------------------------------------------------------------------------


def aggregate_items(
    order_items: pd.DataFrame, products: pd.DataFrame
) -> pd.DataFrame:
    """Collapse the item rows of an order into one row.

    Aggregation choices, all of which are judgement calls worth defending:

    * `n_items`      - number of item lines in the order.
    * `n_sellers`    - distinct sellers. More sellers means more independent
                       shipments, each able to be the slow one.
    * `price_total`,
      `freight_total`- summed: the order's totals are what the customer paid.
    * `product_weight_g`,
      `product_volume_cm3`
                     - summed across items: the whole consignment's bulk is
                       what has to be moved.
    * dimensions     - the **maximum** across items, not the sum. Three small
                       boxes do not make one tall box; the largest single
                       item is what constrains handling.
    * `product_category`
                     - taken from the **highest-priced** item, as the order's
                       headline product. Averaging categories is meaningless
                       and one-hot-encoding every category present would
                       explode the feature count for little gain.
    * `shipping_limit_gap_days`
                     - from the **earliest** shipping limit across items: the
                       tightest deadline is the one that binds.
    """
    items = order_items.merge(
        products[
            [
                "product_id",
                "product_category_name",
                "product_weight_g",
                "product_length_cm",
                "product_height_cm",
                "product_width_cm",
            ]
        ],
        on="product_id",
        how="left",
    )

    items["item_volume_cm3"] = (
        items["product_length_cm"] * items["product_height_cm"] * items["product_width_cm"]
    )

    grouped = items.groupby("order_id", sort=False)
    aggregated = grouped.agg(
        n_items=("order_item_id", "size"),
        n_sellers=("seller_id", "nunique"),
        price_total=("price", "sum"),
        freight_total=("freight_value", "sum"),
        product_weight_g=("product_weight_g", "sum"),
        product_volume_cm3=("item_volume_cm3", "sum"),
        product_length_cm=("product_length_cm", "max"),
        product_height_cm=("product_height_cm", "max"),
        product_width_cm=("product_width_cm", "max"),
        shipping_limit_date=("shipping_limit_date", "min"),
    )

    # The order's "primary" item: the most expensive line. Sorting puts it
    # first within each order, so `.first()` picks it out.
    primary = (
        items.sort_values(["order_id", "price"], ascending=[True, False])
        .groupby("order_id", sort=False)[["seller_id", "product_category_name"]]
        .first()
    )

    return aggregated.join(primary)


def translate_categories(
    frame: pd.DataFrame, translation: pd.DataFrame
) -> pd.Series:
    """Portuguese category name to English, for readable SHAP plots.

    Untranslated categories keep their Portuguese name rather than becoming
    NaN - a known category is more useful than a missing one, and two of the
    categories in the data genuinely have no entry in the translation file.
    """
    mapping = dict(
        zip(
            translation["product_category_name"],
            translation["product_category_name_english"],
            strict=False,
        )
    )
    return (
        frame["product_category_name"]
        .map(lambda name: mapping.get(name, name))
        .astype("string")
        .rename("product_category")
    )


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def build_features(joined: pd.DataFrame) -> pd.DataFrame:
    """Derive the purchase-time features from the joined frame.

    Every column produced here must already appear in ALLOWED_FEATURES; the
    guard at the end of `build_dataset` enforces it.
    """
    features = pd.DataFrame(index=joined.index)

    # Geography
    features["customer_zip_prefix"] = joined["customer_zip_prefix"]
    features["customer_state"] = joined["customer_state"].astype("category")
    features["seller_zip_prefix"] = joined["seller_zip_prefix"]
    features["seller_state"] = joined["seller_state"].astype("category")
    features["distance_km"] = joined["distance_km"]

    # Product and order size
    features["product_category"] = joined["product_category"].astype("category")
    for column in (
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
        "product_volume_cm3",
        "n_items",
        "n_sellers",
    ):
        features[column] = joined[column]

    # Money. freight_ratio is freight as a share of goods value: a cheap item
    # with expensive shipping is a different proposition from a costly one
    # with free delivery, and the ratio captures that in a way neither raw
    # number does alone. Guard against a zero price_total (a handful of orders
    # are recorded at zero) rather than producing an infinity.
    features["price_total"] = joined["price_total"]
    features["freight_total"] = joined["freight_total"]
    features["freight_ratio"] = np.where(
        joined["price_total"] > 0,
        joined["freight_total"] / joined["price_total"],
        np.nan,
    )

    # The promise itself. This is the single most important feature: lateness
    # is defined relative to it, so a generous promise is easy to keep.
    features["promised_days"] = (
        joined["order_estimated_delivery_date"] - joined["order_purchase_timestamp"]
    ).dt.total_seconds() / SECONDS_PER_DAY

    # How long the seller has to hand the parcel over. Agreed at purchase, so
    # allowed; the handover *event* is not.
    features["shipping_limit_gap_days"] = (
        joined["shipping_limit_date"] - joined["order_purchase_timestamp"]
    ).dt.total_seconds() / SECONDS_PER_DAY

    # Timing. Kept as plain integers: LightGBM splits on them happily, and
    # cyclical encoding adds complexity for no measured gain at this stage.
    purchase = joined["order_purchase_timestamp"]
    features["purchase_hour"] = purchase.dt.hour.astype("int16")
    features["purchase_weekday"] = purchase.dt.day_of_week.astype("int16")
    features["purchase_month"] = purchase.dt.month.astype("int16")

    return features


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def build_dataset(raw_dir: Path = DATA_RAW) -> OrderDataset:
    """Load, join, filter, build the target and the features.

    Returns features, label and metadata as three separate objects, with the
    exclusion accounting alongside.
    """
    raw = load_raw(raw_dir=raw_dir)
    orders = raw["orders"]

    report = ExclusionReport(total_orders=len(orders))
    report.status_counts = {
        str(status): int(count)
        for status, count in orders["order_status"].value_counts().items()
    }

    # 1. Delivered orders only. A cancelled order has no delivery outcome; it
    #    is not an on-time one, so it cannot be a negative example.
    delivered = orders.loc[orders["order_status"] == DELIVERED_STATUS].copy()
    report.not_delivered = report.total_orders - len(delivered)

    # 2. A delivered order with no delivery timestamp has no usable label.
    before = len(delivered)
    delivered = delivered.loc[delivered["order_delivered_customer_date"].notna()]
    report.delivered_missing_delivery_date = before - len(delivered)

    before = len(delivered)
    delivered = delivered.loc[delivered["order_estimated_delivery_date"].notna()]
    report.missing_estimated_date = before - len(delivered)

    before = len(delivered)
    delivered = delivered.loc[delivered["order_purchase_timestamp"].notna()]
    report.missing_purchase_date = before - len(delivered)

    # 3. The join. Item aggregates first, then the party tables.
    item_aggregates = aggregate_items(raw["order_items"], raw["products"])

    joined = delivered.merge(
        item_aggregates, left_on="order_id", right_index=True, how="inner"
    )
    report.no_items = len(delivered) - len(joined)

    joined = joined.merge(
        raw["customers"][
            ["customer_id", "customer_zip_code_prefix", "customer_state"]
        ].rename(columns={"customer_zip_code_prefix": "customer_zip_prefix"}),
        on="customer_id",
        how="left",
    )
    joined = joined.merge(
        raw["sellers"][
            ["seller_id", "seller_zip_code_prefix", "seller_state"]
        ].rename(columns={"seller_zip_code_prefix": "seller_zip_prefix"}),
        on="seller_id",
        how="left",
    )

    joined["product_category"] = translate_categories(
        joined, raw["category_translation"]
    )
    joined["distance_km"] = attach_distance(
        joined, zip_prefix_centroids(raw["geolocation"])
    )

    joined = joined.reset_index(drop=True)
    report.kept = len(joined)

    # 4. Target, features, metadata - built separately and kept separate.
    y = build_target(joined)
    X = build_features(joined)
    # `seller_id` rides in meta, not in X. Stage 3's seller-history features
    # need it to group orders by seller, but the model must never see the
    # identifier itself - that would let it memorise individual sellers
    # instead of learning from their behaviour.
    meta = joined[
        [
            "order_id",
            "seller_id",
            "order_purchase_timestamp",
            "order_estimated_delivery_date",
            "order_delivered_customer_date",
        ]
    ].copy()

    # 5. The gate. Raises if anything unapproved reached the feature matrix.
    assert_features_allowed(X.columns)
    _assert_feature_order(X)

    return OrderDataset(X=X, y=y, meta=meta, exclusions=report)


def _assert_feature_order(X: pd.DataFrame) -> None:
    """Features that exist must be a subset of the approved list, in order.

    Stage 3 adds the two optional seller-history features, so a missing
    approved column is fine; an unexpected one is not, and `build_dataset`
    has already checked for that. This only guards against a silent
    duplicate.
    """
    if len(X.columns) != len(set(X.columns)):
        duplicated = sorted({c for c in X.columns if list(X.columns).count(c) > 1})
        raise ValueError(f"duplicate feature columns: {duplicated}")
    unknown = set(X.columns) - set(ALLOWED_FEATURES)
    if unknown:
        raise ValueError(f"unapproved feature columns: {sorted(unknown)}")
