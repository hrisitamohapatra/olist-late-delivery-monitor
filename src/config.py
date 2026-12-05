"""Single source of truth for paths, the feature policy, the split rule and costs.

Every other module imports from here instead of hard-coding a path, a column
name or a threshold. That way there is exactly one place to change, and the
leakage tests can check the real policy rather than a copy of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------
# Paths. Everything is derived from the repo root so the project works no
# matter which directory you launch Python from.
# --------------------------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_RAW: Path = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM: Path = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED: Path = PROJECT_ROOT / "data" / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
MONITORING_OUTPUTS: Path = PROJECT_ROOT / "monitoring" / "outputs"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
MLRUNS_DIR: Path = PROJECT_ROOT / "mlruns"

# The nine files of the Kaggle dataset, keyed by the short name used in code.
RAW_FILES: dict[str, str] = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

# --------------------------------------------------------------------------
# Target
# --------------------------------------------------------------------------

TARGET: str = "is_late"
"""1 when order_delivered_customer_date > order_estimated_delivery_date.

Defined for delivered orders only. Cancelled, unavailable and otherwise
undelivered orders have no outcome and are dropped in Stage 2, with the
dropped counts reported.
"""

DELIVERED_STATUS: str = "delivered"

# --------------------------------------------------------------------------
# Feature policy. The model scores an order at PURCHASE time, so a feature is
# allowed only if its value is knowable the moment the customer checks out.
# --------------------------------------------------------------------------

ALLOWED_FEATURES: tuple[str, ...] = (
    # Where it is going and where it comes from
    "customer_zip_prefix",
    "customer_state",
    "seller_zip_prefix",
    "seller_state",
    "distance_km",
    # What is in the box
    "product_category",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
    "product_volume_cm3",
    "n_items",
    "n_sellers",
    # What it costs
    "price_total",
    "freight_total",
    "freight_ratio",
    # What was promised at checkout
    "promised_days",
    "shipping_limit_gap_days",
    # When it was bought
    "purchase_hour",
    "purchase_weekday",
    "purchase_month",
    # Optional seller history, computed only from orders DELIVERED STRICTLY
    # BEFORE this order's purchase timestamp (Stage 3, with a leakage test).
    "seller_past_order_count",
    "seller_past_late_rate",
)

FEATURES_EXCLUDED_BY_SELECTION: tuple[str, ...] = ()
"""Approved features nonetheless dropped from the model, on selection evidence.

Currently empty, and the history is worth keeping because it is a lesson in
how easily a single evaluation window misleads.

`purchase_month` was briefly excluded here. Selected on one two-month window
it looked harmful - removing it took validation PR-AUC from 0.1281 to 0.1629,
and the story was compelling: the feature had learned "March is bad" from
March 2018 at 18.96% late, which cannot extrapolate to next March.

Re-measured across five rolling-origin folds spanning 2.85% to 18.96% late,
that reversed. Keeping the month scores 1.956 mean lift against 1.850 without
it. The original finding was an artefact of which two months happened to be
the validation window, not a property of the feature.

The transferable lesson is therefore not about months at all: **a feature
ablation measured on one period is not evidence.** The reasoning that
justified the exclusion was sound in the abstract and simply wrong here."""

IDENTIFIER_COLUMNS: tuple[str, ...] = (
    "order_id",
    "customer_id",
    "customer_unique_id",
    "seller_id",
    "product_id",
    "review_id",
)
"""Kept as join keys during the data build, never fed to the model and never
written to a log, a monitoring output or a docs file."""

FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        # Anything recorded after the purchase moment
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_status",
        # Known only once delivery happened, and used to build the target
        "delivery_days",
        "delay_days",
        "is_late",
        # Review data: written after delivery
        "review_id",
        "review_score",
        "review_comment_title",
        "review_comment_message",
        "review_creation_date",
        "review_answer_timestamp",
        # Payment data: excluded by the project's own rule
        "payment_sequential",
        "payment_type",
        "payment_installments",
        "payment_value",
    }
)

FORBIDDEN_PATTERNS: tuple[str, ...] = (
    "delivered",
    "approved",
    "review",
    "payment",
    "status",
    "carrier",
)
"""Substring guard, so a newly engineered column such as
``days_to_carrier_handoff`` is caught even though nobody added it to
FORBIDDEN_COLUMNS by hand. Checked case-insensitively."""

# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

PRIMARY_METRIC: str = "pr_auc"
"""Average precision. Late orders are the minority class and the cost of a
mistake is asymmetric, so ROC-AUC would flatter the model; PR-AUC tracks
performance on the class we actually care about."""

RANDOM_SEED: int = 42
BOOTSTRAP_RESAMPLES: int = 1_000
BOOTSTRAP_CONFIDENCE: float = 0.95


@dataclass(frozen=True)
class SplitConfig:
    """Time-ordered split. No shuffling, no random split, ever.

    Orders are sorted by order_purchase_timestamp and cut at fixed dates, so
    the model is always validated on orders that were placed after everything
    it was trained on. A random split would let December orders train a model
    scored on November ones, which inflates results and cannot happen in
    production.

    The cutoffs below were chosen at the end of Stage 2 from the real monthly
    order counts and late rates, and approved before any model was fitted
    ("Option A"). Bounds are left-inclusive, right-exclusive on the purchase
    timestamp.

        train : purchase <  2018-04-01   64,320 orders, 7.95% late
        valid : Apr-May 2018             13,547 orders, 5.53% late
        test  : Jun-Jul 2018             12,252 orders, 2.28% late
        replay: Apr-Aug 2018 (Stage 5)   32,150 orders

    Why these: the decision threshold is picked on validation and applied to
    test, so the prevalence gap between those two windows is what decides
    whether it transfers. This option has the smallest gap of the three
    candidates considered (2.4x, against 3.0x for both alternatives), the
    validation rate closest to the long-run 6.77%, and the largest training
    set. It also places the Feb-Mar 2018 deterioration (14.1% and 19.0% late)
    inside training, where the model can learn that regime, rather than in
    validation, where it would have skewed the threshold towards over-flagging.

    The known cost: the test window holds only 279 late orders, so the final
    PR-AUC carries a wide bootstrap interval. That interval is reported rather
    than hidden.

    The replay window deliberately overlaps validation and test. It is a
    simulation of production for Stage 5 - a model trained to March really
    would face April onwards - so its rolling PR-AUC is a monitoring signal,
    not a held-out score. The one clean number is the test metric.
    """

    train_end: str | None = "2018-04-01"
    valid_end: str | None = "2018-06-01"
    test_end: str | None = "2018-08-01"
    replay_end: str | None = "2018-09-01"

    def is_configured(self) -> bool:
        return all(
            cut is not None
            for cut in (self.train_end, self.valid_end, self.test_end, self.replay_end)
        )


SPLIT = SplitConfig()


@dataclass(frozen=True)
class CostConfig:
    """ASSUMED PLACEHOLDER COSTS - NOT measured, NOT from Olist.

    Olist publishes no figures for what a late delivery costs, so these are
    invented numbers used only to turn predicted probabilities into a
    decision threshold. They are stated openly in the README and the model
    card. Every threshold and saving derived from them is therefore
    conditional on the ratio below, and the sensible way to read it is "how
    does the threshold move as the ratio changes", not "we saved X reais".

    cost_false_negative: a late order nobody warned the customer about.
        Stands in for a support contact, a refund request and lost goodwill.
    cost_false_positive: an on-time order we needlessly intervened on.
        Stands in for the cost of a proactive apology or shipping upgrade.
    """

    cost_false_negative: float = 20.0  # PLACEHOLDER (currency units)
    cost_false_positive: float = 5.0  # PLACEHOLDER (currency units)
    is_placeholder: bool = True

    @property
    def ratio(self) -> float:
        """How much worse a miss is than a false alarm. Drives the threshold."""
        return self.cost_false_negative / self.cost_false_positive


COSTS = CostConfig()

# --------------------------------------------------------------------------
# Serving
# --------------------------------------------------------------------------

API_HOST: str = "127.0.0.1"
API_PORT: int = 8000
CORS_ALLOWED_ORIGINS: tuple[str, ...] = ("http://localhost:5173",)
MODEL_ARTIFACT_MAX_MB: float = 10.0
