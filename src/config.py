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

    The four cutoffs are deliberately None here. Stage 2 prints the real
    monthly order counts and late rates and proposes concrete dates for
    approval; filling them in before looking at the data would be guessing.
    """

    train_end: str | None = None
    valid_end: str | None = None
    test_end: str | None = None
    replay_end: str | None = None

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
