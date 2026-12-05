"""Request and response shapes for the API, validated by Pydantic.

### What the caller sends, and why it is not simply "the 23 features"

The model needs 23 features, but several are pure arithmetic on things a
checkout already knows - volume is length x height x width, promised days is
the gap between two dates the customer can see. Asking a caller to compute
those would be asking them to reimplement feature engineering and to get it
right, which is how a serving pipeline drifts away from its training
pipeline. So the API accepts the natural inputs and derives the rest itself,
using the same formulas as `src/build_dataset.py`.

Two features cannot be derived from a request alone:

* **`distance_km`** needs a zip-prefix to latitude/longitude table. That
  table is zip-level Olist data, which this project's licence rules forbid
  committing, so it cannot ship with the API. The caller supplies the
  distance or leaves it null.
* **`seller_past_order_count` / `seller_past_late_rate`** need a store of
  delivered order history. The API is stateless by design and has no such
  store, so these are supplied or left null.

Null is a legitimate answer in all three cases: the model was trained with
these values missing for some orders (0.49% of distances, and every seller's
first order), so missingness is a case it has genuinely seen.

No identifier appears anywhere in this file. The API never accepts an
`order_id`, `customer_id` or `seller_id`, which is the simplest possible way
to guarantee it never logs one.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, Field, computed_field, model_validator

SECONDS_PER_DAY: float = 86_400.0

# Brazilian zip-code prefixes are five digits; the dataset's range is
# 1001-99980. State codes are the two-letter federal units.
ZipPrefix = Annotated[int, Field(ge=1000, le=99999)]
StateCode = Annotated[str, Field(min_length=2, max_length=2, pattern=r"^[A-Za-z]{2}$")]


class PredictRequest(BaseModel):
    """One order, as it is known at the moment of purchase."""

    model_config = {
        "extra": "forbid",
        "json_schema_extra": {
            # An invented order, not a row from the dataset. Every figure here
            # was chosen by hand to be plausible - a 1.8 kg item, 40x20x30 cm,
            # two items from one seller - precisely so that no real Olist
            # record is reproduced in the OpenAPI schema, in the dashboard's
            # pre-filled form, or in any screenshot taken of either. The
            # licence forbids redistributing rows; it does not forbid
            # resembling one.
            "examples": [
                {
                    "customer_zip_prefix": 22790,
                    "customer_state": "RJ",
                    "seller_zip_prefix": 14940,
                    "seller_state": "SP",
                    "distance_km": 357.0,
                    "product_category": "bed_bath_table",
                    "product_weight_g": 1800.0,
                    "product_length_cm": 40.0,
                    "product_height_cm": 20.0,
                    "product_width_cm": 30.0,
                    "n_items": 2,
                    "n_sellers": 1,
                    "price_total": 149.9,
                    "freight_total": 27.5,
                    "purchase_timestamp": "2018-06-14T15:30:00",
                    "estimated_delivery_date": "2018-07-05T00:00:00",
                    "shipping_limit_date": "2018-06-20T15:30:00",
                    "seller_past_order_count": 85,
                    "seller_past_late_rate": 0.07,
                }
            ]
        },
    }

    # --- where it is going, and from where ---
    customer_zip_prefix: ZipPrefix = Field(
        description="First five digits of the customer's Brazilian zip code."
    )
    customer_state: StateCode = Field(description="Two-letter state code, e.g. SP.")
    seller_zip_prefix: ZipPrefix
    seller_state: StateCode
    distance_km: float | None = Field(
        default=None,
        ge=0.0,
        le=10_000.0,
        description=(
            "Great-circle seller-to-customer distance. Optional: the API has "
            "no zip-code geolocation table, so leave it null if unknown - the "
            "model handles a missing distance natively."
        ),
    )

    # --- what is in the box ---
    product_category: str | None = Field(
        default=None,
        max_length=100,
        description="English category name. An unseen category is tolerated.",
    )
    product_weight_g: float = Field(ge=0.0, le=1_000_000.0)
    product_length_cm: float = Field(gt=0.0, le=500.0)
    product_height_cm: float = Field(gt=0.0, le=500.0)
    product_width_cm: float = Field(gt=0.0, le=500.0)
    n_items: int = Field(ge=1, le=100, description="Number of item lines.")
    n_sellers: int = Field(ge=1, le=100, description="Distinct sellers in the order.")

    # --- money ---
    price_total: float = Field(ge=0.0, le=1_000_000.0)
    freight_total: float = Field(ge=0.0, le=100_000.0)

    # --- the promise, and when it was made ---
    purchase_timestamp: datetime
    estimated_delivery_date: datetime = Field(
        description="The delivery date promised to the customer at checkout."
    )
    shipping_limit_date: datetime | None = Field(
        default=None,
        description="Seller's handover deadline, agreed at purchase.",
    )

    # --- optional seller history ---
    seller_past_order_count: int | None = Field(default=None, ge=0, le=100_000)
    seller_past_late_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    # ------------------------------------------------------------------
    # Cross-field validation: the checks a single field cannot make
    # ------------------------------------------------------------------

    @model_validator(mode="after")
    def check_promise_is_in_the_future(self) -> PredictRequest:
        """The promised date must be after the purchase.

        Otherwise `promised_days` is zero or negative, which no real order
        has, and the model would be extrapolating outside everything it has
        seen. Better a clear 422 than a confident meaningless score.
        """
        if self.estimated_delivery_date <= self.purchase_timestamp:
            raise ValueError(
                "estimated_delivery_date must be after purchase_timestamp; "
                f"got {self.estimated_delivery_date.isoformat()} "
                f"against {self.purchase_timestamp.isoformat()}"
            )
        return self

    @model_validator(mode="after")
    def check_shipping_limit_is_not_before_purchase(self) -> PredictRequest:
        if (
            self.shipping_limit_date is not None
            and self.shipping_limit_date < self.purchase_timestamp
        ):
            raise ValueError(
                "shipping_limit_date cannot be before purchase_timestamp"
            )
        return self

    @model_validator(mode="after")
    def check_sellers_do_not_outnumber_items(self) -> PredictRequest:
        """An order cannot involve more sellers than it has item lines."""
        if self.n_sellers > self.n_items:
            raise ValueError(
                f"n_sellers ({self.n_sellers}) cannot exceed n_items "
                f"({self.n_items})"
            )
        return self

    @model_validator(mode="after")
    def check_seller_history_is_self_consistent(self) -> PredictRequest:
        """A late rate with no orders behind it is not a number.

        This mirrors how the feature is built in training: a seller with no
        delivered history gets count 0 and rate null, never count 0 and a
        rate. Accepting the inconsistent pair would feed the model something
        that cannot occur in its training data.
        """
        if self.seller_past_order_count == 0 and self.seller_past_late_rate is not None:
            raise ValueError(
                "seller_past_late_rate must be null when "
                "seller_past_order_count is 0: a rate over no orders is undefined"
            )
        if self.seller_past_order_count is None and self.seller_past_late_rate is not None:
            raise ValueError(
                "seller_past_late_rate requires seller_past_order_count"
            )
        return self

    # ------------------------------------------------------------------
    # Derived features - the same arithmetic as src/build_dataset.py
    # ------------------------------------------------------------------

    @computed_field  # type: ignore[prop-decorator]
    @property
    def promised_days(self) -> float:
        """Days between purchase and the promised delivery date.

        The single most important feature: lateness is defined relative to
        this, so a generous promise is easy to keep.
        """
        delta = self.estimated_delivery_date - self.purchase_timestamp
        return delta.total_seconds() / SECONDS_PER_DAY

    @computed_field  # type: ignore[prop-decorator]
    @property
    def shipping_limit_gap_days(self) -> float | None:
        if self.shipping_limit_date is None:
            return None
        delta = self.shipping_limit_date - self.purchase_timestamp
        return delta.total_seconds() / SECONDS_PER_DAY

    @computed_field  # type: ignore[prop-decorator]
    @property
    def product_volume_cm3(self) -> float:
        return self.product_length_cm * self.product_height_cm * self.product_width_cm

    @computed_field  # type: ignore[prop-decorator]
    @property
    def freight_ratio(self) -> float | None:
        """Freight as a share of goods value.

        None rather than infinity when the goods are free, matching the
        training-time guard: a handful of real orders are recorded at zero
        price, and an infinity would poison any downstream scaling.
        """
        if self.price_total <= 0:
            return None
        return self.freight_total / self.price_total

    @computed_field  # type: ignore[prop-decorator]
    @property
    def purchase_hour(self) -> int:
        return self.purchase_timestamp.hour

    @computed_field  # type: ignore[prop-decorator]
    @property
    def purchase_weekday(self) -> int:
        """Monday = 0, matching pandas' `day_of_week`."""
        return self.purchase_timestamp.weekday()

    @computed_field  # type: ignore[prop-decorator]
    @property
    def purchase_month(self) -> int:
        return self.purchase_timestamp.month

    def to_feature_row(self) -> dict[str, object]:
        """The 23 model features, named exactly as training named them."""
        return {
            "customer_zip_prefix": self.customer_zip_prefix,
            "customer_state": self.customer_state.upper(),
            "seller_zip_prefix": self.seller_zip_prefix,
            "seller_state": self.seller_state.upper(),
            "distance_km": self.distance_km,
            "product_category": self.product_category,
            "product_weight_g": self.product_weight_g,
            "product_length_cm": self.product_length_cm,
            "product_height_cm": self.product_height_cm,
            "product_width_cm": self.product_width_cm,
            "product_volume_cm3": self.product_volume_cm3,
            "n_items": self.n_items,
            "n_sellers": self.n_sellers,
            "price_total": self.price_total,
            "freight_total": self.freight_total,
            "freight_ratio": self.freight_ratio,
            "promised_days": self.promised_days,
            "shipping_limit_gap_days": self.shipping_limit_gap_days,
            "purchase_hour": self.purchase_hour,
            "purchase_weekday": self.purchase_weekday,
            "purchase_month": self.purchase_month,
            "seller_past_order_count": self.seller_past_order_count,
            "seller_past_late_rate": self.seller_past_late_rate,
        }


class Reason(BaseModel):
    """One feature's contribution to this order's score.

    `contribution` is in log-odds and is an **exact** SHAP value, because the
    served model is linear: the SHAP value of feature j is
    `coef_j * (x_j - mean_j)`. Positive means the feature pushed this order
    towards late.
    """

    feature: str
    contribution: float
    direction: str = Field(description='"increases risk" or "reduces risk"')
    value: str | None = Field(
        default=None, description="The feature's value for this order, as text."
    )


class PredictResponse(BaseModel):
    """The score, the decision, and why."""

    late_probability: float = Field(
        ge=0.0, le=1.0, description="Calibrated probability the order arrives late."
    )
    flagged: bool = Field(description="Whether the probability reaches the threshold.")
    threshold: float = Field(description="The decision threshold, fixed at training.")
    top_reasons: list[Reason]
    model_trained_at: str
    caveats: list[str] = Field(
        description=(
            "Honest limitations attached to every prediction rather than "
            "buried in documentation."
        )
    )


class HealthResponse(BaseModel):
    """Liveness plus enough detail to diagnose a bad deployment."""

    status: str
    model_loaded: bool
    model_trained_at: str | None = None
    threshold: float | None = None
    n_features: int | None = None
    monitoring_outputs_available: dict[str, bool] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """A single error envelope, so every failure looks the same."""

    error: str
    detail: str
    fields: list[dict[str, object]] | None = None
