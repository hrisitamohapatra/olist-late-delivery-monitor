"""Shared synthetic fixtures.

Every fixture here is made up. No real Olist row is ever committed to this
repo: the dataset is CC BY-NC-SA 4.0 and redistributing it is not permitted,
and the IDs are personal-ish data we have no business publishing. These
fixtures let the whole test suite - and CI - run on a machine that has never
seen data/raw/.
"""

from __future__ import annotations

import pytest

from src.config import ALLOWED_FEATURES


@pytest.fixture
def synthetic_feature_columns() -> list[str]:
    """A clean feature matrix header: exactly the approved features."""
    return list(ALLOWED_FEATURES)


@pytest.fixture
def synthetic_order_rows() -> list[dict[str, object]]:
    """Three invented orders, shaped like the joined Stage 2 table.

    The IDs are obviously fake ('order-0001'), not 32-character hex strings,
    so nobody can mistake them for Olist identifiers and the pre-copy scan
    stays clean.
    """
    return [
        {
            "order_id": "order-0001",
            "customer_zip_prefix": 1001,
            "customer_state": "SP",
            "seller_zip_prefix": 2002,
            "seller_state": "SP",
            "distance_km": 12.5,
            "product_category": "furniture_decor",
            "product_weight_g": 800.0,
            "product_length_cm": 20.0,
            "product_height_cm": 10.0,
            "product_width_cm": 15.0,
            "product_volume_cm3": 3000.0,
            "n_items": 1,
            "n_sellers": 1,
            "price_total": 59.9,
            "freight_total": 8.5,
            "freight_ratio": 0.142,
            "promised_days": 12.0,
            "shipping_limit_gap_days": 3.0,
            "purchase_hour": 14,
            "purchase_weekday": 2,
            "purchase_month": 5,
            "seller_past_order_count": 40,
            "seller_past_late_rate": 0.05,
        },
        {
            "order_id": "order-0002",
            "customer_zip_prefix": 6000,
            "customer_state": "BA",
            "seller_zip_prefix": 3003,
            "seller_state": "SP",
            "distance_km": 1480.0,
            "product_category": "bed_bath_table",
            "product_weight_g": 5400.0,
            "product_length_cm": 60.0,
            "product_height_cm": 30.0,
            "product_width_cm": 40.0,
            "product_volume_cm3": 72000.0,
            "n_items": 3,
            "n_sellers": 2,
            "price_total": 240.0,
            "freight_total": 65.0,
            "freight_ratio": 0.271,
            "promised_days": 30.0,
            "shipping_limit_gap_days": 1.0,
            "purchase_hour": 23,
            "purchase_weekday": 5,
            "purchase_month": 11,
            "seller_past_order_count": 3,
            "seller_past_late_rate": 0.66,
        },
        {
            "order_id": "order-0003",
            "customer_zip_prefix": 9009,
            "customer_state": "RJ",
            "seller_zip_prefix": 9009,
            "seller_state": "RJ",
            "distance_km": 0.0,
            "product_category": "health_beauty",
            "product_weight_g": 150.0,
            "product_length_cm": 16.0,
            "product_height_cm": 6.0,
            "product_width_cm": 11.0,
            "product_volume_cm3": 1056.0,
            "n_items": 1,
            "n_sellers": 1,
            "price_total": 29.9,
            "freight_total": 7.0,
            "freight_ratio": 0.234,
            "promised_days": 8.0,
            "shipping_limit_gap_days": 2.0,
            "purchase_hour": 9,
            "purchase_weekday": 0,
            "purchase_month": 2,
            "seller_past_order_count": 120,
            "seller_past_late_rate": 0.08,
        },
    ]
