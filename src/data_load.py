"""Loading the nine raw Olist CSVs, with explicit dtypes and date parsing.

Why this is its own module rather than nine `pd.read_csv` calls scattered
about: the dtypes matter. Zip-code prefixes are numbers that must not become
floats (that turns 1001 into "1001.0" and breaks the join), and the timestamp
columns are useless as strings. Declaring all of it in one table means the
data is loaded the same way everywhere, including in Stage 5's replay.

Nothing here prints or returns a row-level identifier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config import DATA_RAW, RAW_FILES


@dataclass(frozen=True)
class TableSpec:
    """How one raw CSV should be read."""

    filename: str
    date_columns: tuple[str, ...] = ()
    dtypes: dict[str, str] = field(default_factory=dict)


# Zip prefixes are read as nullable Int32: integers, but able to hold missing
# values. Plain int64 cannot, and float64 would corrupt the join keys.
TABLE_SPECS: dict[str, TableSpec] = {
    "orders": TableSpec(
        filename=RAW_FILES["orders"],
        date_columns=(
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ),
        dtypes={"order_status": "string"},
    ),
    "order_items": TableSpec(
        filename=RAW_FILES["order_items"],
        date_columns=("shipping_limit_date",),
        dtypes={"order_item_id": "Int32", "price": "float64", "freight_value": "float64"},
    ),
    "customers": TableSpec(
        filename=RAW_FILES["customers"],
        dtypes={"customer_zip_code_prefix": "Int32", "customer_state": "string"},
    ),
    "sellers": TableSpec(
        filename=RAW_FILES["sellers"],
        dtypes={"seller_zip_code_prefix": "Int32", "seller_state": "string"},
    ),
    "products": TableSpec(
        filename=RAW_FILES["products"],
        dtypes={"product_category_name": "string"},
    ),
    "geolocation": TableSpec(
        filename=RAW_FILES["geolocation"],
        dtypes={"geolocation_zip_code_prefix": "Int32"},
    ),
    "payments": TableSpec(filename=RAW_FILES["payments"]),
    "reviews": TableSpec(
        filename=RAW_FILES["reviews"],
        date_columns=("review_creation_date", "review_answer_timestamp"),
    ),
    "category_translation": TableSpec(filename=RAW_FILES["category_translation"]),
}

# The model never uses payments or reviews - they are post-purchase. They are
# loaded only when explicitly asked for, so that an accidental join cannot
# pull them in.
TABLES_FOR_MODELLING: tuple[str, ...] = (
    "orders",
    "order_items",
    "customers",
    "sellers",
    "products",
    "geolocation",
    "category_translation",
)


class MissingRawDataError(FileNotFoundError):
    """Raised when a raw CSV is not in data/raw/.

    Carries instructions rather than just a path, because the fix is manual:
    the dataset is CC BY-NC-SA 4.0, is not committed, and must be downloaded
    by hand from Kaggle.
    """


def raw_data_available(raw_dir: Path = DATA_RAW) -> bool:
    """True when all nine files are present. Used to skip tests in CI."""
    return all((raw_dir / name).is_file() for name in RAW_FILES.values())


def missing_raw_files(raw_dir: Path = DATA_RAW) -> list[str]:
    """Which of the nine are absent, for a useful error message."""
    return sorted(
        name for name in RAW_FILES.values() if not (raw_dir / name).is_file()
    )


def load_table(name: str, raw_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Read one raw table according to its spec."""
    if name not in TABLE_SPECS:
        raise KeyError(f"unknown table {name!r}; expected one of {sorted(TABLE_SPECS)}")

    spec = TABLE_SPECS[name]
    path = raw_dir / spec.filename
    if not path.is_file():
        raise MissingRawDataError(
            f"{spec.filename} is not in {raw_dir}. The Olist dataset is "
            "CC BY-NC-SA 4.0 and is not committed to this repository - download "
            "it from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce "
            "and place the nine CSVs in data/raw/."
        )

    return pd.read_csv(
        path,
        dtype=spec.dtypes or None,
        parse_dates=list(spec.date_columns) or None,
    )


def load_raw(
    tables: tuple[str, ...] = TABLES_FOR_MODELLING,
    raw_dir: Path = DATA_RAW,
) -> dict[str, pd.DataFrame]:
    """Read the tables needed for modelling and return them keyed by name."""
    absent = missing_raw_files(raw_dir)
    if absent:
        raise MissingRawDataError(
            f"{len(absent)} raw file(s) missing from {raw_dir}: {absent}. "
            "Download the dataset from Kaggle into data/raw/."
        )
    return {name: load_table(name, raw_dir) for name in tables}
