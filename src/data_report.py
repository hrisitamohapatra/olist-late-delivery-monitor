"""Stage 2's exploration report: counts, date ranges, nulls, late rate.

Everything this module emits is an **aggregate**. No order, customer, seller
or product identifier is printed, logged or written to a file, because the
dataset licence does not permit redistributing rows and the identifiers are
not ours to publish. The tables it prints are counts and rates by month.

Run it with:

    .venv\\Scripts\\python.exe -m src.data_report
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.build_dataset import OrderDataset, build_dataset
from src.config import DATA_RAW, DOCS_DIR, TARGET
from src.data_load import TABLES_FOR_MODELLING, load_raw


def profile_tables(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Row and column counts plus overall null share, one line per table."""
    rows = []
    for name, frame in raw.items():
        total_cells = frame.size
        rows.append(
            {
                "table": name,
                "rows": len(frame),
                "columns": frame.shape[1],
                "null_cells": int(frame.isna().sum().sum()),
                "null_pct": (
                    round(100.0 * frame.isna().sum().sum() / total_cells, 3)
                    if total_cells
                    else 0.0
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("rows", ascending=False)


def null_columns(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every column that has at least one missing value, with its share.

    Column *names* are schema, not data, so this is safe to report.
    """
    rows = []
    for name, frame in raw.items():
        nulls = frame.isna().sum()
        for column, count in nulls[nulls > 0].items():
            rows.append(
                {
                    "table": name,
                    "column": str(column),
                    "nulls": int(count),
                    "null_pct": round(100.0 * count / len(frame), 3),
                }
            )
    return pd.DataFrame(rows).sort_values(["table", "null_pct"], ascending=[True, False])


def date_ranges(orders: pd.DataFrame) -> pd.DataFrame:
    """First and last timestamp of each date column in the orders table."""
    rows = []
    for column in orders.columns:
        if pd.api.types.is_datetime64_any_dtype(orders[column]):
            rows.append(
                {
                    "column": column,
                    "first": orders[column].min(),
                    "last": orders[column].max(),
                    "nulls": int(orders[column].isna().sum()),
                }
            )
    return pd.DataFrame(rows)


def monthly_summary(dataset: OrderDataset) -> pd.DataFrame:
    """Orders and late rate per purchase month - the table that drives the split.

    The late rate by month is what the Stage 5 monitoring has to cope with, and
    the monthly counts are what make a sensible cutoff obvious: a month with
    only a handful of orders cannot support a validation set.
    """
    frame = pd.DataFrame(
        {
            "month": dataset.meta["order_purchase_timestamp"].dt.to_period("M").astype(str),
            TARGET: dataset.y.to_numpy(),
            "promised_days": dataset.X["promised_days"].to_numpy(),
        }
    )
    summary = frame.groupby("month", as_index=False).agg(
        orders=(TARGET, "size"),
        late_orders=(TARGET, "sum"),
        mean_promised_days=("promised_days", "mean"),
    )
    summary["late_rate_pct"] = (
        100.0 * summary["late_orders"] / summary["orders"]
    ).round(2)
    summary["mean_promised_days"] = summary["mean_promised_days"].round(1)
    return summary


def feature_quality(dataset: OrderDataset) -> pd.DataFrame:
    """Missing-value share and basic spread for each built feature.

    Reported so that a feature which is 40% missing is a known fact rather
    than a surprise in Stage 3.
    """
    rows = []
    for column in dataset.X.columns:
        series = dataset.X[column]
        row: dict[str, object] = {
            "feature": column,
            "dtype": str(series.dtype),
            "missing_pct": round(100.0 * series.isna().mean(), 3),
        }
        if pd.api.types.is_numeric_dtype(series):
            row["min"] = round(float(series.min()), 2) if series.notna().any() else None
            row["median"] = (
                round(float(series.median()), 2) if series.notna().any() else None
            )
            row["max"] = round(float(series.max()), 2) if series.notna().any() else None
        else:
            row["min"] = None
            row["median"] = None
            row["max"] = f"{series.nunique()} categories"
        rows.append(row)
    return pd.DataFrame(rows)


def build_report(raw_dir: Path = DATA_RAW) -> dict[str, object]:
    """Run the whole Stage 2 report and return it as aggregates."""
    raw = load_raw(raw_dir=raw_dir)
    dataset = build_dataset(raw_dir=raw_dir)

    return {
        "tables": profile_tables(raw),
        "null_columns": null_columns(raw),
        "date_ranges": date_ranges(raw["orders"]),
        "exclusions": dataset.exclusions.as_dict(),
        "monthly": monthly_summary(dataset),
        "features": feature_quality(dataset),
        "overall_late_rate_pct": round(100.0 * float(dataset.y.mean()), 2),
        "modelling_rows": len(dataset),
        "positive_count": int(dataset.y.sum()),
    }


def write_quality_doc(report: dict[str, object], docs_dir: Path = DOCS_DIR) -> Path:
    """Write docs/data_quality.md - aggregate-only, safe to commit."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    path = docs_dir / "data_quality.md"

    monthly = report["monthly"]
    assert isinstance(monthly, pd.DataFrame)

    lines = [
        "# Data quality report (Stage 2)",
        "",
        "Generated by `python -m src.data_report` from the real Olist CSVs in",
        "`data/raw/`. **Aggregate figures only** - no order, customer or seller",
        "identifier appears here, and none ever will: the dataset is",
        "CC BY-NC-SA 4.0 and the raw rows are not redistributable.",
        "",
        f"- Orders kept for modelling: **{report['modelling_rows']:,}**",
        f"- Late orders: **{report['positive_count']:,}**",
        f"- Overall late rate: **{report['overall_late_rate_pct']}%**",
        "",
        "## Exclusions",
        "",
        "```json",
        json.dumps(report["exclusions"], indent=2),
        "```",
        "",
        "## Orders and late rate by purchase month",
        "",
        markdown_table(monthly),
        "",
        "## Feature quality",
        "",
    ]
    features = report["features"]
    assert isinstance(features, pd.DataFrame)
    lines.append(markdown_table(features))
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub markdown table.

    Hand-rolled on purpose: `DataFrame.to_markdown` requires the `tabulate`
    package, and adding a dependency to format six tables is not a good
    trade. Values are stringified as pandas displays them.
    """
    columns = [str(c) for c in frame.columns]
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| " + " | ".join("" if pd.isna(v) else str(v) for v in record) + " |"
        for record in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *rows])


def _print_section(title: str, body: object) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")
    print(body)


def main() -> None:
    report = build_report()

    _print_section("RAW TABLES", report["tables"].to_string(index=False))
    _print_section("COLUMNS WITH MISSING VALUES", report["null_columns"].to_string(index=False))
    _print_section("DATE RANGES (orders table)", report["date_ranges"].to_string(index=False))
    _print_section("EXCLUSIONS", json.dumps(report["exclusions"], indent=2))
    _print_section("ORDERS AND LATE RATE BY MONTH", report["monthly"].to_string(index=False))
    _print_section("FEATURE QUALITY", report["features"].to_string(index=False))
    _print_section(
        "HEADLINE",
        f"rows kept = {report['modelling_rows']:,}\n"
        f"late orders = {report['positive_count']:,}\n"
        f"late rate = {report['overall_late_rate_pct']}%",
    )

    written = write_quality_doc(report)
    print(f"\nWrote {written}")


if __name__ == "__main__":
    main()
