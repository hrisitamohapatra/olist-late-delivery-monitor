"""The leakage guard: the one gate every feature matrix must pass.

The model is supposed to score an order the moment it is placed. The Olist
tables also contain columns recorded days later - when the carrier collected
the parcel, when it arrived, what the customer reviewed, how they paid. Any of
those would make the model look excellent offline and useless in production,
because at prediction time they simply do not exist yet.

Rather than trusting ourselves to remember that, the rule lives in
src/config.py and is enforced here by functions the tests call. Stage 2 and
Stage 3 run `assert_no_leakage` on the feature matrix before training, so a
forbidden column raises instead of quietly improving the score.
"""

from __future__ import annotations

from collections.abc import Iterable

from src.config import (
    ALLOWED_FEATURES,
    FORBIDDEN_COLUMNS,
    FORBIDDEN_PATTERNS,
    IDENTIFIER_COLUMNS,
)


class LeakageError(AssertionError):
    """Raised when a feature matrix contains a column the model may not see.

    Subclasses AssertionError so that a leak is as loud as a failed test.
    """


def is_forbidden(column: str) -> bool:
    """True if `column` must never enter the feature matrix.

    Two checks, because a blocklist alone goes stale:
      1. exact match against the named columns in FORBIDDEN_COLUMNS;
      2. substring match against FORBIDDEN_PATTERNS, which catches columns
         nobody has thought of yet - `days_to_carrier_handoff`,
         `mean_review_score`, `payment_installments_binned`.

    Comparison is case-insensitive and ignores surrounding whitespace, since
    CSV headers are not always tidy.
    """
    name = column.strip().lower()
    if name in {c.lower() for c in FORBIDDEN_COLUMNS}:
        return True
    return any(pattern in name for pattern in FORBIDDEN_PATTERNS)


def forbidden_columns_in(columns: Iterable[str]) -> list[str]:
    """Every offending column, sorted, so an error message lists them all.

    Reporting all of them at once beats failing on the first one: fixing a
    feature builder is easier when you can see the whole problem.
    """
    return sorted({c for c in columns if is_forbidden(c)})


def disallowed_columns_in(columns: Iterable[str]) -> list[str]:
    """Columns that are neither an approved feature nor a known identifier.

    This is the stricter, allowlist half of the guard. `is_forbidden` stops
    the leaks we can name; this stops everything we have not explicitly
    approved, which is what actually keeps the feature set honest as the
    project grows.
    """
    approved = {c.lower() for c in ALLOWED_FEATURES}
    identifiers = {c.lower() for c in IDENTIFIER_COLUMNS}
    return sorted(
        {
            c
            for c in columns
            if c.strip().lower() not in approved and c.strip().lower() not in identifiers
        }
    )


def assert_no_leakage(columns: Iterable[str]) -> None:
    """Raise LeakageError if any forbidden column is present.

    Call this on `X.columns` immediately before fitting or scoring.
    """
    columns = list(columns)
    offenders = forbidden_columns_in(columns)
    if offenders:
        raise LeakageError(
            "Post-purchase columns reached the feature matrix: "
            f"{offenders}. These are unknown when an order is placed, so the "
            "model may not use them. See the feature policy in src/config.py."
        )


def assert_features_allowed(columns: Iterable[str]) -> None:
    """Raise LeakageError unless every column is on the approved list.

    Stricter than `assert_no_leakage`, and the check that actually runs before
    training: it rejects a column that is merely unrecognised, not just one we
    already knew was dangerous.
    """
    columns = list(columns)
    assert_no_leakage(columns)
    unknown = disallowed_columns_in(columns)
    if unknown:
        raise LeakageError(
            f"Columns not on the approved feature list: {unknown}. If a column "
            "is genuinely known at purchase time, add it to ALLOWED_FEATURES in "
            "src/config.py and say so in docs/decisions.md; otherwise drop it."
        )
