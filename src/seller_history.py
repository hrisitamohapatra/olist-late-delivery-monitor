"""Point-in-time seller history: the most dangerous features in the project.

"How often has this seller been late before?" is obviously useful and
obviously easy to compute wrongly. The tempting version - group the whole
dataset by seller and take the mean late rate - is catastrophic: a seller's
2018 lateness would inform a prediction made in 2017, and the model would
score beautifully offline while knowing things that had not happened yet.

The correct version answers the question **as it could have been answered at
the moment of purchase**. For an order placed at time T by seller S, only
orders of seller S that were already **delivered strictly before T** count.
Not merely placed before T - *delivered* before T, because an order's
lateness is unknown until it arrives.

Two subtleties that follow:

* A seller's very first order has no history at all. The count is 0 and the
  late rate is **NaN**, not 0. "No evidence" and "evidence of never being
  late" are different claims, and filling in 0 would quietly assert the
  second.
* Orders in flight at time T contribute nothing, even though they exist.
  Their outcome was genuinely unknown then.

`tests/test_seller_history.py` proves both the inclusion and the exclusion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PAST_COUNT: str = "seller_past_order_count"
PAST_LATE_RATE: str = "seller_past_late_rate"


def seller_history_features(
    meta: pd.DataFrame,
    target: pd.Series,
    seller_column: str = "seller_id",
    purchase_column: str = "order_purchase_timestamp",
    delivered_column: str = "order_delivered_customer_date",
) -> pd.DataFrame:
    """Past order count and past late rate for each order, as of its purchase.

    Implementation note, because the obvious loop would be far too slow at
    96k orders. For each seller:

      1. sort that seller's orders by **delivery** date;
      2. take running totals of (orders delivered, of which late);
      3. for each order, binary-search its **purchase** timestamp into the
         sorted delivery dates - the insertion point is exactly how many of
         that seller's orders had been delivered by then;
      4. read the running totals at that point.

    `np.searchsorted(..., side="left")` gives the strict inequality we want:
    an order delivered at precisely T does not count towards a purchase at T.

    Returns a frame indexed like `meta`, with the two feature columns.
    """
    if len(meta) != len(target):
        raise ValueError(
            f"meta has {len(meta)} rows but target has {len(target)}; they must align"
        )

    frame = pd.DataFrame(
        {
            "seller": meta[seller_column].to_numpy(),
            "purchase": pd.to_datetime(meta[purchase_column]).to_numpy(),
            "delivered": pd.to_datetime(meta[delivered_column]).to_numpy(),
            "late": np.asarray(target, dtype="float64"),
        },
        index=meta.index,
    )

    counts = np.zeros(len(frame), dtype="float64")
    late_counts = np.full(len(frame), np.nan, dtype="float64")

    for _, group in frame.groupby("seller", sort=False):
        order_by_delivery = np.argsort(group["delivered"].to_numpy(), kind="stable")
        delivered_sorted = group["delivered"].to_numpy()[order_by_delivery]
        late_sorted = group["late"].to_numpy()[order_by_delivery]

        # Running totals *before* each position, hence the leading zero.
        cumulative_orders = np.arange(len(group) + 1, dtype="float64")
        cumulative_late = np.concatenate([[0.0], np.cumsum(late_sorted)])

        # How many of this seller's orders were delivered before each purchase.
        positions = np.searchsorted(
            delivered_sorted, group["purchase"].to_numpy(), side="left"
        )

        row_positions = frame.index.get_indexer(group.index)
        counts[row_positions] = cumulative_orders[positions]
        late_counts[row_positions] = cumulative_late[positions]

    with np.errstate(invalid="ignore", divide="ignore"):
        late_rate = np.where(counts > 0, late_counts / counts, np.nan)

    return pd.DataFrame(
        {PAST_COUNT: counts.astype("int32"), PAST_LATE_RATE: late_rate},
        index=meta.index,
    )


def attach_seller_history(
    X: pd.DataFrame, meta: pd.DataFrame, target: pd.Series
) -> pd.DataFrame:
    """Return X with the two seller-history columns appended.

    Kept as a separate step rather than folded into `build_dataset` so that
    Stage 3 can train with and without these features and report the
    difference honestly.
    """
    history = seller_history_features(meta, target)
    if not X.index.equals(history.index):
        raise ValueError("feature matrix and seller history are not aligned")
    return pd.concat([X, history], axis=1)
