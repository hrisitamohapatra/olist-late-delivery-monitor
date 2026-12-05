"""The time-based split: assigning each order to train, validation or test.

The rule, from docs/decisions.md: sort by purchase timestamp, cut at fixed
dates, never shuffle. This module turns that rule into code and - importantly
for Stage 2 - lets candidate cutoff dates be *evaluated* before any of them is
adopted, so the choice is made from the real monthly counts rather than from
a guess.

A deliberate asymmetry to understand here. Validation and test are evaluation
windows and must not overlap. The **replay** window is different: it is a
simulation of production for Stage 5, covering every month after the
*training* cutoff, so it necessarily overlaps the validation and test months.
That is correct rather than sloppy - a model deployed after training really
would face those months - but it means the replay's rolling PR-AUC is a
monitoring signal, not a clean held-out score. The one clean number is the
test metric, computed once.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

SplitName = str

TRAIN: SplitName = "train"
VALID: SplitName = "valid"
TEST: SplitName = "test"
EXCLUDED: SplitName = "excluded"


@dataclass(frozen=True)
class TimeSplit:
    """Three cutoff dates defining four consecutive windows.

    All bounds are interpreted on the purchase timestamp:
        train  : purchase <  train_end
        valid  : train_end <= purchase <  valid_end
        test   : valid_end <= purchase <  test_end
        beyond : purchase >= test_end  -> "excluded" from model fitting,
                 available to Stage 5's replay.
    """

    train_end: str
    valid_end: str
    test_end: str

    def __post_init__(self) -> None:
        bounds = [
            pd.Timestamp(self.train_end),
            pd.Timestamp(self.valid_end),
            pd.Timestamp(self.test_end),
        ]
        if bounds != sorted(bounds):
            raise ValueError(
                f"cutoffs must increase in time, got {self.train_end} -> "
                f"{self.valid_end} -> {self.test_end}"
            )

    def assign(self, purchase_timestamp: pd.Series) -> pd.Series:
        """Label each order with its split. No randomness anywhere."""
        train_end = pd.Timestamp(self.train_end)
        valid_end = pd.Timestamp(self.valid_end)
        test_end = pd.Timestamp(self.test_end)

        labels = pd.Series(EXCLUDED, index=purchase_timestamp.index, dtype="object")
        labels[purchase_timestamp < train_end] = TRAIN
        labels[(purchase_timestamp >= train_end) & (purchase_timestamp < valid_end)] = VALID
        labels[(purchase_timestamp >= valid_end) & (purchase_timestamp < test_end)] = TEST
        return labels.rename("split")

    def summarise(
        self, purchase_timestamp: pd.Series, target: pd.Series
    ) -> pd.DataFrame:
        """Rows, share, late count and late rate for each window.

        This is what makes a cutoff choice defensible: you can see whether a
        window is big enough to measure anything and whether its late rate is
        representative.
        """
        labels = self.assign(purchase_timestamp)
        frame = pd.DataFrame(
            {
                "split": labels.to_numpy(),
                "late": target.to_numpy(),
                "purchase": purchase_timestamp.to_numpy(),
            }
        )
        summary = frame.groupby("split", as_index=False).agg(
            orders=("late", "size"),
            late_orders=("late", "sum"),
            first_purchase=("purchase", "min"),
            last_purchase=("purchase", "max"),
        )
        summary["share_pct"] = (
            100.0 * summary["orders"] / summary["orders"].sum()
        ).round(1)
        summary["late_rate_pct"] = (
            100.0 * summary["late_orders"] / summary["orders"]
        ).round(2)
        order = {TRAIN: 0, VALID: 1, TEST: 2, EXCLUDED: 3}
        summary["_order"] = summary["split"].map(order)
        return (
            summary.sort_values("_order")
            .drop(columns="_order")
            .reset_index(drop=True)
        )


def verify_no_overlap(split: TimeSplit, purchase_timestamp: pd.Series) -> None:
    """Assert the windows are disjoint and ordered in time.

    Cheap insurance against the mistake that would invalidate every number in
    the project: a training order dated after a test order.
    """
    labels = split.assign(purchase_timestamp)
    maxima = purchase_timestamp.groupby(labels).max()
    minima = purchase_timestamp.groupby(labels).min()

    if TRAIN in maxima.index and VALID in minima.index:
        if maxima[TRAIN] >= minima[VALID]:
            raise ValueError("a training order is dated at or after a validation order")
    if VALID in maxima.index and TEST in minima.index:
        if maxima[VALID] >= minima[TEST]:
            raise ValueError("a validation order is dated at or after a test order")
