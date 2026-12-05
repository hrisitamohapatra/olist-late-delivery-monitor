"""Rolling-origin cross-validation, inside the training window only.

Why this replaced the single validation window for model selection.

The first attempt at Stage 3 selected a model on one two-month slice
(April-May 2018, 749 late orders). It picked a configuration that scored
0.1629 there and then **0.0539 on test** - worse than the configuration it
had beaten. One window had been allowed to speak for the whole problem, and
that window happened to run at 5.53% late while test ran at 2.28%.

Rolling-origin CV fixes the design rather than the symptom. The origin walks
forward through the training period; at each step the model trains on
everything before the origin and is scored on the block just after it. A
configuration now has to do well across five consecutive periods whose late
rates span 2.85% to 18.96%, so it cannot win by suiting one of them.

Three properties this keeps:

  * **Always train on the past, score on the future.** Every fold is
    time-ordered, like the main split.
  * **Expanding, not sliding.** Later folds train on more data, which is what
    actually happens as a project accumulates history.
  * **Nothing after 2018-04-01 is touched.** Every fold lives inside the
    training window, so validation stays free for the threshold and test
    stays untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FOLD_BOUNDARIES: tuple[tuple[str, str], ...] = (
    ("2017-07-01", "2017-09-01"),
    ("2017-09-01", "2017-11-01"),
    ("2017-11-01", "2018-01-01"),
    ("2018-01-01", "2018-03-01"),
    ("2018-03-01", "2018-04-01"),
)
"""Five non-overlapping evaluation blocks, each (start, end) exclusive of end.

Chosen from the real monthly counts, not by splitting the index into equal
parts. The first fold starts in July 2017 because everything before it is too
thin to train on: 2016 contributes 267 orders in total and 2016-11 is absent
from the dataset entirely.

The blocks deliberately cover very different conditions - the 2017 Black
Friday spike (fold 3, 10.3% late) and the February-March 2018 deterioration
(folds 4 and 5, up to 18.96%) - because a configuration that only works in
calm months is not one to ship."""


@dataclass(frozen=True)
class Fold:
    """One rolling-origin fold: train before the origin, score just after."""

    index: int
    origin: str
    end: str
    train_rows: int
    valid_rows: int
    valid_positives: int
    valid_prevalence: float

    def __str__(self) -> str:
        return (
            f"fold {self.index}: train<{self.origin} ({self.train_rows:,}) "
            f"-> score {self.origin}..{self.end} ({self.valid_rows:,}, "
            f"{100 * self.valid_prevalence:.2f}% late)"
        )


def make_folds(
    purchase_timestamp: pd.Series,
    target: pd.Series,
    boundaries: tuple[tuple[str, str], ...] = FOLD_BOUNDARIES,
    min_train_rows: int = 2_000,
) -> list[tuple[np.ndarray, np.ndarray, Fold]]:
    """Build the folds as positional index arrays plus a description.

    Positional indices (not labels) because the callers slice numpy arrays of
    targets as well as DataFrames, and mixing the two is a reliable way to
    produce a silently misaligned fold.

    A fold whose training side is too small to fit anything is skipped rather
    than producing a meaningless score.
    """
    purchase = pd.to_datetime(purchase_timestamp).to_numpy()
    y = np.asarray(target)

    folds: list[tuple[np.ndarray, np.ndarray, Fold]] = []
    for number, (origin, end) in enumerate(boundaries, start=1):
        origin_ts = np.datetime64(pd.Timestamp(origin))
        end_ts = np.datetime64(pd.Timestamp(end))

        train_positions = np.flatnonzero(purchase < origin_ts)
        valid_positions = np.flatnonzero((purchase >= origin_ts) & (purchase < end_ts))

        if len(train_positions) < min_train_rows or len(valid_positions) == 0:
            continue

        valid_y = y[valid_positions]
        folds.append(
            (
                train_positions,
                valid_positions,
                Fold(
                    index=number,
                    origin=origin,
                    end=end,
                    train_rows=len(train_positions),
                    valid_rows=len(valid_positions),
                    valid_positives=int(valid_y.sum()),
                    valid_prevalence=float(valid_y.mean()),
                ),
            )
        )

    if not folds:
        raise ValueError("no usable folds; check the boundaries against the data")
    return folds


def calibration_splits(
    purchase_timestamp: pd.Series,
    boundaries: tuple[tuple[str, str], ...] = FOLD_BOUNDARIES,
    min_train_rows: int = 2_000,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The same folds, shaped for scikit-learn's `cv` argument.

    Used to fit the calibrator across **several** periods instead of one.
    That is the second half of the fix: the original calibrator was fitted on
    a single 5.53%-late window and then applied to a 2.28%-late one, which is
    why test predictions came out systematically too high. Fitting it over
    periods ranging from 2.85% to 18.96% gives a mapping that is not tuned to
    any single prevalence.

    It also means the calibrator never sees the validation window, so
    validation is left doing exactly one job: choosing the threshold.
    """
    purchase = pd.to_datetime(purchase_timestamp).to_numpy()

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for origin, end in boundaries:
        origin_ts = np.datetime64(pd.Timestamp(origin))
        end_ts = np.datetime64(pd.Timestamp(end))

        train_positions = np.flatnonzero(purchase < origin_ts)
        valid_positions = np.flatnonzero((purchase >= origin_ts) & (purchase < end_ts))

        if len(train_positions) < min_train_rows or len(valid_positions) == 0:
            continue
        splits.append((train_positions, valid_positions))

    if not splits:
        raise ValueError("no usable calibration splits")
    return splits


def verify_folds_are_time_ordered(
    purchase_timestamp: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray, Fold]],
) -> None:
    """Assert no fold trains on an order placed at or after one it scores.

    The same insurance `verify_no_overlap` provides for the main split. A
    leaking fold would quietly inflate every selection decision made from it.
    """
    purchase = pd.to_datetime(purchase_timestamp).to_numpy()

    for train_positions, valid_positions, fold in folds:
        latest_train = purchase[train_positions].max()
        earliest_valid = purchase[valid_positions].min()
        if latest_train >= earliest_valid:
            raise ValueError(
                f"fold {fold.index} leaks: its training data reaches "
                f"{latest_train}, at or past the start of its scoring block "
                f"({earliest_valid})"
            )


# ---------------------------------------------------------------------------
# Aggregating across folds
# ---------------------------------------------------------------------------


@dataclass
class FoldScore:
    """What one fold produced for one candidate."""

    fold: Fold
    pr_auc: float
    roc_auc: float

    @property
    def lift(self) -> float:
        """PR-AUC divided by the fold's no-skill floor.

        **The aggregation problem, and why lift is the answer.** PR-AUC
        depends on prevalence: a no-skill model scores 0.0285 on fold 1 and
        0.1896 on fold 5. Averaging raw PR-AUC across folds would therefore
        mostly average the folds' late rates, and a configuration could look
        better simply by doing well where lateness is common.

        Dividing by the floor removes that. Lift answers "how many times
        better than guessing the base rate", which is comparable across
        periods and is still the primary metric - PR-AUC - just normalised.
        """
        return self.pr_auc / self.fold.valid_prevalence


def summarise_fold_scores(scores: list[FoldScore]) -> dict[str, float]:
    """Aggregate per-fold results into the numbers selection uses.

    `mean_lift` is the selection criterion, declared before the sweep ran.
    `worst_lift` is reported beside it as the tie-breaker, because a
    configuration that is good on average but poor in the hardest period is
    the wrong one to deploy into a drifting world.
    """
    lifts = [score.lift for score in scores]
    return {
        "mean_lift": float(np.mean(lifts)),
        "worst_lift": float(np.min(lifts)),
        "std_lift": float(np.std(lifts)),
        "mean_pr_auc": float(np.mean([s.pr_auc for s in scores])),
        "mean_roc_auc": float(np.mean([s.roc_auc for s in scores])),
        "folds": len(scores),
    }
