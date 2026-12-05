"""Model and feature selection by rolling-origin CV, inside train only.

### Why this module was rewritten

The first version selected on a single two-month validation window. It chose a
configuration that scored 0.1629 there and 0.0539 on test - *worse* than the
one it beat. The lesson was not "that model was bad" but "one window cannot
be trusted to speak for the whole problem", especially a window running at
5.53% late when the test period runs at 2.28%.

So selection now happens across **five consecutive periods inside the
training window**, with late rates spanning roughly 2.9% to 19%. A
configuration has to hold up across all of them.

### The rules, fixed before the sweep ran

* **Selection criterion: mean lift over the no-skill floor**, averaged across
  folds, with worst-fold lift as the tie-breaker. Lift rather than raw PR-AUC
  because PR-AUC scales with prevalence, so averaging it across folds whose
  late rates differ sevenfold would mostly be averaging the late rates. Lift
  is still the primary metric, just normalised so the folds are comparable.
* **The candidate list is the same eight as before**, unchanged, so this is a
  genuine re-selection of the same options under a better design rather than
  a fresh search for something that scores well.
* **Nothing outside the training window is read.** Not validation, and
  certainly not test.

Run it with:

    .venv\\Scripts\\python.exe -m src.tune
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from src.config import DATA_RAW, RANDOM_SEED, SPLIT
from src.cv import (
    FoldScore,
    make_folds,
    summarise_fold_scores,
    verify_folds_are_time_ordered,
)
from src.metrics import pr_auc, roc_auc
from src.model import (
    build_logistic_pipeline,
    categoricals_as_strings,
    coerce_for_model,
    imbalance_ratio,
)
from src.train import prepare

MONTH_FEATURE: str = "purchase_month"
ZIP_FEATURES: tuple[str, ...] = ("customer_zip_prefix", "seller_zip_prefix")


@dataclass(frozen=True)
class Candidate:
    """One model configuration, with the reason it is being tried."""

    name: str
    rationale: str
    params: dict[str, object] | None = None
    drop_features: tuple[str, ...] = ()
    linear: bool = False


CANDIDATES: tuple[Candidate, ...] = (
    Candidate(
        name="logistic_regression",
        rationale="the linear baseline; must be beaten to justify boosting",
        linear=True,
    ),
    Candidate(
        name="logistic_no_month",
        rationale="does the linear model also lean on purchase_month?",
        drop_features=(MONTH_FEATURE,),
        linear=True,
    ),
    Candidate(
        name="lgbm_300x31",
        rationale="the library-default depth, for reference",
        params={"n_estimators": 300, "num_leaves": 31, "min_child_samples": 50},
    ),
    Candidate(
        name="lgbm_shallow",
        rationale="fewer leaves: less able to memorise a training period",
        params={
            "n_estimators": 300,
            "num_leaves": 7,
            "min_child_samples": 200,
            "reg_lambda": 5.0,
        },
    ),
    Candidate(
        name="lgbm_very_shallow",
        rationale="depth 3 stumps, near-additive, closest to the linear model",
        params={
            "n_estimators": 400,
            "num_leaves": 4,
            "max_depth": 3,
            "min_child_samples": 300,
            "reg_lambda": 10.0,
            "learning_rate": 0.03,
        },
    ),
    Candidate(
        name="lgbm_shallow_no_month",
        rationale="shallow, without the feature that cannot extrapolate",
        params={
            "n_estimators": 300,
            "num_leaves": 7,
            "min_child_samples": 200,
            "reg_lambda": 5.0,
        },
        drop_features=(MONTH_FEATURE,),
    ),
    Candidate(
        name="lgbm_shallow_no_zip",
        rationale="shallow, without the raw zip prefixes trees can memorise",
        params={
            "n_estimators": 300,
            "num_leaves": 7,
            "min_child_samples": 200,
            "reg_lambda": 5.0,
        },
        drop_features=ZIP_FEATURES,
    ),
    Candidate(
        name="lgbm_shallow_no_month_no_zip",
        rationale="both removed: how much of the signal was period and place?",
        params={
            "n_estimators": 300,
            "num_leaves": 7,
            "min_child_samples": 200,
            "reg_lambda": 5.0,
        },
        drop_features=(MONTH_FEATURE, *ZIP_FEATURES),
    ),
)


def build_candidate_lightgbm(
    params: dict[str, object], scale_pos_weight: float
) -> LGBMClassifier:
    """A LightGBM with the shared defaults plus this candidate's overrides."""
    base: dict[str, object] = {
        "objective": "binary",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "scale_pos_weight": scale_pos_weight,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
        "verbosity": -1,
    }
    base.update(params)
    return LGBMClassifier(**base)


def score_candidate_on_folds(
    candidate: Candidate,
    X: pd.DataFrame,
    y: np.ndarray,
    folds: list,
) -> list[FoldScore]:
    """Fit and score one candidate on every fold."""
    frame = X
    if candidate.drop_features:
        keep = [c for c in X.columns if c not in candidate.drop_features]
        frame = X.loc[:, keep]

    scores: list[FoldScore] = []
    for train_positions, valid_positions, fold in folds:
        X_fit = frame.iloc[train_positions]
        X_score = frame.iloc[valid_positions]
        y_fit = y[train_positions]
        y_score_true = y[valid_positions]

        if candidate.linear:
            model = build_logistic_pipeline(list(frame.columns))
            model.fit(categoricals_as_strings(X_fit), y_fit)
            predicted = model.predict_proba(categoricals_as_strings(X_score))[:, 1]
        else:
            assert candidate.params is not None
            model = build_candidate_lightgbm(
                candidate.params, imbalance_ratio(y_fit)
            )
            model.fit(coerce_for_model(X_fit), y_fit, categorical_feature="auto")
            predicted = model.predict_proba(coerce_for_model(X_score))[:, 1]

        scores.append(
            FoldScore(
                fold=fold,
                pr_auc=pr_auc(y_score_true, predicted),
                roc_auc=roc_auc(y_score_true, predicted),
            )
        )
    return scores


def run_sweep(raw_dir: Path = DATA_RAW) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every candidate on every fold. Returns (ranking, per-fold detail)."""
    # Keep the selection-excluded features: this sweep is what decides
    # whether they should be excluded, so it has to be able to see them.
    X, y, meta = prepare(raw_dir, apply_selection_exclusions=False)

    # Restrict to the training window before anything else happens. This is
    # the line that guarantees validation and test are untouched here.
    train_mask = meta["order_purchase_timestamp"] < pd.Timestamp(str(SPLIT.train_end))
    X_train = X.loc[train_mask].reset_index(drop=True)
    y_train = y.loc[train_mask].to_numpy()
    purchase = meta.loc[train_mask, "order_purchase_timestamp"].reset_index(drop=True)

    folds = make_folds(purchase, pd.Series(y_train))
    verify_folds_are_time_ordered(purchase, folds)

    print(f"Selection on {len(folds)} rolling-origin folds, inside train only.")
    print(f"Training window: {len(X_train):,} orders, {y_train.sum():,} late.\n")
    for _, _, fold in folds:
        print(f"  {fold}")
    print()

    ranking_rows = []
    detail_rows = []
    for candidate in CANDIDATES:
        scores = score_candidate_on_folds(candidate, X_train, y_train, folds)
        summary = summarise_fold_scores(scores)

        ranking_rows.append(
            {
                "candidate": candidate.name,
                "mean_lift": round(summary["mean_lift"], 3),
                "worst_lift": round(summary["worst_lift"], 3),
                "std_lift": round(summary["std_lift"], 3),
                "mean_pr_auc": round(summary["mean_pr_auc"], 4),
                "mean_roc_auc": round(summary["mean_roc_auc"], 4),
            }
        )
        for score in scores:
            detail_rows.append(
                {
                    "candidate": candidate.name,
                    "fold": score.fold.index,
                    "period": f"{score.fold.origin}..{score.fold.end}",
                    "prevalence_pct": round(100 * score.fold.valid_prevalence, 2),
                    "pr_auc": round(score.pr_auc, 4),
                    "lift": round(score.lift, 3),
                    "roc_auc": round(score.roc_auc, 4),
                }
            )
        print(
            f"  {candidate.name:<30} mean lift {summary['mean_lift']:.3f}  "
            f"worst {summary['worst_lift']:.3f}  "
            f"mean ROC-AUC {summary['mean_roc_auc']:.4f}"
        )

    ranking = (
        pd.DataFrame(ranking_rows)
        .sort_values(["mean_lift", "worst_lift"], ascending=False)
        .reset_index(drop=True)
    )
    return ranking, pd.DataFrame(detail_rows)


def main() -> None:
    print(
        "Rolling-origin selection. Validation and test are not read here.\n"
        f"{'=' * 78}\n"
    )
    ranking, detail = run_sweep()

    print(f"\n{'=' * 78}\nRANKED BY MEAN LIFT ACROSS FOLDS\n{'=' * 78}")
    print(ranking.to_string(index=False))

    best = ranking.iloc[0]
    print(f"\nSelected: {best['candidate']}")
    print(
        f"  mean lift {best['mean_lift']} over {len(detail['fold'].unique())} folds, "
        f"worst fold {best['worst_lift']}, mean ROC-AUC {best['mean_roc_auc']}"
    )

    print(f"\n{'=' * 78}\nPER-FOLD DETAIL FOR THE TOP THREE\n{'=' * 78}")
    top_three = ranking.head(3)["candidate"].tolist()
    print(
        detail[detail["candidate"].isin(top_three)]
        .sort_values(["candidate", "fold"])
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
