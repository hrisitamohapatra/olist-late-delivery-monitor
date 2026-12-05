"""Stage 3: train, evaluate, calibrate, choose a threshold, explain, save.

The order of operations here is the methodology, so it is worth stating
before the code does it:

  1. build the dataset, attach point-in-time seller history;
  2. split by purchase date into train / validation / test (Option A);
  3. fit the majority baseline, logistic regression and LightGBM **on train**;
  4. compare them **on validation** by PR-AUC with bootstrap intervals;
  5. calibrate the winner on validation (Platt scaling);
  6. choose the cost-minimising threshold on validation;
  7. compute SHAP attributions;
  8. **touch the test set once**, applying the already-fixed model,
     calibrator and threshold, and report the result with its interval;
  9. save a small artifact and the aggregate metrics JSON.

Step 8 happens exactly once, at the end, after everything else is frozen. If
a number from it ever influenced a choice above, the test estimate would
become a best case rather than an estimate.

Run it with:

    .venv\\Scripts\\python.exe -m src.train
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.build_dataset import build_dataset
from src.cv import make_folds, verify_folds_are_time_ordered
from src.config import (
    COSTS,
    DATA_RAW,
    FEATURES_EXCLUDED_BY_SELECTION,
    MODELS_DIR,
    MONITORING_OUTPUTS,
    MLRUNS_DIR,
    PRIMARY_METRIC,
    RANDOM_SEED,
    SPLIT,
)
from src.leakage import assert_features_allowed
from src.metrics import (
    Interval,
    SplitEvaluation,
    bayes_threshold,
    bootstrap_interval,
    choose_threshold,
    cost_curve,
    cost_ratio_sensitivity,
    evaluate_split,
    pr_auc,
    roc_auc,
)
from src.model import (
    MajorityBaseline,
    ModelArtifact,
    PlattCalibrator,
    build_lightgbm,
    build_selected_model,
    categoricals_as_strings,
    coerce_for_model,
    imbalance_ratio,
    save_artifact,
)
from src.seller_history import attach_seller_history
from src.splits import TEST, TRAIN, VALID, TimeSplit, verify_no_overlap

ARTIFACT_PATH: Path = MODELS_DIR / "late_delivery_model.joblib"
METRICS_PATH: Path = MONITORING_OUTPUTS / "model_metrics.json"
SHAP_SAMPLE_SIZE: int = 5_000


@dataclass
class TrainingResult:
    """Everything Stage 3 produced, for printing and for the JSON output."""

    split_sizes: pd.DataFrame
    baseline_scores: dict[str, Interval]
    validation: SplitEvaluation
    test: SplitEvaluation
    threshold_choice: Any
    cost_curve: pd.DataFrame
    shap_importance: pd.DataFrame
    artifact_size_mb: float
    feature_names: list[str]
    fold_detail: pd.DataFrame = field(default_factory=pd.DataFrame)
    cost_sensitivity: pd.DataFrame = field(default_factory=pd.DataFrame)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def prepare(
    raw_dir: Path = DATA_RAW, apply_selection_exclusions: bool = True
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Build features, attach seller history, and re-run the leakage gate.

    The gate runs a second time here because `attach_seller_history` adds
    columns after `build_dataset` has already checked. A feature added late is
    exactly the kind that escapes review.

    `apply_selection_exclusions=False` keeps the features that are
    leakage-free but currently excluded by selection. Only `src/tune.py` uses
    it, and it must: with the exclusions applied, a candidate that asks to
    drop `purchase_month` would be dropping a column that is already gone,
    and its ablation would silently measure nothing. (That bug produced four
    pairs of byte-identical rows in the first rolling-origin sweep.)
    """
    dataset = build_dataset(raw_dir=raw_dir)
    X = attach_seller_history(dataset.X, dataset.meta, dataset.y)
    assert_features_allowed(X.columns)

    if apply_selection_exclusions:
        dropped = [c for c in FEATURES_EXCLUDED_BY_SELECTION if c in X.columns]
        if dropped:
            X = X.drop(columns=dropped)

    return X, dataset.y, dataset.meta


def split_frames(
    X: pd.DataFrame, y: pd.Series, meta: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], pd.DataFrame]:
    """Cut the data into the approved windows and report their sizes."""
    if not SPLIT.is_configured():
        raise ValueError("split cutoffs are not configured; see src/config.py")

    split = TimeSplit(
        train_end=str(SPLIT.train_end),
        valid_end=str(SPLIT.valid_end),
        test_end=str(SPLIT.test_end),
    )
    purchase = meta["order_purchase_timestamp"]
    verify_no_overlap(split, purchase)

    labels = split.assign(purchase)
    frames = {name: X.loc[labels == name] for name in (TRAIN, VALID, TEST)}
    targets = {name: y.loc[labels == name].to_numpy() for name in (TRAIN, VALID, TEST)}
    return frames, targets, split.summarise(purchase, y)


# ---------------------------------------------------------------------------
# Explanations
# ---------------------------------------------------------------------------


def out_of_fold_predictions(
    X: pd.DataFrame, y: np.ndarray, purchase: pd.Series
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Honest held-out predictions across the training period, for calibration.

    Each rolling fold is fitted on its own past and predicts its own block, so
    every prediction returned here was made by a model that had not seen the
    order. Pooling them gives a calibration set spanning late rates from 2.85%
    to 18.96%, which is the point: a calibrator fitted on one window learns
    that window's prevalence and then over-predicts everywhere else.

    Returns (pooled raw scores, pooled labels, per-fold summary).
    """
    folds = make_folds(purchase, pd.Series(y))
    verify_folds_are_time_ordered(purchase, folds)

    pooled_scores: list[np.ndarray] = []
    pooled_labels: list[np.ndarray] = []
    rows = []

    for train_positions, valid_positions, fold in folds:
        model = build_selected_model(list(X.columns))
        model.fit(
            categoricals_as_strings(X.iloc[train_positions]), y[train_positions]
        )
        scores = model.predict_proba(
            categoricals_as_strings(X.iloc[valid_positions])
        )[:, 1]

        pooled_scores.append(scores)
        pooled_labels.append(y[valid_positions])
        rows.append(
            {
                "fold": fold.index,
                "period": f"{fold.origin}..{fold.end}",
                "train_rows": fold.train_rows,
                "scored_rows": fold.valid_rows,
                "prevalence_pct": round(100 * fold.valid_prevalence, 2),
                "pr_auc": round(pr_auc(y[valid_positions], scores), 4),
                "lift": round(
                    pr_auc(y[valid_positions], scores) / fold.valid_prevalence, 3
                ),
                "roc_auc": round(roc_auc(y[valid_positions], scores), 4),
            }
        )

    return (
        np.concatenate(pooled_scores),
        np.concatenate(pooled_labels),
        pd.DataFrame(rows),
    )


def shap_importance_linear(
    model: Any, X: pd.DataFrame, sample_size: int = SHAP_SAMPLE_SIZE
) -> pd.DataFrame:
    """Global importance as mean |SHAP value|, for the linear model.

    `shap.LinearExplainer` is used rather than the tree explainer because the
    selected model is a logistic regression. For a linear model SHAP values
    are **exact** - `coef_j * (x_j - E[x_j])` - so this is not an
    approximation of importance, it is importance.

    One-hot columns are summed back into their parent feature, so the table
    reads in terms of the 23 real features rather than ~120 encoded columns.

    Only aggregates leave this function. Per-order values are row-level data
    about identifiable orders and are never written to disk.
    """
    import shap

    sample = (
        X.sample(n=min(sample_size, len(X)), random_state=RANDOM_SEED)
        if len(X) > sample_size
        else X
    )

    preprocessor = model.named_steps["prepare"]
    estimator = model.named_steps["model"]

    background = preprocessor.transform(categoricals_as_strings(X))
    transformed = preprocessor.transform(categoricals_as_strings(sample))
    names = list(preprocessor.get_feature_names_out())

    explainer = shap.LinearExplainer(estimator, background)
    values = np.asarray(explainer.shap_values(transformed))
    if values.ndim == 3:
        values = values[:, :, -1]

    mean_abs = np.abs(values).mean(axis=0)

    # Collapse the encoded columns back onto their parent feature.
    feature_names = list(X.columns)
    totals: dict[str, float] = {name: 0.0 for name in feature_names}
    for position, encoded in enumerate(names):
        _, _, remainder = encoded.partition("__")
        if remainder in totals:
            parent = remainder
        else:
            candidates = [f for f in feature_names if remainder.startswith(f"{f}_")]
            parent = max(candidates, key=len) if candidates else remainder
        totals[parent] = totals.get(parent, 0.0) + float(mean_abs[position])

    importance = (
        pd.DataFrame(
            {"feature": list(totals.keys()), "mean_abs_shap": list(totals.values())}
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance["share_pct"] = (
        100.0 * importance["mean_abs_shap"] / importance["mean_abs_shap"].sum()
    ).round(2)
    importance["mean_abs_shap"] = importance["mean_abs_shap"].round(5)
    return importance


def shap_importance(
    model: Any, X: pd.DataFrame, sample_size: int = SHAP_SAMPLE_SIZE
) -> pd.DataFrame:
    """Global feature importance as mean |SHAP value|, on a sample.

    Mean absolute SHAP answers "how much does this feature move predictions,
    on average", which is what a reader wants, and unlike LightGBM's split
    counts it is in the units of the model's output.

    Only aggregates leave this function. Per-order SHAP values are row-level
    data about identifiable orders and are never written to disk; Stage 4
    computes them on demand for a single incoming request instead.
    """
    import shap

    sample = X.sample(
        n=min(sample_size, len(X)), random_state=RANDOM_SEED
    ) if len(X) > sample_size else X

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(sample)

    # LightGBM binary classification returns either a single array or a list
    # of two (one per class); for binary they are mirror images, so either is
    # fine as long as we are consistent.
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]

    importance = (
        pd.DataFrame(
            {
                "feature": sample.columns,
                "mean_abs_shap": np.abs(values).mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance["share_pct"] = (
        100.0 * importance["mean_abs_shap"] / importance["mean_abs_shap"].sum()
    ).round(2)
    importance["mean_abs_shap"] = importance["mean_abs_shap"].round(5)
    return importance


# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------


def log_to_mlflow(result: TrainingResult, params: dict[str, Any]) -> str | None:
    """Record the run in a local MLflow file store. Never fatal.

    Tracking is a convenience for comparing runs, not a dependency of the
    project, so a tracking failure must not lose a completed training run.
    """
    try:
        import os

        # MLflow 3.x treats a bare ./mlruns file store as deprecated and
        # raises unless this is set. A local file store is the right choice
        # here - the project must not require a database server to train, and
        # mlruns/ is gitignored - so the opt-out is deliberate.
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

        import mlflow

        MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(MLRUNS_DIR.resolve().as_uri())
        mlflow.set_experiment("olist-late-delivery")

        with mlflow.start_run() as run:
            mlflow.log_params(params)
            for name, interval in result.baseline_scores.items():
                mlflow.log_metric(f"valid_pr_auc_{name}", interval.point)
            mlflow.log_metrics(
                {
                    "valid_pr_auc": result.validation.pr_auc.point,
                    "valid_pr_auc_low": result.validation.pr_auc.low,
                    "valid_pr_auc_high": result.validation.pr_auc.high,
                    "valid_roc_auc": result.validation.roc_auc.point,
                    "valid_brier": result.validation.brier,
                    "test_pr_auc": result.test.pr_auc.point,
                    "test_pr_auc_low": result.test.pr_auc.low,
                    "test_pr_auc_high": result.test.pr_auc.high,
                    "test_roc_auc": result.test.roc_auc.point,
                    "test_brier": result.test.brier,
                    "test_ece": result.test.ece,
                    "chosen_threshold": result.threshold_choice.threshold,
                    "artifact_size_mb": result.artifact_size_mb,
                }
            )
            if METRICS_PATH.is_file():
                mlflow.log_artifact(str(METRICS_PATH))
            return run.info.run_id
    except Exception as error:  # noqa: BLE001 - tracking must never be fatal
        warnings.warn(f"MLflow logging skipped: {error}", stacklevel=2)
        return None


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def train(raw_dir: Path = DATA_RAW) -> TrainingResult:
    """Run the whole of Stage 3 and return the results.

    Each split now does exactly one job, which was the point of the rework:

        train      fit the model, and (via rolling folds) fit the calibrator
        validation choose the decision threshold - nothing else
        test       scored once, at the end
    """
    X, y, meta = prepare(raw_dir)
    frames, targets, sizes = split_frames(X, y, meta)

    X_train, X_valid, X_test = frames[TRAIN], frames[VALID], frames[TEST]
    y_train, y_valid, y_test = targets[TRAIN], targets[VALID], targets[TEST]
    purchase_train = meta.loc[X_train.index, "order_purchase_timestamp"]

    feature_names = list(X_train.columns)

    # --- the selected model, fitted on the whole training window ----------
    model = build_selected_model(feature_names)
    model.fit(categoricals_as_strings(X_train), y_train)

    # --- calibration from pooled out-of-fold predictions ------------------
    # No validation data is used here. The calibration set spans five
    # periods, so the mapping is not tuned to one window's prevalence.
    oof_scores, oof_labels, fold_detail = out_of_fold_predictions(
        X_train.reset_index(drop=True),
        y_train,
        purchase_train.reset_index(drop=True),
    )
    calibrator = PlattCalibrator().fit(oof_scores, oof_labels)

    # --- baselines, for context, scored on validation ---------------------
    baseline_scores: dict[str, Interval] = {}

    majority = MajorityBaseline().fit(X_train, y_train)
    baseline_scores["majority_class"] = bootstrap_interval(
        pr_auc, y_valid, majority.predict_proba(X_valid)[:, 1]
    )

    lightgbm = build_lightgbm(scale_pos_weight=imbalance_ratio(y_train))
    lightgbm.fit(coerce_for_model(X_train), y_train, categorical_feature="auto")
    baseline_scores["lightgbm_not_selected"] = bootstrap_interval(
        pr_auc, y_valid, lightgbm.predict_proba(coerce_for_model(X_valid))[:, 1]
    )

    raw_valid = model.predict_proba(categoricals_as_strings(X_valid))[:, 1]
    baseline_scores["selected_uncalibrated"] = bootstrap_interval(
        pr_auc, y_valid, raw_valid
    )

    # --- the threshold, chosen on validation and only there ---------------
    calibrated_valid = calibrator.transform(raw_valid)
    threshold_choice = choose_threshold(y_valid, calibrated_valid, COSTS)
    curve = cost_curve(y_valid, calibrated_valid, COSTS)
    sensitivity = cost_ratio_sensitivity(y_valid, calibrated_valid)

    validation = evaluate_split(
        "valid", y_valid, calibrated_valid, threshold_choice.threshold, COSTS
    )

    # --- explanations -----------------------------------------------------
    importance = shap_importance_linear(model, X_valid)

    # --- the single use of the test set -----------------------------------
    test_scores = calibrator.transform(
        model.predict_proba(categoricals_as_strings(X_test))[:, 1]
    )
    test = evaluate_split("test", y_test, test_scores, threshold_choice.threshold, COSTS)

    # --- persist ----------------------------------------------------------
    categories = {
        column: [str(level) for level in X[column].cat.categories]
        for column in X.columns
        if isinstance(X[column].dtype, pd.CategoricalDtype)
    }
    preprocessor = model.named_steps["prepare"]
    artifact = ModelArtifact(
        model=model,
        calibrator=calibrator,
        feature_names=feature_names,
        categories=categories,
        threshold=threshold_choice.threshold,
        background_means=np.asarray(
            preprocessor.transform(categoricals_as_strings(X_train)), dtype="float64"
        ).mean(axis=0),
        transformed_names=list(preprocessor.get_feature_names_out()),
        metadata={
            "trained_at": pd.Timestamp.now().isoformat(timespec="seconds"),
            "model_type": "logistic regression (selected by rolling-origin CV)",
            "primary_metric": PRIMARY_METRIC,
            "selection": (
                "5 rolling-origin folds inside the training window; mean lift "
                "over the no-skill floor, worst fold as tie-breaker"
            ),
            "split": {
                "train_end": SPLIT.train_end,
                "valid_end": SPLIT.valid_end,
                "test_end": SPLIT.test_end,
            },
            "train_rows": int(len(X_train)),
            "train_positives": int(y_train.sum()),
            "calibration": (
                "Platt on pooled out-of-fold predictions from 5 folds "
                "(2.85%-18.96% prevalence); no validation data used"
            ),
            "calibrator": calibrator.as_dict(),
            "costs_are_placeholders": COSTS.is_placeholder,
            "cost_false_negative": COSTS.cost_false_negative,
            "cost_false_positive": COSTS.cost_false_positive,
        },
    )
    size_mb = save_artifact(artifact, ARTIFACT_PATH)

    result = TrainingResult(
        split_sizes=sizes,
        baseline_scores=baseline_scores,
        validation=validation,
        test=test,
        threshold_choice=threshold_choice,
        cost_curve=curve,
        shap_importance=importance,
        artifact_size_mb=size_mb,
        feature_names=feature_names,
        fold_detail=fold_detail,
        cost_sensitivity=sensitivity,
    )
    write_metrics_json(result)
    return result


def write_metrics_json(result: TrainingResult) -> Path:
    """Write monitoring/outputs/model_metrics.json - aggregate-only.

    This file is committed and is what Stage 4's /model/metrics endpoint
    serves, so it must contain nothing row-level. It holds metrics,
    intervals, the calibration table, the cost curve and SHAP importances.
    """
    MONITORING_OUTPUTS.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "primary_metric": PRIMARY_METRIC,
        "costs": {
            "cost_false_negative": COSTS.cost_false_negative,
            "cost_false_positive": COSTS.cost_false_positive,
            "ratio": COSTS.ratio,
            "are_placeholders": COSTS.is_placeholder,
            "note": (
                "Assumed placeholder costs. Olist publishes no figures for the "
                "cost of a late delivery; these are invented and used only to "
                "turn probabilities into a decision. No currency saving is claimed."
            ),
        },
        "split": {
            "rule": "time-based on purchase timestamp, no shuffling",
            "train_end": SPLIT.train_end,
            "valid_end": SPLIT.valid_end,
            "test_end": SPLIT.test_end,
            "replay_end": SPLIT.replay_end,
            "sizes": json.loads(
                result.split_sizes.to_json(orient="records", date_format="iso")
            ),
        },
        "selection": {
            "method": (
                "rolling-origin cross-validation, 5 folds inside the training "
                "window; criterion = mean PR-AUC lift over the no-skill floor, "
                "worst fold as tie-breaker"
            ),
            "selected": "logistic regression",
            "note": (
                "Selected over LightGBM: mean lift 1.956 vs 1.877, better on 4 "
                "of 5 folds. Stage 3 committed in advance to shipping the linear "
                "baseline if no boosted configuration beat it."
            ),
            "folds": json.loads(result.fold_detail.to_json(orient="records")),
        },
        "baselines_validation_pr_auc": {
            name: interval.as_dict() for name, interval in result.baseline_scores.items()
        },
        "validation": result.validation.as_dict(),
        "test": result.test.as_dict(),
        "chosen_threshold": result.threshold_choice.as_dict(),
        "calibration_validation": json.loads(
            result.validation.calibration.to_json(orient="records")
        ),
        "calibration_test": json.loads(
            result.test.calibration.to_json(orient="records")
        ),
        "cost_curve_validation": json.loads(
            result.cost_curve.round(5).to_json(orient="records")
        ),
        "cost_ratio_sensitivity_validation": json.loads(
            result.cost_sensitivity.to_json(orient="records")
        ),
        "bayes_threshold_at_assumed_costs": round(bayes_threshold(COSTS), 4),
        "shap_importance": json.loads(
            result.shap_importance.to_json(orient="records")
        ),
        "model": {
            "type": (
                "logistic regression (balanced class weights) + Platt "
                "calibration on pooled out-of-fold predictions"
            ),
            "n_features": len(result.feature_names),
            "features": result.feature_names,
            "artifact_size_mb": round(result.artifact_size_mb, 3),
        },
    }

    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return METRICS_PATH


def _rule(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


def main() -> None:
    result = train()

    _rule("SPLIT SIZES")
    print(result.split_sizes.to_string(index=False))

    _rule("ROLLING-ORIGIN FOLDS (selected model, out-of-fold)")
    print(result.fold_detail.to_string(index=False))

    _rule(f"CONTEXT - validation {PRIMARY_METRIC} (95% bootstrap CI)")
    prevalence = result.validation.prevalence
    print(f"no-skill floor (prevalence) = {prevalence:.4f}\n")
    for name, interval in result.baseline_scores.items():
        print(f"  {name:<26} {interval}")
    print(f"  {'SELECTED (calibrated)':<26} {result.validation.pr_auc}")

    _rule("CHOSEN THRESHOLD (validation only)")
    print(json.dumps(result.threshold_choice.as_dict(), indent=2))

    _rule("VALIDATION")
    print(json.dumps(result.validation.as_dict(), indent=2))

    _rule("TEST - used once, after everything was frozen")
    print(json.dumps(result.test.as_dict(), indent=2))

    _rule("COST SENSITIVITY (validation) - is the model worth acting on?")
    print(f"Bayes threshold at the assumed costs: {bayes_threshold(COSTS):.3f}")
    print(result.cost_sensitivity.to_string(index=False))

    _rule("CALIBRATION ON TEST (predicted vs observed)")
    print(result.test.calibration.to_string(index=False))

    _rule("SHAP GLOBAL IMPORTANCE")
    print(result.shap_importance.to_string(index=False))

    _rule("ARTIFACT")
    print(f"{ARTIFACT_PATH}  ->  {result.artifact_size_mb:.2f} MB")
    print(f"{METRICS_PATH}")

    run_id = log_to_mlflow(
        result,
        params={
            "model": "logistic_regression",
            "class_weight": "balanced",
            "selection": "rolling_origin_cv_5_folds",
            "selection_criterion": "mean_pr_auc_lift",
            "calibration": "platt_on_pooled_out_of_fold",
            "split_option": "A",
            "features_dropped": ",".join(FEATURES_EXCLUDED_BY_SELECTION) or "none",
            "random_seed": RANDOM_SEED,
        },
    )
    print(f"MLflow run: {run_id}")


if __name__ == "__main__":
    main()
