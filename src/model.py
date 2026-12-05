"""The models: two baselines, a LightGBM, a calibrator, and artifact IO.

Baselines are not a formality. Without them a PR-AUC of 0.25 is an
uninterpretable number; with them it is "three and a half times what guessing
the prevalence achieves, and clearly better than a linear model on the same
features". If LightGBM could not beat logistic regression here, the right
conclusion would be to ship the logistic regression.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MODEL_ARTIFACT_MAX_MB, RANDOM_SEED

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "customer_state",
    "seller_state",
    "product_category",
)


def coerce_for_model(X: pd.DataFrame) -> pd.DataFrame:
    """Convert pandas nullable integer columns to float64.

    Stage 2 reads zip prefixes and item counts as nullable `Int32`/`Int64`,
    which is right for joining (an integer key cannot become `1001.0`) but
    not for modelling: LightGBM does not accept pandas' nullable extension
    dtypes and would either raise or silently cast. float64 holds both the
    values and the missingness, and nothing here needs integer exactness.

    Category columns are left untouched - LightGBM uses them natively. So are
    string columns: under pandas 3 a plain text column is *also* an extension
    dtype, so testing for "extension dtype" alone would try to cast a state
    code like "ZZ" to a float. The numeric check is what makes this safe.
    """
    coerced = X.copy()
    for column in coerced.columns:
        dtype = coerced[column].dtype
        if isinstance(dtype, pd.CategoricalDtype):
            continue
        if pd.api.types.is_extension_array_dtype(dtype) and pd.api.types.is_numeric_dtype(
            dtype
        ):
            coerced[column] = coerced[column].astype("float64")
    return coerced


def categoricals_as_strings(X: pd.DataFrame) -> pd.DataFrame:
    """Turn category columns into plain strings, for the linear baseline.

    `SimpleImputer(strategy="constant", fill_value="missing")` cannot write
    "missing" into a categorical column that has no such level, so the
    logistic pipeline sees strings while LightGBM sees categories.
    """
    converted = coerce_for_model(X)
    for column in converted.columns:
        if isinstance(X[column].dtype, pd.CategoricalDtype):
            converted[column] = X[column].astype("object").where(
                X[column].notna(), None
            )
    return converted


# ---------------------------------------------------------------------------
# Baseline 1: predict the majority class
# ---------------------------------------------------------------------------


class MajorityBaseline(BaseEstimator, ClassifierMixin):
    """Always predicts the training prevalence. The floor to beat.

    Its accuracy is excellent (it is right about 93% of the time on this
    data) and its PR-AUC equals the prevalence. That contrast is the clearest
    possible argument for why accuracy is the wrong metric here, which is why
    this baseline is reported rather than assumed.
    """

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> MajorityBaseline:
        y = np.asarray(y)
        self.prevalence_: float = float(y.mean())
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        constant = np.full(len(X), self.prevalence_)
        return np.column_stack([1.0 - constant, constant])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------------------------------------------------------------------
# Baseline 2: logistic regression
# ---------------------------------------------------------------------------


def build_logistic_pipeline(feature_names: list[str]) -> Pipeline:
    """Logistic regression with the preprocessing it actually needs.

    Trees shrug off missing values, unscaled inputs and high-cardinality
    categories; a linear model needs all three handled, so the pipeline does:

    * **median imputation** for numeric gaps (distance, category, dimensions);
    * **standard scaling**, without which the regulariser would effectively
      penalise `product_weight_g` far more than `freight_ratio` purely
      because grams are bigger numbers than ratios;
    * **one-hot encoding** with `min_frequency=50`, which folds rare
      categories into one bucket instead of giving 73 product categories and
      27 states their own near-empty columns.

    `class_weight="balanced"` for the same reason LightGBM gets
    `scale_pos_weight`: without it the model can minimise loss by predicting
    "on time" for everything.
    """
    categorical = [f for f in feature_names if f in CATEGORICAL_FEATURES]
    numeric = [f for f in feature_names if f not in CATEGORICAL_FEATURES]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy="constant", fill_value="missing"),
                        ),
                        (
                            "encode",
                            OneHotEncoder(
                                handle_unknown="infrequent_if_exist",
                                min_frequency=50,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )

    return Pipeline(
        [
            ("prepare", preprocessor),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def build_selected_model(feature_names: list[str]) -> Pipeline:
    """The model this project ships: logistic regression.

    It is deliberately the same function as `build_logistic_pipeline`, under
    the name the rest of the code calls, so that "which model is served" is a
    single visible line rather than something to infer from a training script.

    **Why the linear model and not the boosted one.** Scored across five
    rolling-origin folds inside the training window, with late rates from
    2.85% to 18.96%, logistic regression reached a mean lift of 1.956 over
    the no-skill floor against 1.877 for the best LightGBM configuration, and
    was the better model on four of the five folds. Stage 3 stated in advance
    that if no boosted configuration beat the linear baseline, the linear
    baseline ships. It did not, so it does.

    That is a good outcome rather than a disappointing one: with ~5,100
    positive training orders and a weak signal, there is little non-linear
    structure to find, and the simpler model is better calibrated, smaller to
    serve, and able to explain any prediction with an exact dot product.
    """
    return build_logistic_pipeline(feature_names)


# ---------------------------------------------------------------------------
# An alternative that was tried and not selected: LightGBM
# ---------------------------------------------------------------------------


def build_lightgbm(scale_pos_weight: float) -> LGBMClassifier:
    """Gradient-boosted trees, class-weighted, with native categoricals.

    Parameter choices and why, since "I used the defaults" is not an answer:

    * `scale_pos_weight` = negatives/positives, so the ~13:1 imbalance does
      not let the model ignore late orders. This *distorts* the predicted
      probabilities upward, which is precisely why a calibration step
      follows; the two decisions go together.
    * `n_estimators=300`, `learning_rate=0.05` - a deliberate fixed budget
      with **no early stopping**. Early stopping would mean consulting the
      validation set during fitting, and validation is already being used for
      calibration and for the threshold. Spending it a third time buys little
      and muddies the story.
    * `num_leaves=7`, `min_child_samples=200`, `reg_lambda=5.0` - a much
      shallower model than the usual default, chosen on validation evidence
      rather than taste. The first attempt used 31 leaves and scored *below*
      logistic regression (0.1281 against 0.1416); with only ~5,100 positive
      orders in train, 31-leaf trees carve out leaves holding a handful of
      late orders and memorise them. Shallow trees plus dropping
      `purchase_month` took validation PR-AUC to 0.1629. See `src/tune.py`
      for the full comparison.
    * `subsample`/`colsample_bytree=0.8` - ordinary variance reduction.
    * `verbosity=-1` because LightGBM is otherwise extremely chatty about
      finding no further splits.
    """
    return LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=7,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbosity=-1,
    )


def imbalance_ratio(y: np.ndarray) -> float:
    """negatives / positives, for scale_pos_weight."""
    y = np.asarray(y)
    positives = float(y.sum())
    if positives == 0:
        raise ValueError("cannot weight classes: the training split has no late orders")
    return float(len(y) - positives) / positives


class PlattCalibrator:
    """A one-dimensional logistic map from raw scores to probabilities.

    Why hand-rolled rather than `CalibratedClassifierCV`. The calibration
    data here is the pooled **out-of-fold** predictions from five
    rolling-origin folds, whose late rates run from 2.85% to 18.96%. That
    multi-period pooling is the whole point: the first attempt fitted a
    calibrator on one 5.53%-late window, applied it to a 2.28%-late one, and
    produced predictions that were systematically too high (0.138 predicted
    against 0.042 observed).

    `CalibratedClassifierCV` would have worked, but it refits the estimator
    once per fold and averages five models. That is a different, heavier
    object than the single model being explained by SHAP, and "the served
    probability comes from an ensemble while the explanation comes from one
    model" is not a sentence worth having to defend. This keeps one model,
    one monotone transform, and both are inspectable.

    Being monotone, it cannot change the ranking - so PR-AUC and ROC-AUC are
    the same before and after, and selection stays valid.
    """

    def __init__(self) -> None:
        self.coef_: float = 1.0
        self.intercept_: float = 0.0
        self.fitted_: bool = False
        self.n_calibration_rows_: int = 0

    @staticmethod
    def _logit(probability: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
        """log(p / (1-p)), clipped so 0 and 1 cannot become infinite."""
        clipped = np.clip(np.asarray(probability, dtype="float64"), epsilon, 1 - epsilon)
        return np.log(clipped / (1.0 - clipped))

    def fit(self, raw_scores: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        """Fit on (raw score, outcome) pairs from held-out predictions."""
        features = self._logit(raw_scores).reshape(-1, 1)
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        model.fit(features, np.asarray(y))

        self.coef_ = float(model.coef_[0, 0])
        self.intercept_ = float(model.intercept_[0])
        self.fitted_ = True
        self.n_calibration_rows_ = len(features)
        return self

    def transform(self, raw_scores: np.ndarray) -> np.ndarray:
        """Map raw scores to calibrated probabilities."""
        if not self.fitted_:
            raise ValueError("calibrator is not fitted")
        logits = self.coef_ * self._logit(raw_scores) + self.intercept_
        return 1.0 / (1.0 + np.exp(-logits))

    def as_dict(self) -> dict[str, float | int]:
        return {
            "coef": round(self.coef_, 6),
            "intercept": round(self.intercept_, 6),
            "n_calibration_rows": self.n_calibration_rows_,
        }


def calibrate(
    fitted_model: Any, X_calibration: pd.DataFrame, y_calibration: np.ndarray
) -> CalibratedClassifierCV:
    """Wrap a fitted model in Platt scaling, fitted on held-out data.

    `FrozenEstimator` guarantees the underlying LightGBM is left exactly as
    trained: only the mapping from its scores to probabilities is learned
    here. (It replaces the old `cv="prefit"`, which scikit-learn removed in
    1.6 - without freezing, `CalibratedClassifierCV` would refit the model on
    the calibration data, which is not what calibration means.)

    **Sigmoid, not isotonic**, chosen in advance rather than by trying both:
    isotonic regression is non-parametric and needs a lot of positives to
    behave, and the calibration split has around 750. Platt scaling fits two
    parameters and degrades gracefully. Picking the method by comparing
    results on the same data would be one more quiet way of fitting to it.
    """
    calibrator = CalibratedClassifierCV(
        FrozenEstimator(fitted_model), method="sigmoid"
    )
    calibrator.fit(X_calibration, y_calibration)
    return calibrator


# ---------------------------------------------------------------------------
# Artifact: what gets committed and served
# ---------------------------------------------------------------------------


@dataclass
class ModelArtifact:
    """Everything the API needs to reproduce a prediction, and nothing else.

    Two pieces, deliberately separate: the fitted pipeline that ranks orders,
    and the monotone calibrator that turns its score into a probability. The
    threshold is stored alongside so the API cannot invent its own.

    `categories` holds the vocabularies seen in training. The pipeline's
    one-hot encoder already copes with an unseen value, so these are not
    needed to encode correctly - they are kept so Stage 4 can validate a
    request and tell the caller "SP, RJ, MG..." rather than failing vaguely.
    """

    model: Pipeline
    calibrator: PlattCalibrator
    feature_names: list[str]
    categories: dict[str, list[str]]
    threshold: float
    metadata: dict[str, Any]
    background_means: np.ndarray | None = None
    transformed_names: list[str] | None = None

    def align(self, X: pd.DataFrame) -> pd.DataFrame:
        """Coerce incoming features to exactly the training schema.

        Three jobs: check nothing is missing, put the columns in the order
        the pipeline was fitted on (a JSON request has no column order), and
        convert dtypes to what the pipeline expects - floats for the nullable
        integers, plain strings for the categoricals.
        """
        missing = [f for f in self.feature_names if f not in X.columns]
        if missing:
            raise ValueError(f"missing features: {missing}")
        return categoricals_as_strings(X.loc[:, self.feature_names])

    def raw_score(self, X: pd.DataFrame) -> np.ndarray:
        """The uncalibrated model score. Exposed for monitoring and tests."""
        return self.model.predict_proba(self.align(X))[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of being late, one value per row."""
        return self.calibrator.transform(self.raw_score(X))

    def predict_flag(self, X: pd.DataFrame) -> np.ndarray:
        """Whether each order is flagged, at the stored threshold."""
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-order, per-feature contributions in log-odds. The "top reasons".

        For a linear model these are **exact SHAP values**, not an
        approximation: the SHAP value of feature j is
        `coef_j * (x_j - E[x_j])`, which is what this computes. That is a
        genuine advantage of having ended up with a linear model - the API
        can explain a prediction with a dot product instead of loading the
        `shap` package into the container.

        One-hot columns are summed back into their parent feature, so the
        caller sees "customer_state" contributed +0.4 rather than twenty-seven
        separate state indicators.

        Positive means "pushed this order towards late".
        """
        if self.background_means is None or self.transformed_names is None:
            raise ValueError(
                "this artifact carries no explanation background; it was saved "
                "before contributions were supported - retrain to add them"
            )

        preprocessor = self.model.named_steps["prepare"]
        estimator = self.model.named_steps["model"]

        transformed = np.asarray(preprocessor.transform(self.align(X)), dtype="float64")
        centred = transformed - self.background_means
        per_column = centred * estimator.coef_[0]

        grouped: dict[str, np.ndarray] = {}
        for position, name in enumerate(self.transformed_names):
            parent = self._parent_feature(name)
            if parent in grouped:
                grouped[parent] = grouped[parent] + per_column[:, position]
            else:
                grouped[parent] = per_column[:, position].copy()

        return pd.DataFrame(grouped, index=X.index)

    def _parent_feature(self, transformed_name: str) -> str:
        """Map a transformed column name back to the feature it came from.

        ColumnTransformer emits names like `numeric__distance_km` and
        `categorical__customer_state_SP`. The numeric case is a direct match;
        the categorical case needs the longest feature name that prefixes the
        remainder, because a level can itself contain an underscore (and many
        product categories do).
        """
        _, _, remainder = transformed_name.partition("__")
        if remainder in self.feature_names:
            return remainder

        candidates = [
            feature
            for feature in self.feature_names
            if remainder.startswith(f"{feature}_")
        ]
        if candidates:
            return max(candidates, key=len)
        return remainder


def save_artifact(artifact: ModelArtifact, path: Path) -> float:
    """Persist the artifact and return its size in MB.

    Raises if it exceeds the committable budget, because an artifact too big
    to commit breaks the Stage 7 container job, which has no Olist data and
    cannot retrain.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path, compress=3)

    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MODEL_ARTIFACT_MAX_MB:
        raise ValueError(
            f"model artifact is {size_mb:.2f} MB, over the "
            f"{MODEL_ARTIFACT_MAX_MB} MB budget; reduce n_estimators or num_leaves"
        )

    sidecar = path.with_suffix(".meta.json")
    sidecar.write_text(
        json.dumps(
            {
                "size_mb": round(size_mb, 3),
                "feature_names": artifact.feature_names,
                "threshold": artifact.threshold,
                **artifact.metadata,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return size_mb


def load_artifact(path: Path) -> ModelArtifact:
    """Load a saved artifact.

    joblib unpickles, so this must only ever be pointed at the artifact this
    project produced and committed - never at an uploaded file.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"no model artifact at {path}; run `python -m src.train` first"
        )
    return joblib.load(path)
