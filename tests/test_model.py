"""Tests for the models, the dtype coercions and the saved artifact.

The artifact tests matter most for Stage 4: the API loads this file and must
reproduce exactly the prediction training produced. The category-alignment
test is the one that would otherwise fail silently in production.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier

from src.model import (
    MajorityBaseline,
    ModelArtifact,
    PlattCalibrator,
    build_lightgbm,
    build_logistic_pipeline,
    build_selected_model,
    calibrate,
    categoricals_as_strings,
    coerce_for_model,
    imbalance_ratio,
    load_artifact,
    save_artifact,
)


@pytest.fixture
def synthetic_training_frame() -> tuple[pd.DataFrame, np.ndarray]:
    """3,000 invented orders with a genuine but noisy signal.

    Distance and promised_days drive lateness, so a working model must beat
    chance; the noise stops it being trivially perfect.

    The size is not arbitrary: the selected configuration uses
    `min_child_samples=200`, so a few hundred rows cannot support a single
    split and the model would correctly predict a near-constant - making the
    test fail for a reason that has nothing to do with the code.
    """
    rng = np.random.default_rng(42)
    n = 3_000
    distance = rng.uniform(0, 2000, n)
    promised = rng.uniform(5, 40, n)
    risk = (distance / 2000.0) * 0.6 + (1.0 - promised / 40.0) * 0.4
    y = (rng.random(n) < risk * 0.5).astype(int)

    X = pd.DataFrame(
        {
            "distance_km": distance,
            "promised_days": promised,
            "freight_total": rng.uniform(5, 80, n),
            "n_items": pd.array(rng.integers(1, 4, n), dtype="Int64"),
            "customer_state": pd.Categorical(
                rng.choice(["SP", "RJ", "MG"], n), categories=["SP", "RJ", "MG"]
            ),
        }
    )
    return X, y


class TestMajorityBaseline:
    def test_it_predicts_the_training_prevalence(self) -> None:
        X = pd.DataFrame({"a": range(100)})
        y = np.array([1] * 7 + [0] * 93)

        model = MajorityBaseline().fit(X, y)

        assert model.prevalence_ == pytest.approx(0.07)
        assert model.predict_proba(X)[:, 1] == pytest.approx(np.full(100, 0.07))

    def test_probabilities_sum_to_one(self) -> None:
        X = pd.DataFrame({"a": range(10)})
        model = MajorityBaseline().fit(X, np.array([0, 1] * 5))
        assert model.predict_proba(X).sum(axis=1) == pytest.approx(np.ones(10))

    def test_it_predicts_the_majority_class_for_every_order(self) -> None:
        """Its accuracy is excellent and its usefulness is nil - the whole
        argument for not using accuracy on this problem."""
        X = pd.DataFrame({"a": range(100)})
        y = np.array([1] * 7 + [0] * 93)
        model = MajorityBaseline().fit(X, y)
        assert (model.predict(X) == 0).all()


class TestImbalanceRatio:
    def test_it_is_negatives_over_positives(self) -> None:
        y = np.array([1] * 10 + [0] * 90)
        assert imbalance_ratio(y) == pytest.approx(9.0)

    def test_no_positives_raises_rather_than_dividing_by_zero(self) -> None:
        with pytest.raises(ValueError, match="no late orders"):
            imbalance_ratio(np.zeros(20))


class TestCoercions:
    def test_nullable_integers_become_float(self) -> None:
        """LightGBM rejects pandas' nullable extension dtypes."""
        X = pd.DataFrame(
            {
                "zip": pd.array([1001, None, 3003], dtype="Int32"),
                "items": pd.array([1, 2, 3], dtype="Int64"),
            }
        )
        coerced = coerce_for_model(X)

        assert coerced["zip"].dtype == "float64"
        assert coerced["items"].dtype == "float64"
        assert np.isnan(coerced.loc[1, "zip"])

    def test_missingness_survives_the_coercion(self) -> None:
        X = pd.DataFrame({"zip": pd.array([1001, None], dtype="Int32")})
        assert coerce_for_model(X)["zip"].isna().sum() == 1

    def test_category_columns_are_left_alone(self) -> None:
        X = pd.DataFrame({"state": pd.Categorical(["SP", "RJ"])})
        assert isinstance(coerce_for_model(X)["state"].dtype, pd.CategoricalDtype)

    def test_categoricals_as_strings_converts_for_the_linear_model(self) -> None:
        """The one-hot encoder's imputer cannot write "missing" into a
        categorical column that has no such level."""
        X = pd.DataFrame({"state": pd.Categorical(["SP", None, "RJ"])})
        converted = categoricals_as_strings(X)

        assert not isinstance(converted["state"].dtype, pd.CategoricalDtype)
        assert converted.loc[0, "state"] == "SP"
        assert converted.loc[1, "state"] is None


class TestModelsFit:
    def test_lightgbm_beats_chance_on_a_signal_it_should_find(
        self, synthetic_training_frame: tuple[pd.DataFrame, np.ndarray]
    ) -> None:
        from src.metrics import roc_auc

        X, y = synthetic_training_frame
        model = build_lightgbm(scale_pos_weight=imbalance_ratio(y))
        model.fit(coerce_for_model(X), y, categorical_feature="auto")

        scores = model.predict_proba(coerce_for_model(X))[:, 1]
        assert roc_auc(y, scores) > 0.65

    def test_lightgbm_uses_the_shallow_configuration(self) -> None:
        """Pinned because the depth was chosen on evidence, not taste: 31
        leaves was the worst of the eight candidates across five folds."""
        model = build_lightgbm(scale_pos_weight=10.0)
        assert model.num_leaves == 7
        assert model.min_child_samples == 200
        assert model.reg_lambda == 5.0
        assert model.n_estimators == 300

    def test_the_selected_model_is_the_linear_one(self) -> None:
        """The decision that came out of rolling-origin selection.

        Pinned so that swapping the served model is a deliberate, visible
        change rather than a silent edit to a training script. LightGBM lost
        on mean lift across five folds (1.877 against 1.956) and Stage 3 had
        committed in advance to shipping the linear baseline if it was not
        beaten.
        """
        from sklearn.linear_model import LogisticRegression

        model = build_selected_model(["distance_km", "customer_state"])
        assert isinstance(model.named_steps["model"], LogisticRegression)
        assert model.named_steps["model"].class_weight == "balanced"

    def test_logistic_pipeline_handles_missing_and_categorical_input(
        self, synthetic_training_frame: tuple[pd.DataFrame, np.ndarray]
    ) -> None:
        X, y = synthetic_training_frame
        X = X.copy()
        X.loc[:20, "distance_km"] = np.nan

        pipeline = build_logistic_pipeline(list(X.columns))
        pipeline.fit(categoricals_as_strings(X), y)
        scores = pipeline.predict_proba(categoricals_as_strings(X))[:, 1]

        assert len(scores) == len(X)
        assert np.isfinite(scores).all()


class TestCalibration:
    def test_calibration_leaves_the_underlying_model_untouched(
        self, synthetic_training_frame: tuple[pd.DataFrame, np.ndarray]
    ) -> None:
        """FrozenEstimator must prevent a refit.

        Without freezing, CalibratedClassifierCV would retrain the model on
        the calibration data - which is not calibration, and would mean the
        committed artifact was fitted on data the metrics call held out.
        """
        X, y = synthetic_training_frame
        model = build_lightgbm(scale_pos_weight=imbalance_ratio(y))
        model.fit(coerce_for_model(X), y, categorical_feature="auto")
        before = model.predict_proba(coerce_for_model(X))[:, 1].copy()

        calibrate(model, coerce_for_model(X), y)
        after = model.predict_proba(coerce_for_model(X))[:, 1]

        assert before == pytest.approx(after)

    def test_calibration_is_monotone_so_ranking_is_preserved(
        self, synthetic_training_frame: tuple[pd.DataFrame, np.ndarray]
    ) -> None:
        """Platt scaling cannot change PR-AUC or ROC-AUC appreciably.

        This is why model selection can be done on uncalibrated scores and
        calibration applied afterwards without reopening the choice.
        """
        from src.metrics import roc_auc

        X, y = synthetic_training_frame
        Xc = coerce_for_model(X)
        model = build_lightgbm(scale_pos_weight=imbalance_ratio(y))
        model.fit(Xc, y, categorical_feature="auto")

        raw = roc_auc(y, model.predict_proba(Xc)[:, 1])
        calibrated = calibrate(model, Xc, y)
        cooked = roc_auc(y, calibrated.predict_proba(Xc)[:, 1])

        assert cooked == pytest.approx(raw, abs=0.02)


@pytest.fixture
def fitted_artifact(
    synthetic_training_frame: tuple[pd.DataFrame, np.ndarray],
) -> ModelArtifact:
    """An artifact shaped exactly like the one `src.train` writes."""
    X, y = synthetic_training_frame
    prepared = categoricals_as_strings(X)

    model = build_selected_model(list(X.columns))
    model.fit(prepared, y)

    raw = model.predict_proba(prepared)[:, 1]
    calibrator = PlattCalibrator().fit(raw, y)

    preprocessor = model.named_steps["prepare"]
    return ModelArtifact(
        model=model,
        calibrator=calibrator,
        feature_names=list(X.columns),
        categories={"customer_state": ["SP", "RJ", "MG"]},
        threshold=0.3,
        metadata={"trained_at": "2026-12-05T00:00:00", "note": "synthetic"},
        background_means=np.asarray(
            preprocessor.transform(prepared), dtype="float64"
        ).mean(axis=0),
        transformed_names=list(preprocessor.get_feature_names_out()),
    )


class TestArtifact:
    def test_round_trip_preserves_predictions_exactly(
        self,
        fitted_artifact: ModelArtifact,
        synthetic_training_frame: tuple[pd.DataFrame, np.ndarray],
        tmp_path,
    ) -> None:
        """What Stage 4 depends on: the API must reproduce training's output."""
        X, _ = synthetic_training_frame
        before = fitted_artifact.predict_proba(X)

        path = tmp_path / "model.joblib"
        save_artifact(fitted_artifact, path)
        after = load_artifact(path).predict_proba(X)

        assert before == pytest.approx(after)

    def test_saved_artifact_is_small_enough_to_commit(
        self, fitted_artifact: ModelArtifact, tmp_path
    ) -> None:
        size_mb = save_artifact(fitted_artifact, tmp_path / "model.joblib")
        assert size_mb < 10.0

    def test_a_sidecar_json_records_the_metadata(
        self, fitted_artifact: ModelArtifact, tmp_path
    ) -> None:
        import json

        path = tmp_path / "model.joblib"
        save_artifact(fitted_artifact, path)
        sidecar = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))

        assert sidecar["threshold"] == 0.3
        assert "feature_names" in sidecar
        assert sidecar["size_mb"] > 0

    def test_missing_features_raise_a_named_error(
        self, fitted_artifact: ModelArtifact
    ) -> None:
        with pytest.raises(ValueError, match="missing features"):
            fitted_artifact.predict_proba(pd.DataFrame({"distance_km": [10.0]}))

    def test_column_order_does_not_change_the_prediction(
        self,
        fitted_artifact: ModelArtifact,
        synthetic_training_frame: tuple[pd.DataFrame, np.ndarray],
    ) -> None:
        """A JSON request has no column order; align() must impose one."""
        X, _ = synthetic_training_frame
        shuffled = X.loc[:, list(reversed(X.columns))]

        assert fitted_artifact.predict_proba(X) == pytest.approx(
            fitted_artifact.predict_proba(shuffled)
        )

    def test_a_category_encodes_the_same_however_it_arrives(
        self, fitted_artifact: ModelArtifact
    ) -> None:
        """The silent-wrongness case, in its post-redesign form.

        A JSON request supplies plain strings; a replay batch may supply a
        pandas Categorical whose levels happen to be in a different order.
        Both must score identically, or the API and the monitoring would
        disagree about the same order.
        """
        row = {
            "distance_km": [1500.0],
            "promised_days": [10.0],
            "freight_total": [40.0],
            "n_items": [2],
            "customer_state": ["MG"],
        }
        as_strings = pd.DataFrame(row)
        as_categorical = pd.DataFrame(row)
        as_categorical["customer_state"] = pd.Categorical(
            ["MG"], categories=["MG", "RJ", "SP"]
        )

        assert fitted_artifact.predict_proba(as_strings) == pytest.approx(
            fitted_artifact.predict_proba(as_categorical)
        )

    def test_an_unknown_category_does_not_crash_the_prediction(
        self, fitted_artifact: ModelArtifact
    ) -> None:
        """A state the model never saw must not crash the API.

        The one-hot encoder is configured with
        `handle_unknown="infrequent_if_exist"`, so an unseen level is folded
        into the rare bucket instead of raising.
        """
        frame = pd.DataFrame(
            {
                "distance_km": [1500.0],
                "promised_days": [10.0],
                "freight_total": [40.0],
                "n_items": [2],
                "customer_state": ["ZZ"],
            }
        )
        probability = fitted_artifact.predict_proba(frame)
        assert 0.0 <= probability[0] <= 1.0


class TestPlattCalibrator:
    def test_it_is_monotone_so_ranking_survives(self) -> None:
        """The property that lets selection happen on uncalibrated scores."""
        rng = np.random.default_rng(11)
        raw = rng.random(2000)
        y = (rng.random(2000) < raw * 0.4).astype(int)

        calibrator = PlattCalibrator().fit(raw, y)
        ordered_input = np.linspace(0.01, 0.99, 50)
        output = calibrator.transform(ordered_input)

        assert (np.diff(output) > 0).all()

    def test_it_pulls_predictions_towards_the_observed_rate(self) -> None:
        """A model that says 0.5 everywhere when 10% are late should be
        corrected downwards."""
        raw = np.full(4000, 0.5)
        y = np.zeros(4000, dtype=int)
        y[:400] = 1

        calibrator = PlattCalibrator().fit(raw, y)

        assert calibrator.transform(np.array([0.5]))[0] == pytest.approx(0.1, abs=0.02)

    def test_output_stays_in_the_unit_interval(self) -> None:
        rng = np.random.default_rng(12)
        raw = rng.random(500)
        y = (rng.random(500) < 0.2).astype(int)
        calibrator = PlattCalibrator().fit(raw, y)

        extreme = calibrator.transform(np.array([0.0, 1.0]))
        assert (extreme >= 0.0).all() and (extreme <= 1.0).all()
        assert np.isfinite(extreme).all()

    def test_zero_and_one_do_not_produce_infinities(self) -> None:
        """logit(0) is -inf; the clipping is what prevents a NaN model."""
        raw = np.array([0.0, 0.0, 1.0, 1.0, 0.5, 0.5])
        y = np.array([0, 0, 1, 1, 0, 1])
        calibrator = PlattCalibrator().fit(raw, y)
        assert np.isfinite(calibrator.coef_)
        assert np.isfinite(calibrator.intercept_)

    def test_an_unfitted_calibrator_refuses_to_transform(self) -> None:
        with pytest.raises(ValueError, match="not fitted"):
            PlattCalibrator().transform(np.array([0.5]))

    def test_it_records_how_much_data_it_was_fitted_on(self) -> None:
        """Reported in the artifact metadata, because a calibrator fitted on
        a few hundred rows deserves less trust than one fitted on 50,000."""
        calibrator = PlattCalibrator().fit(
            np.linspace(0.1, 0.9, 100), np.array([0, 1] * 50)
        )
        assert calibrator.as_dict()["n_calibration_rows"] == 100


class TestContributions:
    def test_contributions_are_returned_per_original_feature(
        self,
        fitted_artifact: ModelArtifact,
        synthetic_training_frame: tuple[pd.DataFrame, np.ndarray],
    ) -> None:
        """One-hot columns must be summed back into their parent feature,
        so the API says "customer_state" not twenty-seven indicators."""
        X, _ = synthetic_training_frame
        contributions = fitted_artifact.contributions(X.head(5))

        assert set(contributions.columns) == set(X.columns)
        assert len(contributions) == 5

    def test_contributions_sum_to_the_models_logit_offset(
        self,
        fitted_artifact: ModelArtifact,
        synthetic_training_frame: tuple[pd.DataFrame, np.ndarray],
    ) -> None:
        """The exactness check, and the reason SHAP is not needed at serving.

        For a linear model the contributions are exact SHAP values, so they
        must sum to (raw logit - logit at the background mean). If this holds,
        the API's "top reasons" are a faithful decomposition rather than a
        plausible-looking approximation.
        """
        X, _ = synthetic_training_frame
        sample = X.head(20)

        estimator = fitted_artifact.model.named_steps["model"]
        preprocessor = fitted_artifact.model.named_steps["prepare"]

        transformed = np.asarray(
            preprocessor.transform(fitted_artifact.align(sample)), dtype="float64"
        )
        actual_logit = transformed @ estimator.coef_[0] + estimator.intercept_[0]
        background_logit = (
            fitted_artifact.background_means @ estimator.coef_[0]
            + estimator.intercept_[0]
        )

        summed = fitted_artifact.contributions(sample).sum(axis=1).to_numpy()

        assert summed == pytest.approx(actual_logit - background_logit, abs=1e-8)

    def test_a_category_level_with_underscores_maps_to_the_right_parent(
        self, fitted_artifact: ModelArtifact
    ) -> None:
        """Product categories like `bed_bath_table` contain underscores, so
        the parent lookup must take the longest matching feature name rather
        than splitting on the first underscore."""
        assert (
            fitted_artifact._parent_feature("categorical__customer_state_MG")
            == "customer_state"
        )
        assert (
            fitted_artifact._parent_feature("numeric__distance_km") == "distance_km"
        )

    def test_an_artifact_without_a_background_explains_why_it_cannot(
        self, fitted_artifact: ModelArtifact
    ) -> None:
        fitted_artifact.background_means = None
        with pytest.raises(ValueError, match="no explanation background"):
            fitted_artifact.contributions(pd.DataFrame())

    def test_predict_flag_applies_the_stored_threshold(
        self,
        fitted_artifact: ModelArtifact,
        synthetic_training_frame: tuple[pd.DataFrame, np.ndarray],
    ) -> None:
        X, _ = synthetic_training_frame
        probabilities = fitted_artifact.predict_proba(X)
        flags = fitted_artifact.predict_flag(X)

        assert set(np.unique(flags)) <= {0, 1}
        assert (flags == (probabilities >= 0.3).astype(int)).all()

    def test_loading_a_missing_artifact_explains_how_to_make_one(
        self, tmp_path
    ) -> None:
        with pytest.raises(FileNotFoundError, match="src.train"):
            load_artifact(tmp_path / "nope.joblib")

    def test_an_oversized_artifact_is_refused(
        self, fitted_artifact: ModelArtifact, tmp_path, monkeypatch
    ) -> None:
        """An artifact too big to commit would break the Stage 7 container
        job, which has no data and cannot retrain."""
        monkeypatch.setattr("src.model.MODEL_ARTIFACT_MAX_MB", 0.0000001)
        with pytest.raises(ValueError, match="over the"):
            save_artifact(fitted_artifact, tmp_path / "big.joblib")
