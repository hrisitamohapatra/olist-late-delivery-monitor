"""Loading the model once and turning a request into a scored answer.

Kept out of `app/main.py` so the scoring logic can be tested without an HTTP
client, and so the route handlers stay thin enough to read in one go.

The artifact is loaded **once, at startup**. Loading it per request would add
disk IO to every call and, worse, would let the API drift mid-flight if the
file changed underneath it: two identical requests could get two different
answers with no record of why.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from app.schemas import PredictRequest, PredictResponse, Reason
from src.config import MODELS_DIR
from src.model import ModelArtifact, load_artifact

ARTIFACT_PATH: Path = MODELS_DIR / "late_delivery_model.joblib"

DEFAULT_TOP_REASONS: int = 5

CAVEATS: tuple[str, ...] = (
    "The decision costs behind the threshold are assumed placeholders, not "
    "measured: a miss is treated as 4x worse than a false alarm.",
    "At that assumed ratio the model saves under 1% against simply never "
    "flagging, and only becomes clearly worthwhile at a ratio near 10:1.",
    "Probabilities are calibrated on 2017-2018 training periods averaging "
    "about 9% late and will read high in a calmer period.",
    "Educational, non-commercial project using the Olist dataset "
    "(CC BY-NC-SA 4.0). Not a production service.",
)
"""Attached to every prediction.

A caller who only ever reads the JSON should still learn that the threshold
rests on invented costs. Putting this in the response rather than only in the
README means the honesty travels with the number.
"""


class ModelNotLoadedError(RuntimeError):
    """Raised when scoring is attempted without a usable artifact."""


class ModelService:
    """Holds the loaded artifact and scores requests against it."""

    def __init__(self, artifact: ModelArtifact | None = None) -> None:
        self._artifact = artifact

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls, path: Path = ARTIFACT_PATH, logger: logging.Logger | None = None
    ) -> ModelService:
        """Load the artifact, or return an unloaded service.

        A missing artifact does **not** raise here. The API must still start
        so that `/health` can report the problem and the monitoring endpoints
        can keep serving - an API that refuses to boot tells you nothing,
        while one that boots and says "model_loaded: false" tells you exactly
        what is wrong.
        """
        try:
            artifact = load_artifact(path)
        except FileNotFoundError as error:
            if logger is not None:
                logger.warning(
                    "model_artifact_missing", extra={"context": {"error": str(error)}}
                )
            return cls(artifact=None)

        if logger is not None:
            logger.info(
                "model_loaded",
                extra={
                    "context": {
                        "n_features": len(artifact.feature_names),
                        "threshold": artifact.threshold,
                        "trained_at": artifact.metadata.get("trained_at"),
                        "model_type": artifact.metadata.get("model_type"),
                    }
                },
            )
        return cls(artifact=artifact)

    @property
    def is_loaded(self) -> bool:
        return self._artifact is not None

    @property
    def artifact(self) -> ModelArtifact:
        if self._artifact is None:
            raise ModelNotLoadedError(
                "no model artifact is loaded; the API was started without "
                f"{ARTIFACT_PATH.name}. Run `python -m src.train` to create it."
            )
        return self._artifact

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score(
        self, request: PredictRequest, top_n: int = DEFAULT_TOP_REASONS
    ) -> PredictResponse:
        """Score one order and explain the result."""
        artifact = self.artifact
        frame = pd.DataFrame([request.to_feature_row()])

        probability = float(artifact.predict_proba(frame)[0])
        reasons = self._top_reasons(artifact, frame, top_n=top_n)

        return PredictResponse(
            late_probability=round(probability, 6),
            flagged=bool(probability >= artifact.threshold),
            threshold=artifact.threshold,
            top_reasons=reasons,
            model_trained_at=str(artifact.metadata.get("trained_at", "unknown")),
            caveats=list(CAVEATS),
        )

    @staticmethod
    def _top_reasons(
        artifact: ModelArtifact, frame: pd.DataFrame, top_n: int
    ) -> list[Reason]:
        """The features that moved this prediction most, largest first.

        Ranked by absolute contribution, because a strong reason the order
        will be *on time* is as informative as a strong reason it will be
        late - a caller shown only risk-increasing factors would get a
        misleading picture of a safe order.
        """
        contributions = artifact.contributions(frame).iloc[0]
        ranked = contributions.reindex(
            contributions.abs().sort_values(ascending=False).index
        )

        reasons: list[Reason] = []
        for feature, contribution in ranked.head(top_n).items():
            raw_value = frame.iloc[0].get(feature)
            reasons.append(
                Reason(
                    feature=str(feature),
                    contribution=round(float(contribution), 5),
                    direction=(
                        "increases risk" if contribution > 0 else "reduces risk"
                    ),
                    value=None if pd.isna(raw_value) else str(raw_value),
                )
            )
        return reasons

    # ------------------------------------------------------------------
    # Introspection, for /health and /model/metrics
    # ------------------------------------------------------------------

    def describe(self) -> dict[str, object]:
        """Facts about the loaded model, for health and metrics responses."""
        if self._artifact is None:
            return {"model_loaded": False}
        return {
            "model_loaded": True,
            "model_trained_at": self._artifact.metadata.get("trained_at"),
            "threshold": self._artifact.threshold,
            "n_features": len(self._artifact.feature_names),
        }
