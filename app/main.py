"""The FastAPI service: /health, /predict, and read-only monitoring endpoints.

Deliberately small. The scoring lives in `app/model_service.py`, the file
access in `app/monitoring_store.py`, and the validation in `app/schemas.py`,
so each route handler is short enough to check by eye.

Run it locally with:

    .venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

Bound to 127.0.0.1 and nothing else. CORS allows exactly one origin, the Vite
dev server. There is no authentication because there is nothing to protect
and nothing to mutate: every endpoint is a read, the service holds no data
between requests, and it is not deployed anywhere.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.logging_config import configure_logging, log_error, log_event, log_warning
from app.model_service import ModelNotLoadedError, ModelService
from app.monitoring_store import (
    OUTPUTS,
    MonitoringDataUnavailableError,
    MonitoringStore,
    RowLevelDataError,
)
from app.schemas import (
    ErrorResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
from src.config import CORS_ALLOWED_ORIGINS

logger = configure_logging()

# Module-level singletons, replaced inside the lifespan handler. Tests reach
# in and swap these, which is why they are plain module attributes rather
# than hidden in a closure.
model_service: ModelService = ModelService(artifact=None)
monitoring_store: MonitoringStore = MonitoringStore()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup, not per request.

    A missing artifact is logged and the API still starts, so `/health` can
    report `model_loaded: false` and the monitoring endpoints keep working.
    An API that refuses to boot tells an operator nothing.
    """
    global model_service
    model_service = ModelService.load(logger=logger)
    log_event(
        logger,
        "startup",
        model_loaded=model_service.is_loaded,
        monitoring_outputs=monitoring_store.availability(),
        cors_allowed_origins=list(CORS_ALLOWED_ORIGINS),
    )
    yield
    log_event(logger, "shutdown")


app = FastAPI(
    title="Olist late-delivery monitor",
    version="0.4.0",
    summary="Predicts at purchase time whether an order will arrive late.",
    description=(
        "Educational, non-commercial project built on the Brazilian "
        "E-Commerce Public Dataset by Olist (CC BY-NC-SA 4.0). The decision "
        "threshold rests on assumed placeholder costs; see /model/metrics."
    ),
    lifespan=lifespan,
    # FastAPI builds OpenTelemetry spans, metrics and log records by default.
    # It is only *instrumentation* - nothing is exported unless OTLP exporter
    # environment variables or `FASTAPI_OTEL_AUTO_CONFIGURE=true` are set, so
    # the default sends nothing anywhere. It is switched off here regardless,
    # for two reasons: this project promises not to make network calls, and
    # the `logs` channel records validation failures including exception
    # messages, which is a second path for request data to travel down that
    # the privacy rules in app/logging_config.py would not cover.
    telemetry={"tracing": False, "metrics": False, "logs": False},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(CORS_ALLOWED_ORIGINS),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ---------------------------------------------------------------------------
# Error handling: one envelope for every failure
# ---------------------------------------------------------------------------


@app.exception_handler(RequestValidationError)
async def handle_validation_error(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Turn Pydantic's errors into a clear, field-by-field 422.

    The default FastAPI shape is already informative but nests the field path
    inside a `loc` array that a frontend has to unpick. This flattens it to
    `field` and `message`, which the Stage 6 form can show next to the input
    that caused it.
    """
    fields: list[dict[str, Any]] = []
    for error in exc.errors():
        location = [str(part) for part in error.get("loc", []) if part != "body"]
        fields.append(
            {
                "field": ".".join(location) or "(request body)",
                "message": error.get("msg", "invalid value"),
                "type": error.get("type", "validation_error"),
            }
        )

    log_warning(logger, "request_rejected", field_count=len(fields), fields=fields)

    return JSONResponse(
        # Renamed in Starlette: 422's official name in the HTTP spec is now
        # "Unprocessable Content". Same number, so nothing a client sees
        # changes.
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content=ErrorResponse(
            error="validation_error",
            detail=(
                f"{len(fields)} field(s) failed validation. "
                "See `fields` for specifics."
            ),
            fields=fields,
        ).model_dump(),
    )


@app.exception_handler(ModelNotLoadedError)
async def handle_model_not_loaded(
    request: Request, exc: ModelNotLoadedError
) -> JSONResponse:
    log_error(logger, "model_not_loaded")
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=ErrorResponse(error="model_not_loaded", detail=str(exc)).model_dump(),
    )


@app.exception_handler(MonitoringDataUnavailableError)
async def handle_monitoring_unavailable(
    request: Request, exc: MonitoringDataUnavailableError
) -> JSONResponse:
    """503, not 404: the resource is expected to exist, it just has not been
    generated yet. The response names the command that produces it."""
    log_warning(logger, "monitoring_output_unavailable", output=exc.name)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=ErrorResponse(
            error="monitoring_data_unavailable",
            detail=str(exc),
            fields=[{"output": exc.name, "generator": exc.generator}],
        ).model_dump(),
    )


@app.exception_handler(RowLevelDataError)
async def handle_row_level_data(
    request: Request, exc: RowLevelDataError
) -> JSONResponse:
    """A committed monitoring file contains identifiers. Refuse to serve it."""
    log_error(logger, "row_level_data_blocked", detail=str(exc))
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="row_level_data_blocked", detail=str(exc)
        ).model_dump(),
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    """Liveness, plus enough detail to diagnose a bad deployment.

    Reports whether the model loaded and which monitoring outputs exist, so
    a 200 that is nonetheless broken is visible rather than reassuring.
    """
    described = model_service.describe()
    return HealthResponse(
        status="ok" if model_service.is_loaded else "degraded",
        model_loaded=bool(described.get("model_loaded", False)),
        model_trained_at=described.get("model_trained_at"),  # type: ignore[arg-type]
        threshold=described.get("threshold"),  # type: ignore[arg-type]
        n_features=described.get("n_features"),  # type: ignore[arg-type]
        monitoring_outputs_available=monitoring_store.availability(),
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["prediction"],
    responses={
        422: {"model": ErrorResponse, "description": "A field failed validation."},
        503: {"model": ErrorResponse, "description": "No model artifact loaded."},
    },
)
def predict(request: PredictRequest) -> PredictResponse:
    """Score one order at purchase time and explain the result.

    Logs the features and the prediction, never an identifier - the request
    schema has no identifier field to log, and the log formatter redacts one
    anyway if it ever appears.
    """
    response = model_service.score(request)

    log_event(
        logger,
        "prediction",
        features=request.to_feature_row(),
        late_probability=response.late_probability,
        flagged=response.flagged,
        threshold=response.threshold,
        top_reason=response.top_reasons[0].feature if response.top_reasons else None,
    )
    return response


@app.get("/model/metrics", tags=["monitoring"])
def model_metrics() -> Any:
    """Training and evaluation metrics, exactly as committed by Stage 3.

    Includes the bootstrap intervals, the calibration tables, the cost-ratio
    sensitivity curve and `beats_trivial_strategy`, which is currently
    `false` on the test window. Served unedited rather than summarised: the
    unflattering fields are part of the result.
    """
    return monitoring_store.load("model_metrics")


@app.get("/monitoring/drift", tags=["monitoring"])
def monitoring_drift() -> Any:
    """PSI and KS drift per feature and for the score distribution, by month.

    Produced by Stage 5. Until then this returns 503 naming the generator.
    """
    return monitoring_store.load("drift")


@app.get("/monitoring/performance", tags=["monitoring"])
def monitoring_performance() -> Any:
    """Rolling PR-AUC once labels would have arrived, plus alert flags.

    Produced by Stage 5. Until then this returns 503 naming the generator.
    """
    return monitoring_store.load("performance")


@app.get("/monitoring/outputs", tags=["monitoring"])
def monitoring_outputs() -> dict[str, Any]:
    """What this API can serve, and whether each file exists yet.

    A small discovery endpoint so the dashboard can show "drift not yet
    generated" as a designed state rather than probing an endpoint and
    interpreting a 503.
    """
    return {
        name: {
            "available": monitoring_store.is_available(name),
            "description": spec.description,
            "generator": spec.generator,
        }
        for name, spec in OUTPUTS.items()
    }
