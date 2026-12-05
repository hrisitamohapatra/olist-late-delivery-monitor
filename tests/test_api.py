"""Tests for the API, including the failure cases.

The failure cases get as much attention as the happy path, because an API
that scores correctly and reports a bad request as a 500 is still broken from
the caller's point of view - and the Stage 6 form depends on being told which
field was wrong.

These tests use the committed model artifact when it exists and skip only the
handful that genuinely cannot run without it. Everything else - validation,
error envelopes, CORS, the monitoring endpoints - runs anywhere.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.model_service import ARTIFACT_PATH, ModelService
from app.monitoring_store import MonitoringStore

ARTIFACT_EXISTS = ARTIFACT_PATH.is_file()
needs_model = pytest.mark.skipif(
    not ARTIFACT_EXISTS,
    reason="no committed model artifact; run `python -m src.train`",
)


VALID_ORDER: dict[str, Any] = {
    "customer_zip_prefix": 22790,
    "customer_state": "RJ",
    "seller_zip_prefix": 14940,
    "seller_state": "SP",
    "distance_km": 357.0,
    "product_category": "bed_bath_table",
    "product_weight_g": 1800.0,
    "product_length_cm": 40.0,
    "product_height_cm": 20.0,
    "product_width_cm": 30.0,
    "n_items": 2,
    "n_sellers": 1,
    "price_total": 149.9,
    "freight_total": 27.5,
    "purchase_timestamp": "2018-06-14T15:30:00",
    "estimated_delivery_date": "2018-07-05T00:00:00",
    "shipping_limit_date": "2018-06-20T15:30:00",
    "seller_past_order_count": 85,
    "seller_past_late_rate": 0.07,
}


@pytest.fixture
def client() -> TestClient:
    """A client with the real app and whatever artifact is on disk."""
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def client_without_monitoring_outputs(tmp_path, monkeypatch) -> TestClient:
    """A client whose monitoring outputs directory is empty.

    Points the store at an empty temporary directory rather than relying on
    the repo not having been generated yet. The first version of these tests
    asserted that drift.json did not exist, which was true when Stage 4 was
    written and false the moment Stage 5 ran: a test of the calendar, not of
    the code. The 503 path is a permanent behaviour and deserves a test that
    holds whatever is on disk.
    """
    from app import main

    monkeypatch.setattr(main, "monitoring_store", MonitoringStore(outputs_dir=tmp_path))
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def client_without_model(monkeypatch) -> TestClient:
    """A client whose model failed to load, to test the degraded path."""
    from app import main

    monkeypatch.setattr(
        ModelService, "load", classmethod(lambda cls, **kwargs: cls(artifact=None))
    )
    with TestClient(main.app) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------


class TestHealth:
    def test_health_returns_200(self, client: TestClient) -> None:
        assert client.get("/health").status_code == 200

    def test_health_reports_which_monitoring_outputs_exist(
        self, client: TestClient
    ) -> None:
        """Stage 5 has not run, so drift and performance are absent.

        Reporting that is the point: a 200 that is nonetheless incomplete
        should be visible rather than reassuring.
        """
        body = client.get("/health").json()

        assert set(body["monitoring_outputs_available"]) == {
            "model_metrics",
            "drift",
            "performance",
        }
        assert body["monitoring_outputs_available"]["model_metrics"] is True

    @needs_model
    def test_health_is_ok_and_describes_the_model(self, client: TestClient) -> None:
        body = client.get("/health").json()

        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["n_features"] == 23
        assert 0.0 < body["threshold"] < 1.0
        assert body["model_trained_at"]

    def test_health_reports_degraded_without_a_model(
        self, client_without_model: TestClient
    ) -> None:
        """A missing artifact must not stop the API from starting.

        An API that refuses to boot tells an operator nothing; one that boots
        and says "model_loaded: false" says exactly what is wrong.
        """
        body = client_without_model.get("/health").json()

        assert body["status"] == "degraded"
        assert body["model_loaded"] is False


# ---------------------------------------------------------------------------
# /predict - the happy path
# ---------------------------------------------------------------------------


@needs_model
class TestPredictSucceeds:
    def test_a_valid_order_is_scored(self, client: TestClient) -> None:
        response = client.post("/predict", json=VALID_ORDER)

        assert response.status_code == 200
        body = response.json()
        assert 0.0 <= body["late_probability"] <= 1.0
        assert isinstance(body["flagged"], bool)

    def test_the_flag_matches_the_threshold(self, client: TestClient) -> None:
        """The API must not invent its own cut-off."""
        body = client.post("/predict", json=VALID_ORDER).json()
        assert body["flagged"] == (body["late_probability"] >= body["threshold"])

    def test_top_reasons_are_returned_largest_first(self, client: TestClient) -> None:
        body = client.post("/predict", json=VALID_ORDER).json()
        reasons = body["top_reasons"]

        assert len(reasons) == 5
        magnitudes = [abs(reason["contribution"]) for reason in reasons]
        assert magnitudes == sorted(magnitudes, reverse=True)

    def test_reasons_name_a_real_feature_and_a_direction(
        self, client: TestClient
    ) -> None:
        body = client.post("/predict", json=VALID_ORDER).json()

        for reason in body["top_reasons"]:
            assert reason["direction"] in {"increases risk", "reduces risk"}
            assert reason["feature"]
            assert ("increases" in reason["direction"]) == (
                reason["contribution"] > 0
            )

    def test_every_prediction_carries_its_caveats(self, client: TestClient) -> None:
        """The honesty travels with the number, not only in the README.

        A caller who reads nothing but this JSON should still learn that the
        threshold rests on invented costs.
        """
        body = client.post("/predict", json=VALID_ORDER).json()

        assert len(body["caveats"]) >= 3
        joined = " ".join(body["caveats"]).lower()
        assert "placeholder" in joined
        assert "non-commercial" in joined

    def test_optional_fields_may_be_omitted(self, client: TestClient) -> None:
        """Distance and seller history need data the API does not hold.

        The model saw missing values for both during training, so omitting
        them must give a score rather than an error.
        """
        order = {
            key: value
            for key, value in VALID_ORDER.items()
            if key
            not in {
                "distance_km",
                "seller_past_order_count",
                "seller_past_late_rate",
                "shipping_limit_date",
                "product_category",
            }
        }
        response = client.post("/predict", json=order)

        assert response.status_code == 200
        assert 0.0 <= response.json()["late_probability"] <= 1.0

    def test_a_generous_promise_scores_lower_than_a_tight_one(
        self, client: TestClient
    ) -> None:
        """A behavioural check, not just a schema check.

        `promised_days` is the strongest feature and lateness is defined
        relative to the promise, so a 60-day promise must be safer than a
        3-day one. If this inverted, something fundamental is wired
        backwards and no amount of 200 responses would reveal it.
        """
        tight = dict(VALID_ORDER, estimated_delivery_date="2018-06-17T00:00:00")
        generous = dict(VALID_ORDER, estimated_delivery_date="2018-08-13T00:00:00")

        tight_score = client.post("/predict", json=tight).json()["late_probability"]
        generous_score = client.post("/predict", json=generous).json()[
            "late_probability"
        ]

        assert generous_score < tight_score

    def test_an_unseen_state_or_category_does_not_crash(
        self, client: TestClient
    ) -> None:
        order = dict(VALID_ORDER, customer_state="ZZ", product_category="moon_rocks")
        assert client.post("/predict", json=order).status_code == 200

    def test_identical_requests_give_identical_answers(
        self, client: TestClient
    ) -> None:
        """The artifact is loaded once, so scoring is deterministic."""
        first = client.post("/predict", json=VALID_ORDER).json()
        second = client.post("/predict", json=VALID_ORDER).json()
        assert first["late_probability"] == second["late_probability"]


# ---------------------------------------------------------------------------
# /predict - the failure cases
# ---------------------------------------------------------------------------


class TestPredictRejectsBadInput:
    def test_an_empty_body_is_422_not_500(self, client: TestClient) -> None:
        response = client.post("/predict", json={})

        assert response.status_code == 422
        assert response.json()["error"] == "validation_error"

    def test_the_error_names_every_missing_field(self, client: TestClient) -> None:
        """The Stage 6 form shows these messages beside the inputs."""
        response = client.post("/predict", json={})
        fields = response.json()["fields"]

        named = {entry["field"] for entry in fields}
        assert "customer_zip_prefix" in named
        assert "purchase_timestamp" in named
        assert all(entry["message"] for entry in fields)

    def test_a_missing_single_field_is_reported_by_name(
        self, client: TestClient
    ) -> None:
        order = dict(VALID_ORDER)
        del order["price_total"]

        response = client.post("/predict", json=order)

        assert response.status_code == 422
        assert any(e["field"] == "price_total" for e in response.json()["fields"])

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("customer_zip_prefix", 999),       # below the Brazilian range
            ("customer_zip_prefix", 100000),    # above it
            ("customer_state", "SAO"),          # three letters
            ("customer_state", "5P"),           # not alphabetic
            ("n_items", 0),                     # an order has at least one item
            ("n_items", -3),
            ("price_total", -1.0),
            ("freight_total", -0.01),
            ("product_weight_g", -5.0),
            ("product_length_cm", 0.0),         # a box has positive dimensions
            ("distance_km", -10.0),
            ("distance_km", 50_000.0),          # larger than the planet
            ("seller_past_late_rate", 1.5),     # not a probability
            ("seller_past_late_rate", -0.1),
            ("seller_past_order_count", -1),
        ],
    )
    def test_out_of_range_values_are_rejected(
        self, client: TestClient, field: str, value: Any
    ) -> None:
        response = client.post("/predict", json=dict(VALID_ORDER, **{field: value}))

        assert response.status_code == 422
        assert any(entry["field"] == field for entry in response.json()["fields"])

    def test_a_promise_before_the_purchase_is_rejected(
        self, client: TestClient
    ) -> None:
        """promised_days would be negative, which no real order has."""
        order = dict(
            VALID_ORDER,
            purchase_timestamp="2018-07-05T00:00:00",
            estimated_delivery_date="2018-06-14T15:30:00",
        )
        response = client.post("/predict", json=order)

        assert response.status_code == 422
        assert "after purchase_timestamp" in json.dumps(response.json())

    def test_a_promise_equal_to_the_purchase_is_rejected(
        self, client: TestClient
    ) -> None:
        order = dict(
            VALID_ORDER,
            purchase_timestamp="2018-06-14T15:30:00",
            estimated_delivery_date="2018-06-14T15:30:00",
        )
        assert client.post("/predict", json=order).status_code == 422

    def test_more_sellers_than_items_is_rejected(self, client: TestClient) -> None:
        order = dict(VALID_ORDER, n_items=1, n_sellers=3)
        response = client.post("/predict", json=order)

        assert response.status_code == 422
        assert "cannot exceed n_items" in json.dumps(response.json())

    def test_a_late_rate_with_zero_history_is_rejected(
        self, client: TestClient
    ) -> None:
        """Mirrors training: no history means count 0 and rate null.

        Accepting count 0 with a rate would feed the model a combination that
        cannot occur in its training data.
        """
        order = dict(VALID_ORDER, seller_past_order_count=0, seller_past_late_rate=0.5)
        response = client.post("/predict", json=order)

        assert response.status_code == 422
        assert "undefined" in json.dumps(response.json())

    def test_a_late_rate_without_a_count_is_rejected(
        self, client: TestClient
    ) -> None:
        order = dict(VALID_ORDER, seller_past_late_rate=0.2)
        del order["seller_past_order_count"]
        assert client.post("/predict", json=order).status_code == 422

    def test_an_unknown_field_is_rejected_rather_than_ignored(
        self, client: TestClient
    ) -> None:
        """`extra="forbid"` catches a typo instead of silently dropping it.

        Also the guard that keeps an identifier out: a caller sending
        `order_id` is told no.
        """
        order = dict(VALID_ORDER, order_id="abc123", custmer_state="SP")
        response = client.post("/predict", json=order)

        assert response.status_code == 422
        named = {entry["field"] for entry in response.json()["fields"]}
        assert "order_id" in named

    def test_a_malformed_timestamp_is_rejected(self, client: TestClient) -> None:
        order = dict(VALID_ORDER, purchase_timestamp="the 14th of June")
        assert client.post("/predict", json=order).status_code == 422

    def test_a_string_where_a_number_belongs_is_rejected(
        self, client: TestClient
    ) -> None:
        order = dict(VALID_ORDER, price_total="one hundred reais")
        assert client.post("/predict", json=order).status_code == 422

    def test_predict_without_a_model_is_503(
        self, client_without_model: TestClient
    ) -> None:
        """Not a 500: the service is fine, the model is absent."""
        response = client_without_model.post("/predict", json=VALID_ORDER)

        assert response.status_code == 503
        body = response.json()
        assert body["error"] == "model_not_loaded"
        assert "src.train" in body["detail"]

    def test_a_get_on_predict_is_405(self, client: TestClient) -> None:
        assert client.get("/predict").status_code == 405


# ---------------------------------------------------------------------------
# Monitoring endpoints
# ---------------------------------------------------------------------------


class TestModelMetrics:
    def test_metrics_are_served(self, client: TestClient) -> None:
        response = client.get("/model/metrics")

        assert response.status_code == 200
        body = response.json()
        assert body["primary_metric"] == "pr_auc"

    def test_metrics_include_intervals_not_bare_numbers(
        self, client: TestClient
    ) -> None:
        body = client.get("/model/metrics").json()

        assert "ci_low" in body["test"]["pr_auc"]
        assert "ci_high" in body["test"]["pr_auc"]

    def test_metrics_admit_the_costs_are_placeholders(
        self, client: TestClient
    ) -> None:
        body = client.get("/model/metrics").json()
        assert body["costs"]["are_placeholders"] is True

    def test_the_unflattering_fields_are_served_too(
        self, client: TestClient
    ) -> None:
        """`beats_trivial_strategy` is false on the test window.

        Served unedited rather than summarised: that field is part of the
        result, and a dashboard that hid it would be misleading.
        """
        body = client.get("/model/metrics").json()
        assert body["test"]["beats_trivial_strategy"] is False
        assert body["test"]["cost_vs_best_trivial"] > 0

    def test_metrics_contain_no_identifier_keys(self, client: TestClient) -> None:
        text = json.dumps(client.get("/model/metrics").json())
        for identifier in ("order_id", "customer_id", "seller_id"):
            assert f'"{identifier}"' not in text


class TestUngeneratedOutputs:
    def test_an_ungenerated_output_is_503_naming_its_generator(
        self, client_without_monitoring_outputs: TestClient
    ) -> None:
        """A known state, answered clearly - not a 500, and not an empty
        object pretending there is no drift."""
        response = client_without_monitoring_outputs.get("/monitoring/drift")

        assert response.status_code == 503
        body = response.json()
        assert body["error"] == "monitoring_data_unavailable"
        assert "monitoring.replay" in body["detail"]

    def test_performance_is_503_when_not_generated(
        self, client_without_monitoring_outputs: TestClient
    ) -> None:
        response = client_without_monitoring_outputs.get("/monitoring/performance")
        assert response.status_code == 503

    def test_the_outputs_endpoint_reports_everything_missing(
        self, client_without_monitoring_outputs: TestClient
    ) -> None:
        """So the dashboard can show "not yet generated" as a designed state
        rather than probing an endpoint and interpreting a 503."""
        body = client_without_monitoring_outputs.get("/monitoring/outputs").json()

        assert all(entry["available"] is False for entry in body.values())
        assert body["drift"]["generator"]
        assert body["performance"]["description"]

    def test_the_outputs_endpoint_agrees_with_the_disk(
        self, client: TestClient
    ) -> None:
        """Availability is read from the filesystem, not from a cached guess."""
        from app.monitoring_store import OUTPUTS
        from src.config import MONITORING_OUTPUTS

        body = client.get("/monitoring/outputs").json()
        for name, spec in OUTPUTS.items():
            on_disk = (MONITORING_OUTPUTS / spec.filename).is_file()
            assert body[name]["available"] is on_disk


class TestRoutingAndCors:
    def test_an_unknown_path_is_404(self, client: TestClient) -> None:
        assert client.get("/monitoring/nonsense").status_code == 404

    def test_the_vite_dev_server_origin_is_allowed(self, client: TestClient) -> None:
        response = client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )

        assert response.status_code == 200
        assert (
            response.headers["access-control-allow-origin"]
            == "http://localhost:5173"
        )

    def test_another_origin_is_not_allowed(self, client: TestClient) -> None:
        """CORS is restricted to one origin, so a different site cannot call
        this API from a browser."""
        response = client.options(
            "/predict",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )

        assert "access-control-allow-origin" not in response.headers

    def test_credentials_are_not_allowed(self, client: TestClient) -> None:
        response = client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert "access-control-allow-credentials" not in response.headers

    def test_openapi_schema_is_generated(self, client: TestClient) -> None:
        body = client.get("/openapi.json").json()
        assert "/predict" in body["paths"]
        assert "/monitoring/drift" in body["paths"]


# ---------------------------------------------------------------------------
# The fixture CI posts at the running container
# ---------------------------------------------------------------------------


CI_FIXTURE_PATH = Path(__file__).resolve().parents[1] / ".github" / "fixtures" / "example_order.json"


class TestCiFixture:
    """The order CI sends to the container must stay valid.

    This file lives under `.github/`, far from the schema it has to satisfy.
    Without these tests a change to `PredictRequest` would leave it quietly
    broken until a push, and the failure would appear in a container job
    rather than next to the change that caused it.
    """

    def test_the_fixture_exists_and_is_json(self) -> None:
        assert CI_FIXTURE_PATH.is_file(), f"missing: {CI_FIXTURE_PATH}"
        json.loads(CI_FIXTURE_PATH.read_text(encoding="utf-8"))

    def test_the_fixture_matches_the_documented_example(self) -> None:
        """Four copies of this order exist - the OpenAPI example, the
        dashboard's pre-filled form, VALID_ORDER above and this fixture.
        Tying the fixture to the schema's own example keeps the two that
        Python can see from drifting apart."""
        from app.schemas import PredictRequest

        example = PredictRequest.model_config["json_schema_extra"]["examples"][0]
        fixture = json.loads(CI_FIXTURE_PATH.read_text(encoding="utf-8"))

        assert fixture == example

    @needs_model
    def test_the_api_accepts_the_fixture(self, client: TestClient) -> None:
        fixture = json.loads(CI_FIXTURE_PATH.read_text(encoding="utf-8"))

        response = client.post("/predict", json=fixture)

        assert response.status_code == 200, response.text
        assert 0.0 <= response.json()["late_probability"] <= 1.0

    def test_the_fixture_carries_no_identifier(self) -> None:
        """A synthetic order, as the licence requires of every CI fixture.
        There is no field here that could hold an Olist identifier, and the
        request schema forbids extra fields, so one could not be added by
        accident."""
        fixture = json.loads(CI_FIXTURE_PATH.read_text(encoding="utf-8"))

        for key in fixture:
            assert not key.endswith("_id"), key
            assert "order_id" not in key
            assert "customer_id" not in key
            assert "seller_id" not in key
