"""Read-only access to the precomputed aggregate JSON in monitoring/outputs/.

The monitoring endpoints serve files, not computations. Drift and rolling
performance are produced offline by Stage 5 and committed as small JSON; the
API's job is to hand them over. That keeps request latency flat, keeps heavy
pandas work out of the request path, and means the dashboard shows exactly
the numbers that were reviewed and committed.

Three things this module is careful about:

* **Stage 5 has not run yet.** `drift.json` and `performance.json` do not
  exist. A missing file is a *known state*, answered with a clear 503 saying
  which generator to run - not a 500, and not an empty object pretending
  there is no drift.
* **Files change on disk.** Results are cached, keyed on the file's
  modification time and size, so a regenerated file is picked up without a
  restart and an unchanged file is not re-parsed per request.
* **Nothing row-level may be served.** `assert_aggregate_only` refuses to
  serve a payload containing an identifier key. These endpoints feed a
  browser, so a leak here would be a leak to whoever opens the dashboard.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.logging_config import FORBIDDEN_LOG_KEYS
from src.config import MONITORING_OUTPUTS


class MonitoringDataUnavailableError(RuntimeError):
    """Raised when a requested output file has not been generated yet."""

    def __init__(self, name: str, path: Path, generator: str) -> None:
        self.name = name
        self.path = path
        self.generator = generator
        super().__init__(
            f"{name} is not available: {path.name} has not been generated. "
            f"Run `{generator}` to create it."
        )


class RowLevelDataError(RuntimeError):
    """Raised when a file that must be aggregate-only contains identifiers."""


@dataclass(frozen=True)
class OutputSpec:
    """One servable file: its filename and what produces it."""

    filename: str
    generator: str
    description: str


OUTPUTS: dict[str, OutputSpec] = {
    "model_metrics": OutputSpec(
        filename="model_metrics.json",
        generator="python -m src.train",
        description=(
            "Headline metrics with bootstrap intervals, calibration tables, "
            "the cost curve, cost-ratio sensitivity and SHAP importances."
        ),
    ),
    "drift": OutputSpec(
        filename="drift.json",
        generator="python -m monitoring.replay",
        description="PSI and KS per feature and for the score, by month.",
    ),
    "performance": OutputSpec(
        filename="performance.json",
        generator="python -m monitoring.replay",
        description=(
            "Rolling PR-AUC once labels would have arrived, plus alert flags."
        ),
    ),
}


def assert_aggregate_only(name: str, payload: Any) -> None:
    """Refuse to serve a payload containing a row-level identifier key.

    Walks the whole structure. The check is on *keys*, which is where an
    identifier would realistically appear if somebody wrote a per-order frame
    to JSON by accident - the failure mode being guarded against is
    `to_json(orient="records")` on a frame that still had `order_id` in it.

    Raising is the right response rather than filtering: a monitoring file
    that contains identifiers should not be quietly cleaned and served, it
    should be regenerated correctly.
    """
    def walk(node: Any, trail: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if str(key).lower() in FORBIDDEN_LOG_KEYS:
                    raise RowLevelDataError(
                        f"{name} contains the identifier key '{key}' at "
                        f"{trail or 'root'}. Files under monitoring/outputs/ "
                        "must be aggregate-only; regenerate it without "
                        "row-level columns."
                    )
                walk(value, f"{trail}.{key}" if trail else str(key))
        elif isinstance(node, list):
            for position, item in enumerate(node[:200]):
                walk(item, f"{trail}[{position}]")

    walk(payload, "")


class MonitoringStore:
    """Caches and serves the aggregate JSON outputs."""

    def __init__(self, outputs_dir: Path = MONITORING_OUTPUTS) -> None:
        self.outputs_dir = outputs_dir
        self._cache: dict[str, tuple[tuple[float, int], Any]] = {}

    def path_for(self, name: str) -> Path:
        if name not in OUTPUTS:
            raise KeyError(f"unknown output {name!r}; expected one of {sorted(OUTPUTS)}")
        return self.outputs_dir / OUTPUTS[name].filename

    def is_available(self, name: str) -> bool:
        return self.path_for(name).is_file()

    def availability(self) -> dict[str, bool]:
        """Which outputs exist, for the health endpoint."""
        return {name: self.is_available(name) for name in OUTPUTS}

    def load(self, name: str) -> Any:
        """Return the parsed JSON, from cache when the file is unchanged."""
        spec = OUTPUTS[name] if name in OUTPUTS else None
        if spec is None:
            raise KeyError(f"unknown output {name!r}")

        path = self.path_for(name)
        if not path.is_file():
            raise MonitoringDataUnavailableError(name, path, spec.generator)

        stat = path.stat()
        fingerprint = (stat.st_mtime, stat.st_size)

        cached = self._cache.get(name)
        if cached is not None and cached[0] == fingerprint:
            return cached[1]

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"{path.name} is not valid JSON ({error}); regenerate it with "
                f"`{spec.generator}`"
            ) from error

        assert_aggregate_only(name, payload)

        self._cache[name] = (fingerprint, payload)
        return payload

    def clear_cache(self) -> None:
        """Drop cached payloads. Used by tests, not by request handling."""
        self._cache.clear()
