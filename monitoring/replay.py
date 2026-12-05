"""Stage 5: replay the months after training as if they were arriving live.

Run it with:

    .venv\\Scripts\\python.exe -m monitoring.replay

What it does, in order:

  1. rebuild the features and load the shipped artifact;
  2. take the **training window** as the reference distribution;
  3. cut everything after the training cut-off into calendar-month batches;
  4. score every batch with the frozen model - no refitting anywhere;
  5. measure feature and score drift for each batch against the reference;
  6. measure performance twice per batch (complete, and as-of with the label
     delay applied);
  7. evaluate the retrain and recalibration rules against each batch;
  8. build one **deliberately shifted synthetic batch** and check the drift
     detector actually fires on it;
  9. write `monitoring/outputs/drift.json` and `performance.json`, aggregate
     only, after asserting no identifier reaches them.

### What this replay is and is not

It is a **simulation of monitoring**, not a second evaluation of the model.
The replay window deliberately overlaps the validation and test windows: a
model trained to March 2018 really would have faced April onwards, and the
point is to see what a monitor would have reported month by month. The one
clean held-out number in this project remains the Stage 3 test metric, scored
once. Nothing here is a new claim about model quality.

### One limitation, stated up front

The target is defined only for delivered orders (Stage 2), so orders that were
never delivered are absent from this replay entirely. A real monitor would see
them sitting unresolved and would have to decide what to do about an order
that is 60 days old with no delivery date. This replay cannot represent that,
and `label_coverage_pct` here therefore means "of the orders that eventually
delivered, how many had delivered by the cut-off" - a slightly kinder question
than production would ask.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.monitoring_store import assert_aggregate_only
from monitoring.drift import (
    EXPECTED_BY_CONSTRUCTION,
    KS_ALPHA,
    PSI_MAJOR,
    PSI_MODERATE,
    drift_summary,
    frame_drift,
    score_drift,
)
from monitoring.performance import (
    DEFAULT_LABEL_LAG_DAYS,
    Batch,
    label_timing_summary,
    monthly_batches,
    performance_summary,
    rolling_performance,
)
from monitoring.triggers import (
    MIN_LABEL_COVERAGE_TO_ACT,
    TOP_FEATURE_COUNT,
    decide,
    evaluate_triggers,
    rules_as_dicts,
)
from src.config import DATA_RAW, MODELS_DIR, MONITORING_OUTPUTS, RANDOM_SEED, SPLIT
from src.model import ModelArtifact, load_artifact
from src.train import METRICS_PATH, prepare

ARTIFACT_PATH: Path = MODELS_DIR / "late_delivery_model.joblib"
DRIFT_PATH: Path = MONITORING_OUTPUTS / "drift.json"
PERFORMANCE_PATH: Path = MONITORING_OUTPUTS / "performance.json"

CALIBRATION_PREVALENCE_PCT: float = 9.1
"""The late rate of the pooled out-of-fold calibration set from Stage 3.

Hard-coded rather than recomputed because it describes the **shipped
calibrator**, which is frozen inside the artifact. Recomputing it from current
data would quietly change what the prevalence-shift rule compares against,
which is the one thing that must not move."""

TRAINING_MEAN_LIFT: float = 1.956
"""Mean lift across the five rolling-origin folds, from Stage 3."""


# ---------------------------------------------------------------------------
# The deliberately shifted batch
# ---------------------------------------------------------------------------

SHIFT_DESCRIPTION: dict[str, str] = {
    "distance_km": "multiplied by 3 - as if sellers moved far from customers",
    "promised_days": "reduced by 5 days - as if the promise got more aggressive",
    "freight_total": "multiplied by 1.5",
    "product_weight_g": "multiplied by 2.5 - as if the product mix got heavier",
    "customer_state": (
        "60% of rows reassigned to the rarest state in the reference window"
    ),
}
"""Exactly what the synthetic shift does, published with the results.

A drift detector that is never shown to fire is an untested alarm. This batch
exists so the committed output contains a case where the detector *does* fire,
with the cause stated, so a reader can check the alarm works rather than
taking the quiet months as evidence that it would.

The shifts are chosen to be individually plausible and collectively obvious:
each is the kind of change a real supply chain could produce, and together
they are far beyond anything in the data."""


def shift_batch(
    X: pd.DataFrame, reference: pd.DataFrame, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Return a copy of `X` with documented, deliberate distribution shifts.

    Synthetic by construction and labelled as such everywhere it appears. It
    carries no target, because an invented outcome would be a fabricated
    result - so only the label-free rules can be evaluated on it, which is
    itself worth seeing in the output.
    """
    shifted = X.copy()
    rng = np.random.default_rng(seed)

    if "distance_km" in shifted:
        shifted["distance_km"] = shifted["distance_km"] * 3.0
    if "promised_days" in shifted:
        shifted["promised_days"] = shifted["promised_days"] - 5.0
    if "freight_total" in shifted:
        shifted["freight_total"] = shifted["freight_total"] * 1.5
    if "product_weight_g" in shifted:
        shifted["product_weight_g"] = shifted["product_weight_g"] * 2.5

    if "customer_state" in shifted and len(reference):
        counts = reference["customer_state"].astype("string").value_counts()
        if len(counts):
            rarest = str(counts.index[-1])
            chosen = rng.random(len(shifted)) < 0.60
            column = shifted["customer_state"]
            if isinstance(column.dtype, pd.CategoricalDtype):
                if rarest not in set(column.cat.categories):
                    column = column.cat.add_categories([rarest])
                shifted["customer_state"] = column.where(~chosen, other=rarest)
            else:
                shifted.loc[chosen, "customer_state"] = rarest

    return shifted


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


@dataclass
class ReplayResult:
    """Everything the replay produced, before it is written to disk."""

    drift_payload: dict[str, Any]
    performance_payload: dict[str, Any]
    batch_labels: list[str]


def _jsonable(value: Any) -> Any:
    """Make numpy and pandas scalars JSON-serialisable, recursively."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NaT:
        return None
    return value


def top_features(limit: int = TOP_FEATURE_COUNT) -> list[str]:
    """The highest-SHAP features, read from the committed Stage 3 metrics.

    Read from the file rather than recomputed so the monitor watches the
    features the *shipped* model relies on, and so this script does not need
    SHAP as a runtime dependency.
    """
    if not METRICS_PATH.is_file():
        return []
    payload = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    rows = payload.get("shap_importance", [])
    return [str(row["feature"]) for row in rows[:limit]]


def run_replay(
    raw_dir: Path = DATA_RAW,
    artifact_path: Path = ARTIFACT_PATH,
    label_lag_days: int = DEFAULT_LABEL_LAG_DAYS,
) -> ReplayResult:
    """Build both monitoring payloads. Writes nothing; `main` does that."""
    if not SPLIT.is_configured():
        raise ValueError("split cutoffs are not configured; see src/config.py")

    artifact: ModelArtifact = load_artifact(artifact_path)

    X, y, meta = prepare(raw_dir)
    purchase = pd.to_datetime(meta["order_purchase_timestamp"])

    train_end = pd.Timestamp(str(SPLIT.train_end))
    replay_end = pd.Timestamp(str(SPLIT.replay_end))

    is_reference = purchase < train_end
    is_replay = (purchase >= train_end) & (purchase < replay_end)

    X_reference = X.loc[is_reference]
    X_replay = X.loc[is_replay]
    if X_replay.empty:
        raise ValueError(
            f"no orders purchased between {train_end.date()} and "
            f"{replay_end.date()}; nothing to replay"
        )

    # Score once, with the frozen artifact. Nothing is refitted in this file.
    reference_scores = pd.Series(
        artifact.predict_proba(X_reference), index=X_reference.index
    )
    replay_scores = pd.Series(artifact.predict_proba(X_replay), index=X_replay.index)

    batches = monthly_batches(train_end, replay_end)
    watched = top_features()

    # ---------------- drift, batch by batch ------------------------------
    drift_batches: list[dict[str, Any]] = []
    for batch in batches:
        mask = batch.mask(purchase.loc[X_replay.index])
        batch_X = X_replay.loc[mask]
        batch_scores = replay_scores.loc[mask]

        if batch_X.empty:
            drift_batches.append(
                {
                    "batch": batch.label,
                    "orders": 0,
                    "status": "no orders in this batch",
                }
            )
            continue

        table = frame_drift(X_reference, batch_X)
        drift_batches.append(
            {
                "batch": batch.label,
                "orders": int(len(batch_X)),
                "status": "measured",
                "summary": drift_summary(table),
                "score_drift": score_drift(
                    reference_scores.to_numpy(), batch_scores.to_numpy()
                ),
                "features": json.loads(table.to_json(orient="records")),
            }
        )

    # ---------------- the shifted synthetic batch -------------------------
    last_real = next(
        (
            entry
            for entry in reversed(drift_batches)
            if entry.get("status") == "measured"
        ),
        None,
    )
    shifted_entry: dict[str, Any] = {"status": "not built"}
    if last_real is not None:
        source_mask = Batch(
            label=str(last_real["batch"]),
            start=pd.Timestamp(f"{last_real['batch']}-01"),
            end=(pd.Timestamp(f"{last_real['batch']}-01") + pd.offsets.MonthBegin(1)),
        ).mask(purchase.loc[X_replay.index])
        source_X = X_replay.loc[source_mask]

        shifted_X = shift_batch(source_X, X_reference)
        shifted_scores = artifact.predict_proba(shifted_X)
        shifted_table = frame_drift(X_reference, shifted_X)
        shifted_summary = drift_summary(shifted_table)
        shifted_score_drift = score_drift(
            reference_scores.to_numpy(), np.asarray(shifted_scores)
        )

        shifted_triggers = evaluate_triggers(
            score_drift=shifted_score_drift,
            feature_drift_table=shifted_table,
            top_features=watched,
            metrics=None,
            label_coverage_pct=None,
            calibration_prevalence_pct=CALIBRATION_PREVALENCE_PCT,
            training_mean_lift=TRAINING_MEAN_LIFT,
        )

        shifted_entry = {
            "status": "measured",
            "synthetic": True,
            "built_from_batch": last_real["batch"],
            "orders": int(len(shifted_X)),
            "what_was_changed": SHIFT_DESCRIPTION,
            "why_it_exists": (
                "A drift detector that is never shown to fire is an untested "
                "alarm. No target is invented for this batch, so only the "
                "label-free rules can be evaluated on it."
            ),
            "summary": shifted_summary,
            "score_drift": shifted_score_drift,
            "detector_fired": bool(shifted_summary["major"] > 0),
            "triggers": [result.as_dict() for result in shifted_triggers],
            "decision": decide(shifted_triggers),
            "features": json.loads(shifted_table.to_json(orient="records")),
        }

    drift_payload: dict[str, Any] = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "what_this_is": (
            "Feature and score drift for each month after the training "
            "cut-off, measured against the training window with the frozen "
            "model. A monitoring simulation, not a re-evaluation of the model."
        ),
        "reference_window": {
            "rule": f"purchase < {train_end.date()} (the training window)",
            "orders": int(len(X_reference)),
            "features": int(X_reference.shape[1]),
        },
        "replay_window": {
            "start": train_end.date().isoformat(),
            "end": replay_end.date().isoformat(),
            "orders": int(len(X_replay)),
            "batching": "calendar month of purchase date",
        },
        "method": {
            "psi_bins": 10,
            "psi_bands": {
                "stable": f"< {PSI_MODERATE}",
                "moderate": f"{PSI_MODERATE} to {PSI_MAJOR}",
                "major": f">= {PSI_MAJOR}",
            },
            "psi_band_provenance": (
                "Conventional credit-scoring cut-offs. Borrowed, not derived "
                "from this dataset - see monitoring/drift.py."
            ),
            "ks_alpha": KS_ALPHA,
            "nulls": "counted as their own bin, so a missing-rate change shows up",
            "watched_features": watched,
            "excluded_from_summary_by_construction": sorted(EXPECTED_BY_CONSTRUCTION),
            "why_excluded": (
                "purchase_month is a function of the batch's own date: each "
                "monthly batch puts all its mass in one bin of a reference "
                "spanning fifteen months, which produced PSI values of 12-14 "
                "in every batch including the quiet ones. Still measured and "
                "published per feature, but set aside in the summary and the "
                "rules because it measures the calendar, not the world."
            ),
        },
        "batches": drift_batches,
        "shifted_synthetic_batch": shifted_entry,
    }

    # ---------------- performance, batch by batch ------------------------
    y_replay = y.loc[X_replay.index]
    meta_replay = meta.loc[X_replay.index]

    results = rolling_performance(
        batches,
        y_replay,
        replay_scores,
        meta_replay,
        threshold=artifact.threshold,
        label_lag_days=label_lag_days,
    )

    drift_by_label = {entry["batch"]: entry for entry in drift_batches}

    performance_batches: list[dict[str, Any]] = []
    for result in results:
        entry = result.as_dict()
        batch_drift = drift_by_label.get(result.label, {})
        table = None
        if batch_drift.get("status") == "measured":
            table = pd.DataFrame(batch_drift["features"])

        # Two trigger evaluations per batch, and the difference between them
        # is the whole point of tracking the label delay: "what we would have
        # concluded on duty" against "what was true in hindsight".
        on_duty = evaluate_triggers(
            score_drift=batch_drift.get("score_drift"),
            feature_drift_table=table,
            top_features=watched,
            metrics=result.as_of,
            label_coverage_pct=result.as_of.get("label_coverage_pct"),
            calibration_prevalence_pct=CALIBRATION_PREVALENCE_PCT,
            training_mean_lift=TRAINING_MEAN_LIFT,
        )
        hindsight = evaluate_triggers(
            score_drift=batch_drift.get("score_drift"),
            feature_drift_table=table,
            top_features=watched,
            metrics=result.complete,
            label_coverage_pct=None,
            calibration_prevalence_pct=CALIBRATION_PREVALENCE_PCT,
            training_mean_lift=TRAINING_MEAN_LIFT,
        )

        entry["triggers_on_duty"] = {
            "view": "as-of, with the label delay applied",
            "rules": [item.as_dict() for item in on_duty],
            "decision": decide(on_duty),
        }
        entry["triggers_in_hindsight"] = {
            "view": "complete, every label in",
            "rules": [item.as_dict() for item in hindsight],
            "decision": decide(hindsight),
        }
        performance_batches.append(entry)

    performance_payload: dict[str, Any] = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "what_this_is": (
            "Rolling performance of the frozen model over the months after "
            "training, reported twice per batch: once with every label (only "
            "possible in hindsight) and once with the labels that had arrived "
            "by a realistic cut-off (what a monitor would have seen)."
        ),
        "model": {
            "trained_at": artifact.metadata.get("trained_at"),
            "type": artifact.metadata.get("model_type"),
            "threshold": artifact.threshold,
            "threshold_costs_are_placeholders": artifact.metadata.get(
                "costs_are_placeholders", True
            ),
            "refitted_during_replay": False,
        },
        "label_delay": {
            "why_it_matters": (
                "An order's outcome is knowable only at delivery, so the most "
                "recent batches are the least labelled - and the labels that "
                "have arrived belong disproportionately to fast deliveries, "
                "which makes the recent past look better than it was. The "
                "size of that bias is reported per batch as "
                "prevalence_bias_pp."
            ),
            "lag_days_for_as_of_view": label_lag_days,
            "min_coverage_to_act_pct": MIN_LABEL_COVERAGE_TO_ACT,
            "limitation": (
                "The target exists only for delivered orders, so orders that "
                "never delivered are absent from this replay. Production "
                "would also have to handle those."
            ),
            "timing_over_replay_window": label_timing_summary(meta_replay),
        },
        "summary": performance_summary(results),
        "batches": performance_batches,
        "trigger_rules": {
            "how_to_read": (
                "Recalibrate and retrain are different answers to different "
                "failures. Stage 3 saw ranking hold while calibration broke; "
                "a single alarm would have sent us to the expensive fix."
            ),
            "calibration_set_prevalence_pct": CALIBRATION_PREVALENCE_PCT,
            "training_mean_lift": TRAINING_MEAN_LIFT,
            "rules": rules_as_dicts(),
        },
    }

    return ReplayResult(
        drift_payload=_jsonable(drift_payload),
        performance_payload=_jsonable(performance_payload),
        batch_labels=[batch.label for batch in batches],
    )


def write_outputs(result: ReplayResult) -> tuple[Path, Path]:
    """Write both JSON files, after checking neither holds an identifier.

    The check runs before the write, not after, so a payload that would breach
    the licence rules never reaches the disk and therefore never reaches a
    commit.
    """
    assert_aggregate_only("drift", result.drift_payload)
    assert_aggregate_only("performance", result.performance_payload)

    MONITORING_OUTPUTS.mkdir(parents=True, exist_ok=True)
    DRIFT_PATH.write_text(json.dumps(result.drift_payload, indent=2), encoding="utf-8")
    PERFORMANCE_PATH.write_text(
        json.dumps(result.performance_payload, indent=2), encoding="utf-8"
    )
    return DRIFT_PATH, PERFORMANCE_PATH


def _rule(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


def main() -> None:
    result = run_replay()

    drift = result.drift_payload
    performance = result.performance_payload

    _rule("REPLAY WINDOW")
    print(
        f"reference: {drift['reference_window']['orders']:,} orders "
        f"({drift['reference_window']['rule']})"
    )
    print(
        f"replay   : {drift['replay_window']['orders']:,} orders, "
        f"{drift['replay_window']['start']} to {drift['replay_window']['end']}"
    )
    print(f"watched features: {', '.join(drift['method']['watched_features'])}")

    _rule("DRIFT BY BATCH")
    rows = []
    for entry in drift["batches"]:
        if entry.get("status") != "measured":
            rows.append({"batch": entry["batch"], "orders": entry["orders"]})
            continue
        rows.append(
            {
                "batch": entry["batch"],
                "orders": entry["orders"],
                "max_psi": entry["summary"]["max_psi"],
                "worst_feature": entry["summary"]["worst_feature"],
                "major": entry["summary"]["major"],
                "moderate": entry["summary"]["moderate"],
                "score_psi": entry["score_drift"]["psi"],
                "mean_score": entry["score_drift"]["current_mean_score"],
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    _rule("PERFORMANCE BY BATCH - complete view (hindsight)")
    print(
        pd.DataFrame(
            [
                {
                    "batch": entry["batch"],
                    "orders": entry["complete"]["orders"],
                    "late": entry["complete"]["late_orders"],
                    "prev_%": entry["complete"]["prevalence_pct"],
                    "pred_%": entry["complete"]["mean_predicted_pct"],
                    "pr_auc": entry["complete"]["pr_auc"],
                    "lift": entry["complete"]["lift"],
                    "ece": entry["complete"]["ece"],
                    "cal_ratio": entry["complete"]["calibration_ratio"],
                    "flag_%": entry["complete"]["flag_rate_pct"],
                }
                for entry in performance["batches"]
            ]
        ).to_string(index=False)
    )

    _rule("PERFORMANCE BY BATCH - as-of view (what a monitor would have seen)")
    print(
        pd.DataFrame(
            [
                {
                    "batch": entry["batch"],
                    "as_of": entry["as_of"]["as_of_date"],
                    "coverage_%": entry["as_of"]["label_coverage_pct"],
                    "prev_%": entry["as_of"]["prevalence_pct"],
                    "bias_pp": entry["as_of"]["prevalence_bias_pp"],
                    "lift": entry["as_of"]["lift"],
                    "ece": entry["as_of"]["ece"],
                }
                for entry in performance["batches"]
            ]
        ).to_string(index=False)
    )

    _rule("DECISIONS")
    for entry in performance["batches"]:
        on_duty = entry["triggers_on_duty"]["decision"]
        hindsight = entry["triggers_in_hindsight"]["decision"]
        print(f"\n{entry['batch']}")
        print(f"  on duty   : {on_duty['action']:<12} {on_duty['reason']}")
        print(f"  hindsight : {hindsight['action']:<12} {hindsight['reason']}")

    _rule("DELIBERATELY SHIFTED SYNTHETIC BATCH")
    shifted = drift["shifted_synthetic_batch"]
    if shifted.get("status") == "measured":
        print(f"built from {shifted['built_from_batch']}, {shifted['orders']:,} orders")
        for feature, change in shifted["what_was_changed"].items():
            print(f"  {feature:<20} {change}")
        print(
            f"\ndetector fired: {shifted['detector_fired']}  "
            f"(major {shifted['summary']['major']}, "
            f"max PSI {shifted['summary']['max_psi']}, "
            f"score PSI {shifted['score_drift']['psi']})"
        )
        print(f"decision: {shifted['decision']['action']} - {shifted['decision']['reason']}")
    else:
        print(shifted.get("status"))

    _rule("LABEL DELAY OVER THE REPLAY WINDOW")
    print(json.dumps(performance["label_delay"]["timing_over_replay_window"], indent=2))

    drift_path, performance_path = write_outputs(result)
    _rule("WRITTEN")
    print(drift_path)
    print(performance_path)


if __name__ == "__main__":
    main()
