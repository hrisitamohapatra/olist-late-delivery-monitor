"""When to recalibrate, when to retrain, and why those are different answers.

### The distinction this module is built around

Stage 3 produced a finding that is easy to state and easy to act on wrongly:
as the late rate fell from about 9% in the calibration period to 2.28% on
test, the model's **ranking held up** - lift over the no-skill floor stayed
above 2.5 - while its **calibration fell apart**, with expected calibration
error rising from 0.035 to 0.117. The model had not stopped knowing which
orders were risky. It had stopped knowing *how* risky.

Those two failures need different responses:

* **Ranking lost** means the relationships the model learned no longer hold.
  Only refitting on recent data can fix that. → **retrain**
* **Calibration lost, ranking intact** means the mapping from score to
  probability is stale, usually because the base rate moved. Refitting the
  whole model is not required and is the more expensive, riskier change;
  refitting the Platt calibrator on recent labelled data is enough.
  → **recalibrate**

A monitor with a single "model is bad" alarm would have sent us to retrain in
a situation where recalibrating was the correct and much cheaper fix. That is
why this file has two verdicts and not one.

### Where the numbers come from, and what they are not

Every bound below is a **judgement anchored on something observed in this
project**, and the anchor is named in each rule's `rationale`. None of them
was tuned, because tuning a trigger needs production history that does not
exist here; a bound tuned on the replay would simply be a bound fitted to
2018.

The numbers worth knowing while reading:

    rolling-origin fold lifts (training window)   1.618  1.823  1.824  2.221  2.296
    validation lift / test lift                   2.561 / 3.047
    validation ECE / test ECE                     0.0917 / 0.1173
    calibration-set prevalence                    ~9.1% late
    test prevalence                               2.28% late

Two consequences a reader should notice rather than be told. First, the
**retrain** floor of 1.40 sits below every lift this project has ever
measured, so it fires only on degradation worse than anything observed -
deliberately reluctant, because retraining is the expensive action. Second,
the **recalibration** bound of 0.05 ECE is already exceeded by this model's
own validation and test numbers, so these rules fire on the shipped model.
That is the correct outcome, not an embarrassing one: Stage 3 concluded that
this model needs recalibrating against current conditions, and a trigger set
that stayed silent about it would be decoration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Bounds. Each one is a constant so a test can pin it and a reader can find it.
# ---------------------------------------------------------------------------

LIFT_FLOOR_RETRAIN: float = 1.40
"""Below this the ranking is considered lost. Anchor: the worst rolling-origin
fold scored 1.618 and the worst out-of-sample window 2.561, so 1.40 is below
anything observed, with room for ordinary month-to-month noise. A lift of 1.0
is literally no skill."""

LIFT_FRACTION_OF_TRAINING: float = 0.60
"""A second, relative ranking rule: fire if lift falls below 60% of the
training mean (1.956 x 0.60 = 1.17). The absolute floor catches collapse; this
catches a slide that stays technically above the floor. Both exist because a
single rule has to choose between those and should not have to."""

ECE_BOUND_RECALIBRATE: float = 0.05
"""Expected calibration error above which the score-to-probability mapping is
treated as stale. Anchor: the model achieved 0.035 when its calibration set
and evaluation window had similar prevalence, so 0.05 is roughly "worse than
this model does when conditions match"."""

CALIBRATION_RATIO_LOW: float = 0.60
CALIBRATION_RATIO_HIGH: float = 1.60
"""Mean predicted probability divided by the observed late rate. 1.0 is
calibrated in aggregate. The band is wide on purpose: a month of a few
thousand orders has a noisy observed rate, and this rule must not fire on
noise. Outside it, the model is systematically over- or under-predicting."""

PREVALENCE_RATIO_BOUND: float = 2.0
"""Fire when the batch's late rate differs from the calibration period's by
more than a factor of two in either direction. Anchor: the drop from ~9.1% to
2.28% is a factor of 4.0, and that is the shift that broke calibration in
Stage 3 - so a factor of 2 is a warning well before that point."""

SCORE_PSI_BOUND: float = 0.25
"""Score-distribution PSI at which the model's own behaviour is treated as
changed. Uses the conventional "major" band from `monitoring/drift.py`. This
is the only rule that needs no labels, so it is the only one that can fire on
the current month."""

TOP_FEATURE_COUNT: int = 5
"""How many of the most important features get the stricter feature-drift
rule. Drift in `seller_state`, `customer_state`, `promised_days`,
`product_category` and `distance_km` (56% of total SHAP importance between
them) matters far more than drift in a feature the model barely uses."""

MIN_LABEL_COVERAGE_TO_ACT: float = 90.0
"""Labels must be at least this complete before a label-based rule is allowed
to fire. Below it the sample is biased towards fast deliveries
(`monitoring/performance.py` explains why and measures the bias), and
recalibrating on it would teach the calibrator that late deliveries are rarer
than they are - making the problem worse while appearing to fix it."""

ACTION_PRECEDENCE: tuple[str, ...] = ("retrain", "recalibrate", "investigate", "none")
"""Most severe first. A batch that fires both a retrain and a recalibrate rule
is a retrain, because refitting the model refits the calibrator anyway."""


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    """One monitoring rule: what it watches, what it fires, and why."""

    name: str
    watches: str
    action: str
    needs_labels: bool
    bound: str
    rationale: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "watches": self.watches,
            "action": self.action,
            "needs_labels": self.needs_labels,
            "bound": self.bound,
            "rationale": self.rationale,
        }


RULES: tuple[Rule, ...] = (
    Rule(
        name="score_distribution_shift",
        watches="PSI of the model's own output distribution against the training window",
        action="investigate",
        needs_labels=False,
        bound=f"PSI >= {SCORE_PSI_BOUND}",
        rationale=(
            "The only signal available before any label arrives, so it is the "
            "earliest warning there is. It cannot tell a changed world from a "
            "broken model, which is why it asks for investigation rather than "
            "a retrain."
        ),
    ),
    Rule(
        name="top_feature_major_drift",
        watches=f"PSI band of the {TOP_FEATURE_COUNT} highest-SHAP features",
        action="investigate",
        needs_labels=False,
        bound="any top feature in the 'major' band (PSI >= 0.25)",
        rationale=(
            "Drift in a feature the model leans on is a plausible cause of "
            "degradation to come. Restricted to the top features because PSI "
            "on a feature contributing under 1% of importance is noise with a "
            "name."
        ),
    ),
    Rule(
        name="ranking_below_floor",
        watches="PR-AUC lift over the batch's no-skill floor",
        action="retrain",
        needs_labels=True,
        bound=f"lift < {LIFT_FLOOR_RETRAIN}",
        rationale=(
            "Lift below 1.40 is worse than any window measured in this "
            "project (worst fold 1.618). The relationships the model learned "
            "no longer hold, and only refitting addresses that."
        ),
    ),
    Rule(
        name="ranking_below_training_fraction",
        watches="batch lift against the training mean lift of 1.956",
        action="retrain",
        needs_labels=True,
        bound=f"lift < {LIFT_FRACTION_OF_TRAINING:.0%} of training mean lift",
        rationale=(
            "Catches a sustained slide that never quite reaches the absolute "
            "floor. Relative to training rather than to last month, so a slow "
            "decline cannot normalise itself one batch at a time."
        ),
    ),
    Rule(
        name="calibration_error_high",
        watches="expected calibration error on the batch",
        action="recalibrate",
        needs_labels=True,
        bound=f"ECE > {ECE_BOUND_RECALIBRATE}",
        rationale=(
            "The decision threshold is applied to the probability itself, so "
            "a miscalibrated score changes who gets flagged even when the "
            "ranking is perfect. Refitting the Platt calibrator on recent "
            "labels fixes this without touching the model."
        ),
    ),
    Rule(
        name="systematic_over_or_under_prediction",
        watches="mean predicted probability divided by observed late rate",
        action="recalibrate",
        needs_labels=True,
        bound=f"ratio outside [{CALIBRATION_RATIO_LOW}, {CALIBRATION_RATIO_HIGH}]",
        rationale=(
            "A blunter, more interpretable companion to ECE: it says the model "
            "is wrong in one direction overall, which is exactly what a "
            "prevalence shift does to a calibrated score."
        ),
    ),
    Rule(
        name="prevalence_shift",
        watches="batch late rate against the calibration period's rate",
        action="recalibrate",
        needs_labels=True,
        bound=f"ratio off by more than {PREVALENCE_RATIO_BOUND}x in either direction",
        rationale=(
            "The known failure mode of this specific model. Stage 3's "
            "calibration collapse was caused by a 4x prevalence drop, and this "
            "rule fires at 2x - before the damage is as large."
        ),
    ),
)

RULES_BY_NAME: dict[str, Rule] = {rule.name: rule for rule in RULES}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TriggerResult:
    """One rule, evaluated against one batch."""

    rule: Rule
    fired: bool
    observed: Any
    detail: str
    evaluated: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.rule.name,
            "action": self.rule.action if self.fired else None,
            "fired": self.fired,
            "evaluated": self.evaluated,
            "observed": self.observed,
            "bound": self.rule.bound,
            "detail": self.detail,
        }


def _skipped(rule: Rule, reason: str) -> TriggerResult:
    """A rule that could not be checked. Explicitly not the same as 'passed'."""
    return TriggerResult(
        rule=rule, fired=False, observed=None, detail=reason, evaluated=False
    )


def evaluate_triggers(
    *,
    score_drift: dict[str, Any] | None = None,
    feature_drift_table: Any = None,
    top_features: list[str] | None = None,
    metrics: dict[str, Any] | None = None,
    label_coverage_pct: float | None = None,
    calibration_prevalence_pct: float = 9.1,
    training_mean_lift: float = 1.956,
) -> list[TriggerResult]:
    """Check every rule against one batch and report each outcome.

    Deliberately total: every rule appears in the result, either evaluated or
    marked `evaluated: false` with the reason. A rule that silently vanishes
    when its input is missing is how a monitor comes to look green while
    measuring nothing.

    `metrics` is a metric block from `monitoring/performance.py`. Pass the
    **complete** block for a retrospective review and the **as-of** block to
    reproduce what a monitor on duty would have concluded; the
    `label_coverage_pct` guard applies to the latter.
    """
    metrics = metrics or {}
    results: list[TriggerResult] = []

    # --- rules that need no labels ---------------------------------------
    rule = RULES_BY_NAME["score_distribution_shift"]
    if score_drift is None or score_drift.get("psi") is None:
        results.append(_skipped(rule, "no score drift measurement supplied"))
    else:
        psi = float(score_drift["psi"])
        results.append(
            TriggerResult(
                rule=rule,
                fired=psi >= SCORE_PSI_BOUND,
                observed=round(psi, 5),
                detail=(
                    f"score PSI {psi:.4f} against a bound of {SCORE_PSI_BOUND}; "
                    f"mean score moved by "
                    f"{score_drift.get('mean_score_change', float('nan')):+.4f}"
                ),
            )
        )

    rule = RULES_BY_NAME["top_feature_major_drift"]
    if feature_drift_table is None or len(feature_drift_table) == 0 or not top_features:
        results.append(_skipped(rule, "no feature drift table or no importance ranking"))
    else:
        from monitoring.drift import watchable

        watched = set(top_features[:TOP_FEATURE_COUNT])
        candidates = watchable(feature_drift_table)
        subset = candidates[candidates["feature"].isin(watched)]
        major = [
            str(name) for name in subset.loc[subset["band"] == "major", "feature"]
        ]
        worst = subset.sort_values("psi", ascending=False).head(1)
        worst_name = str(worst["feature"].iloc[0]) if len(worst) else "none"
        worst_psi = float(worst["psi"].iloc[0]) if len(worst) else float("nan")
        results.append(
            TriggerResult(
                rule=rule,
                fired=bool(major),
                observed=major,
                detail=(
                    f"worst watched feature {worst_name} at PSI {worst_psi:.4f}; "
                    f"{len(major)} of {len(subset)} watched features in the major band"
                ),
            )
        )

    # --- rules that need labels ------------------------------------------
    coverage_blocked = (
        label_coverage_pct is not None
        and label_coverage_pct < MIN_LABEL_COVERAGE_TO_ACT
    )
    coverage_reason = (
        f"label coverage {label_coverage_pct:.1f}% is below "
        f"{MIN_LABEL_COVERAGE_TO_ACT}%, so the labelled sample is biased "
        "towards fast deliveries and must not drive a decision"
        if coverage_blocked
        else ""
    )

    lift = metrics.get("lift")
    ece = metrics.get("ece")
    ratio = metrics.get("calibration_ratio")
    prevalence = metrics.get("prevalence_pct")

    def label_rule(
        name: str, observed: Any, fired: bool, detail: str
    ) -> TriggerResult:
        rule = RULES_BY_NAME[name]
        if coverage_blocked:
            return _skipped(rule, coverage_reason)
        if observed is None:
            return _skipped(
                rule,
                metrics.get("metric_withheld_reason")
                or "the metric this rule watches is not available for this batch",
            )
        return TriggerResult(rule=rule, fired=fired, observed=observed, detail=detail)

    relative_floor = training_mean_lift * LIFT_FRACTION_OF_TRAINING

    results.append(
        label_rule(
            "ranking_below_floor",
            lift,
            lift is not None and lift < LIFT_FLOOR_RETRAIN,
            f"lift {lift} against a floor of {LIFT_FLOOR_RETRAIN}"
            if lift is not None
            else "",
        )
    )
    results.append(
        label_rule(
            "ranking_below_training_fraction",
            lift,
            lift is not None and lift < relative_floor,
            f"lift {lift} against {LIFT_FRACTION_OF_TRAINING:.0%} of the "
            f"training mean ({relative_floor:.3f})"
            if lift is not None
            else "",
        )
    )
    results.append(
        label_rule(
            "calibration_error_high",
            ece,
            ece is not None and ece > ECE_BOUND_RECALIBRATE,
            f"ECE {ece} against a bound of {ECE_BOUND_RECALIBRATE}"
            if ece is not None
            else "",
        )
    )
    results.append(
        label_rule(
            "systematic_over_or_under_prediction",
            ratio,
            ratio is not None
            and not (CALIBRATION_RATIO_LOW <= ratio <= CALIBRATION_RATIO_HIGH),
            f"predicted/observed ratio {ratio} against the band "
            f"[{CALIBRATION_RATIO_LOW}, {CALIBRATION_RATIO_HIGH}]"
            if ratio is not None
            else "",
        )
    )

    prevalence_ratio = (
        None
        if not prevalence or calibration_prevalence_pct <= 0
        else calibration_prevalence_pct / prevalence
    )
    results.append(
        label_rule(
            "prevalence_shift",
            None if prevalence_ratio is None else round(prevalence_ratio, 3),
            prevalence_ratio is not None
            and (
                prevalence_ratio > PREVALENCE_RATIO_BOUND
                or prevalence_ratio < 1.0 / PREVALENCE_RATIO_BOUND
            ),
            f"batch late rate {prevalence}% against the calibration period's "
            f"{calibration_prevalence_pct}% - a factor of "
            f"{prevalence_ratio:.2f}"
            if prevalence_ratio is not None
            else "",
        )
    )

    return results


def decide(results: list[TriggerResult]) -> dict[str, Any]:
    """Collapse the fired rules into one recommended action.

    Precedence, not a vote: a retrain subsumes a recalibration, and an
    investigation is what remains when something moved but nothing measurable
    has broken yet. `confidence` is not a probability - it says whether the
    verdict rests on labels, which is the honest caveat to attach when the
    answers have not all arrived.
    """
    fired = [result for result in results if result.fired]
    actions = {result.rule.action for result in fired}

    action = "none"
    for candidate in ACTION_PRECEDENCE:
        if candidate in actions:
            action = candidate
            break

    skipped = [result for result in results if not result.evaluated]
    label_based_fired = [result for result in fired if result.rule.needs_labels]

    return {
        "action": action,
        "fired_rules": [result.rule.name for result in fired],
        "fired_count": len(fired),
        "rules_evaluated": len(results) - len(skipped),
        "rules_skipped": [
            {"name": result.rule.name, "reason": result.detail} for result in skipped
        ],
        "rests_on_labels": bool(label_based_fired),
        "reason": _verdict_sentence(action, fired),
    }


def _verdict_sentence(action: str, fired: list[TriggerResult]) -> str:
    """A sentence a human can act on, naming the rules that drove it."""
    if action == "none":
        return "No rule fired. Keep serving and keep watching."

    names = ", ".join(result.rule.name for result in fired if result.rule.action == action)
    if action == "retrain":
        return (
            f"Retrain: {names}. The ranking has degraded beyond anything seen "
            "in development, so refitting on recent data is the only fix. "
            "Refitting also refits the calibrator."
        )
    if action == "recalibrate":
        return (
            f"Recalibrate: {names}. The ranking is intact but the "
            "score-to-probability mapping is stale. Refit the Platt "
            "calibrator on recent labelled orders and re-pick the threshold; "
            "do not retrain the model."
        )
    return (
        f"Investigate: {names}. Something about the incoming data or the score "
        "distribution has moved, but no labelled evidence of harm has arrived "
        "yet. Check the cause before acting."
    )


def rules_as_dicts() -> list[dict[str, Any]]:
    """The whole rule set, for the committed JSON and the dashboard.

    Publishing the rules next to the results is the point: a reader can see
    what was watched and what the bounds were, instead of trusting a verdict.
    """
    return [rule.as_dict() for rule in RULES]
