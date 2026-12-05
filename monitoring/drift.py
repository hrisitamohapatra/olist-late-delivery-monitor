"""Measuring whether the data arriving now looks like the data we trained on.

Two statistics, chosen because they answer different questions:

* **PSI (Population Stability Index)** asks "how much has the *shape* of this
  feature moved?" It bins the reference distribution, compares the share of
  mass in each bin, and returns one number. It works on numbers and on
  categories, which matters here because six of the model's features are
  categorical or count-like.
* **KS (two-sample Kolmogorov-Smirnov)** asks "could these two samples
  plausibly have come from the same distribution?" It is distribution-free and
  comes with a p-value.

Why both, when either would produce a chart: PSI has a size-independent
magnitude but no notion of significance, while KS has a p-value that becomes
significant for trivial differences once the sample is large. A monitor that
reported only PSI could not tell a real shift from noise in a small month; one
that reported only KS would cry wolf every month on 6,000 orders. Read
together, PSI says *how big* and KS says *how sure*.

### Where the thresholds come from, stated honestly

The bands below (0.10 and 0.25) are the conventional PSI cut-offs from credit
scorecard monitoring. **They were not derived from this dataset.** They are a
borrowed convention, used because inventing project-specific bands with no
production history to calibrate against would be worse: it would look rigorous
and mean nothing. `monitoring/triggers.py` treats a PSI band as one input to a
decision, never as the decision.

### Missing values are a bin, not a nuisance

`distance_km` and the two seller-history features are optional at the API
(Stage 4 explains why), so their missing rate is itself a quantity that can
drift. Dropping nulls before measuring would hide exactly the failure where a
caller stops sending a field. Nulls therefore get their own bin and the
missing rate is reported per feature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PSI_BINS: int = 10
"""Ten bins is the usual choice and it is a real trade-off: more bins detect
finer shifts but put so little mass in each that the PSI becomes noisy on a
month of a few thousand orders."""

PSI_EPSILON: float = 1e-6
"""Floor for an empty bin. PSI contains ln(actual/expected), which is infinite
when a bin that had mass now has none - a true observation, but an infinite
metric cannot be charted or thresholded, so the share is floored instead. The
floor is small enough that an emptied bin still produces a large PSI."""

PSI_MODERATE: float = 0.10
PSI_MAJOR: float = 0.25
"""Conventional credit-scoring bands: < 0.10 stable, 0.10-0.25 moderate,
>= 0.25 major. Borrowed, not derived - see the module docstring."""

KS_ALPHA: float = 0.01
"""Significance level for the KS test. Deliberately stricter than 0.05: with
several thousand orders a month and 23 features, 5% would flag about one
feature a month by chance alone."""

MIN_ROWS_FOR_DRIFT: int = 200
"""Below this a batch is too small to measure against. Reported as
`insufficient_data` rather than given a reassuring PSI of 0.0."""

EXPECTED_BY_CONSTRUCTION: frozenset[str] = frozenset({"purchase_month"})
"""Features whose drift is guaranteed by the batching, not caused by the world.

`purchase_month` is a function of the batch's own date. The reference window
spans fifteen calendar months, each monthly batch holds exactly one, so every
batch puts all of its mass in one bin of a twelve-bin reference. The first
real run produced PSI values of 12 to 14 for it - larger than everything else
combined, in every single batch, including the quiet ones.

That number is arithmetically correct and completely uninformative: it
measures the calendar advancing. Left in the headline it did real damage - it
was the `worst_feature` for all five batches, it inflated the `major` count,
and it made the deliberately shifted synthetic batch look no worse than the
ordinary month it was built from, hiding the very signal that batch exists to
show.

So these features are still measured and still published, flagged with
`expected_by_construction`, and excluded from the summary counts and from the
trigger rules. Excluding them from the *summary* rather than from the
*measurement* is the distinction that matters: a reader can see the number and
see why it is set aside, instead of wondering why a feature went unwatched.

A deeper point this exposes, worth stating because it is not obvious: a
feature can be legitimate for a model and useless for a drift monitor. Stage 3
measured `purchase_month` as worth keeping (mean lift 1.956 with against 1.850
without) because seasonality is real. Both findings stand. They are answers to
different questions."""


def _band(psi_value: float) -> str:
    """Translate a PSI into the conventional three-level band."""
    if not np.isfinite(psi_value):
        return "major"
    if psi_value >= PSI_MAJOR:
        return "major"
    if psi_value >= PSI_MODERATE:
        return "moderate"
    return "stable"


def numeric_bin_edges(reference: pd.Series, bins: int = PSI_BINS) -> np.ndarray:
    """Quantile edges from the reference sample, with duplicates collapsed.

    Quantiles rather than equal width, so each reference bin starts with
    roughly equal mass; equal-width bins on a skewed feature such as
    `price_total` would put 95% of the reference in one bin and make the PSI
    blind to anything happening inside it.

    Duplicate edges are collapsed, which happens on features like `n_sellers`
    where one value holds most of the mass. The result can be fewer than
    `bins` bins, and that is correct: a feature with three distinct values
    cannot support ten.
    """
    values = reference.dropna().to_numpy(dtype="float64", na_value=np.nan)
    if values.size == 0:
        return np.array([], dtype="float64")

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(values, quantiles))
    if edges.size < 2:
        return np.array([], dtype="float64")

    # Open the outer edges so values beyond the reference range still land in
    # the first or last bin instead of falling outside every bin. A value
    # outside the training range is precisely the kind of drift to catch, so
    # it must be counted, not discarded.
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def _share_table(
    reference: pd.Series, current: pd.Series, edges: np.ndarray
) -> pd.DataFrame:
    """Share of each sample in each bin, nulls included as their own bin."""
    def shares(series: pd.Series) -> pd.Series:
        total = len(series)
        if total == 0:
            return pd.Series(dtype="float64")
        numeric = pd.to_numeric(series, errors="coerce")
        binned = pd.cut(numeric, bins=edges, right=True)
        counts = binned.value_counts(sort=False).astype("float64")
        counts["__missing__"] = float(numeric.isna().sum())
        return counts / float(total)

    table = pd.DataFrame(
        {"reference": shares(reference), "current": shares(current)}
    ).fillna(0.0)
    return table


def psi_from_shares(reference_share: np.ndarray, current_share: np.ndarray) -> float:
    """PSI from two share vectors: sum (a - e) * ln(a / e).

    Symmetric in its arguments, which is worth knowing: PSI does not say which
    direction the population moved, only how far. The per-bin table is
    returned alongside it by the callers so direction stays visible.
    """
    expected = np.clip(np.asarray(reference_share, dtype="float64"), PSI_EPSILON, None)
    actual = np.clip(np.asarray(current_share, dtype="float64"), PSI_EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_numeric(
    reference: pd.Series, current: pd.Series, bins: int = PSI_BINS
) -> tuple[float, pd.DataFrame]:
    """PSI for a numeric feature, plus the per-bin shares behind it."""
    edges = numeric_bin_edges(reference, bins=bins)
    if edges.size == 0:
        return 0.0, pd.DataFrame(columns=["reference", "current"])

    table = _share_table(reference, current, edges)
    return psi_from_shares(table["reference"].to_numpy(), table["current"].to_numpy()), table


def psi_categorical(
    reference: pd.Series, current: pd.Series, max_levels: int = 30
) -> tuple[float, pd.DataFrame]:
    """PSI for a categorical feature, on the share of each level.

    Levels beyond the `max_levels` most common in the reference are pooled
    into `__other__`, and a level that appears only in the current batch lands
    there too. Without the pool, `product_category` (71 levels) would produce
    a PSI dominated by a handful of levels holding a dozen orders each, and a
    single new category would swamp the statistic.
    """
    reference_levels = (
        reference.astype("string").fillna("__missing__").value_counts()
    )
    keep = set(reference_levels.head(max_levels).index)

    def shares(series: pd.Series) -> pd.Series:
        collapsed = series.astype("string").fillna("__missing__")
        collapsed = collapsed.where(collapsed.isin(keep), other="__other__")
        counts = collapsed.value_counts().astype("float64")
        return counts / float(len(series)) if len(series) else counts

    table = pd.DataFrame(
        {"reference": shares(reference), "current": shares(current)}
    ).fillna(0.0)
    return psi_from_shares(table["reference"].to_numpy(), table["current"].to_numpy()), table


def ks_test(reference: pd.Series, current: pd.Series) -> tuple[float, float]:
    """Two-sample KS statistic and p-value on the non-null values.

    Returns (nan, nan) when either side has nothing to compare, rather than a
    comforting zero.
    """
    from scipy.stats import ks_2samp

    left = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    right = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    if left.size < 2 or right.size < 2:
        return float("nan"), float("nan")

    result = ks_2samp(left, right)
    return float(result.statistic), float(result.pvalue)


def is_categorical_like(series: pd.Series) -> bool:
    """Whether to treat a column as categorical for drift purposes.

    Dtype decides, not cardinality. `customer_zip_prefix` has thousands of
    distinct integer values but is a *label*, not a magnitude - yet it is
    stored as an integer, so a numeric PSI on it is still meaningful (nearby
    prefixes are geographically nearby in Brazil). Only true category and
    string dtypes are treated as categorical.
    """
    return isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(
        series
    )


@dataclass(frozen=True)
class FeatureDrift:
    """One feature's drift between a reference sample and a current batch."""

    feature: str
    kind: str
    psi: float
    band: str
    ks_statistic: float
    ks_pvalue: float
    ks_significant: bool
    reference_missing_pct: float
    current_missing_pct: float
    missing_pct_change: float
    reference_mean: float | None
    current_mean: float | None
    expected_by_construction: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "feature": self.feature,
            "kind": self.kind,
            "expected_by_construction": self.expected_by_construction,
            "psi": round(self.psi, 5),
            "band": self.band,
            "ks_statistic": None if np.isnan(self.ks_statistic) else round(self.ks_statistic, 5),
            "ks_pvalue": None if np.isnan(self.ks_pvalue) else round(self.ks_pvalue, 6),
            "ks_significant": self.ks_significant,
            "reference_missing_pct": round(self.reference_missing_pct, 3),
            "current_missing_pct": round(self.current_missing_pct, 3),
            "missing_pct_change": round(self.missing_pct_change, 3),
            "reference_mean": None if self.reference_mean is None else round(self.reference_mean, 4),
            "current_mean": None if self.current_mean is None else round(self.current_mean, 4),
        }


def feature_drift(
    reference: pd.Series, current: pd.Series, name: str | None = None
) -> FeatureDrift:
    """Drift for one feature: PSI, KS, missing rate and mean."""
    name = name or str(reference.name)
    categorical = is_categorical_like(reference)

    if categorical:
        psi_value, _ = psi_categorical(reference, current)
        ks_statistic, ks_pvalue = float("nan"), float("nan")
        reference_mean = current_mean = None
    else:
        psi_value, _ = psi_numeric(reference, current)
        ks_statistic, ks_pvalue = ks_test(reference, current)
        reference_numeric = pd.to_numeric(reference, errors="coerce")
        current_numeric = pd.to_numeric(current, errors="coerce")
        reference_mean = (
            None if reference_numeric.dropna().empty else float(reference_numeric.mean())
        )
        current_mean = (
            None if current_numeric.dropna().empty else float(current_numeric.mean())
        )

    reference_missing = 100.0 * float(reference.isna().mean()) if len(reference) else 0.0
    current_missing = 100.0 * float(current.isna().mean()) if len(current) else 0.0

    return FeatureDrift(
        feature=name,
        kind="categorical" if categorical else "numeric",
        psi=psi_value,
        band=_band(psi_value),
        ks_statistic=ks_statistic,
        ks_pvalue=ks_pvalue,
        ks_significant=bool(
            not np.isnan(ks_pvalue) and ks_pvalue < KS_ALPHA
        ),
        reference_missing_pct=reference_missing,
        current_missing_pct=current_missing,
        missing_pct_change=current_missing - reference_missing,
        reference_mean=reference_mean,
        current_mean=current_mean,
        expected_by_construction=name in EXPECTED_BY_CONSTRUCTION,
    )


def frame_drift(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """Drift for every shared feature, worst PSI first.

    Raises on a column mismatch rather than silently comparing whatever both
    frames happen to have. A monitor that quietly skips a renamed feature
    reports "no drift" about a feature it is no longer looking at.
    """
    missing = [c for c in reference.columns if c not in current.columns]
    extra = [c for c in current.columns if c not in reference.columns]
    if missing or extra:
        raise ValueError(
            "reference and current frames must hold the same features; "
            f"missing from current: {missing}; unexpected in current: {extra}"
        )

    rows = [
        feature_drift(reference[column], current[column], name=column).as_dict()
        for column in reference.columns
    ]
    return (
        pd.DataFrame(rows)
        .sort_values("psi", ascending=False, ignore_index=True)
    )


def score_drift(reference_scores: np.ndarray, current_scores: np.ndarray) -> dict[str, object]:
    """Drift of the model's own output distribution.

    This is the signal that needs no labels and arrives immediately, which
    makes it the most useful one in production: feature drift can be large and
    harmless if the model barely uses that feature, while a shift in the score
    distribution means the model's behaviour has changed whatever caused it.

    It is also the signal that *cannot* distinguish "the world changed" from
    "the model is now wrong". For that you need labels, which is what
    `monitoring/performance.py` waits for.
    """
    reference = pd.Series(np.asarray(reference_scores, dtype="float64"))
    current = pd.Series(np.asarray(current_scores, dtype="float64"))

    psi_value, table = psi_numeric(reference, current)
    ks_statistic, ks_pvalue = ks_test(reference, current)

    return {
        "psi": round(psi_value, 5),
        "band": _band(psi_value),
        "ks_statistic": None if np.isnan(ks_statistic) else round(ks_statistic, 5),
        "ks_pvalue": None if np.isnan(ks_pvalue) else round(ks_pvalue, 6),
        "ks_significant": bool(not np.isnan(ks_pvalue) and ks_pvalue < KS_ALPHA),
        "reference_mean_score": round(float(reference.mean()), 5),
        "current_mean_score": round(float(current.mean()), 5),
        "mean_score_change": round(float(current.mean() - reference.mean()), 5),
        "bins": int(len(table)),
    }


def watchable(table: pd.DataFrame) -> pd.DataFrame:
    """The rows of a drift table that a monitor should actually react to.

    Drops the features flagged `expected_by_construction`. Used by the summary
    and by the trigger rules so both ignore the same rows, rather than each
    making its own decision about which features count.
    """
    if table.empty or "expected_by_construction" not in table.columns:
        return table
    return table.loc[~table["expected_by_construction"].astype(bool)]


def drift_summary(table: pd.DataFrame) -> dict[str, object]:
    """One-line verdict over a feature drift table, for the dashboard.

    Computed over the watchable features only. The features set aside are
    listed with their PSIs under `excluded_by_construction`, so the summary is
    narrower than the table but nothing disappears from the output.
    """
    empty_summary: dict[str, object] = {
        "features_measured": 0,
        "features_watched": 0,
        "major": 0,
        "moderate": 0,
        "stable": 0,
        "max_psi": None,
        "worst_feature": None,
        "features_major": [],
        "excluded_by_construction": [],
    }
    if table.empty:
        return empty_summary

    watched = watchable(table).sort_values("psi", ascending=False)
    excluded = [
        {"feature": str(row["feature"]), "psi": float(row["psi"])}
        for _, row in table.iterrows()
        if bool(row.get("expected_by_construction", False))
    ]

    if watched.empty:
        empty_summary["features_measured"] = int(len(table))
        empty_summary["excluded_by_construction"] = excluded
        return empty_summary

    counts = watched["band"].value_counts()
    worst = watched.iloc[0]
    return {
        "features_measured": int(len(table)),
        "features_watched": int(len(watched)),
        "major": int(counts.get("major", 0)),
        "moderate": int(counts.get("moderate", 0)),
        "stable": int(counts.get("stable", 0)),
        "max_psi": float(worst["psi"]),
        "worst_feature": str(worst["feature"]),
        "features_major": [
            str(name) for name in watched.loc[watched["band"] == "major", "feature"]
        ],
        "excluded_by_construction": excluded,
    }
