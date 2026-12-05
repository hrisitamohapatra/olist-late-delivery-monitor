"""Tests that the project's stated policy is internally consistent.

These guard against the quiet kind of mistake: a feature listed twice, a cost
placeholder silently turned into a real-looking number, a split rule half
filled in. Cheap to run, no data needed.
"""

from __future__ import annotations

from pathlib import Path

from src.config import (
    ALLOWED_FEATURES,
    API_HOST,
    CORS_ALLOWED_ORIGINS,
    COSTS,
    FORBIDDEN_COLUMNS,
    IDENTIFIER_COLUMNS,
    MODEL_ARTIFACT_MAX_MB,
    PRIMARY_METRIC,
    PROJECT_ROOT,
    RAW_FILES,
    SPLIT,
    TARGET,
)


class TestFeaturePolicy:
    def test_no_duplicate_approved_features(self) -> None:
        assert len(ALLOWED_FEATURES) == len(set(ALLOWED_FEATURES))

    def test_approved_and_forbidden_lists_do_not_overlap(self) -> None:
        """A column cannot be both allowed and banned."""
        overlap = set(ALLOWED_FEATURES) & set(FORBIDDEN_COLUMNS)
        assert overlap == set(), f"contradictory policy for: {sorted(overlap)}"

    def test_the_target_is_forbidden_as_a_feature(self) -> None:
        """Predicting is_late from is_late would be the purest leak of all."""
        assert TARGET in FORBIDDEN_COLUMNS
        assert TARGET not in ALLOWED_FEATURES

    def test_identifiers_are_not_features(self) -> None:
        assert set(IDENTIFIER_COLUMNS) & set(ALLOWED_FEATURES) == set()

    def test_promised_days_is_a_feature(self) -> None:
        """The promise itself is known at checkout and is the key signal:
        lateness is defined relative to it."""
        assert "promised_days" in ALLOWED_FEATURES


class TestSplitRule:
    """The cutoffs were chosen in Stage 2 from the real monthly counts and
    approved before any model was fitted. Until then this class asserted they
    were still unset; now it asserts the approved dates are sane and ordered.
    """

    def test_cutoffs_are_configured(self) -> None:
        assert SPLIT.is_configured()

    def test_cutoffs_increase_in_time(self) -> None:
        """Out-of-order cutoffs would silently produce overlapping windows."""
        assert SPLIT.train_end is not None
        assert SPLIT.valid_end is not None
        assert SPLIT.test_end is not None
        assert SPLIT.replay_end is not None
        bounds = [SPLIT.train_end, SPLIT.valid_end, SPLIT.test_end, SPLIT.replay_end]
        assert bounds == sorted(bounds)

    def test_the_approved_option_a_dates(self) -> None:
        """Pinned so a later edit to the split is a deliberate, visible act.

        Changing the split changes every number in the project, so it should
        never happen by accident; this test forces the change to be explicit
        and to be recorded in docs/decisions.md.
        """
        assert SPLIT.train_end == "2018-04-01"
        assert SPLIT.valid_end == "2018-06-01"
        assert SPLIT.test_end == "2018-08-01"
        assert SPLIT.replay_end == "2018-09-01"


class TestCosts:
    def test_costs_are_flagged_as_placeholders(self) -> None:
        assert COSTS.is_placeholder is True

    def test_a_miss_costs_more_than_a_false_alarm(self) -> None:
        """The whole reason for a cost-based threshold instead of 0.5."""
        assert COSTS.cost_false_negative > COSTS.cost_false_positive
        assert COSTS.ratio == 4.0


class TestMetric:
    def test_primary_metric_is_pr_auc(self) -> None:
        assert PRIMARY_METRIC == "pr_auc"


class TestServingPolicy:
    def test_api_binds_to_localhost_only(self) -> None:
        assert API_HOST == "127.0.0.1"

    def test_cors_is_restricted_to_the_vite_dev_server(self) -> None:
        assert CORS_ALLOWED_ORIGINS == ("http://localhost:5173",)
        assert "*" not in CORS_ALLOWED_ORIGINS

    def test_model_artifact_budget_is_committable(self) -> None:
        assert MODEL_ARTIFACT_MAX_MB <= 10.0


class TestPaths:
    def test_project_root_is_this_repo(self) -> None:
        assert (PROJECT_ROOT / "pyproject.toml").is_file()

    def test_raw_file_map_covers_all_nine_dataset_files(self) -> None:
        assert len(RAW_FILES) == 9
        assert all(name.endswith(".csv") for name in RAW_FILES.values())

    def test_raw_data_directory_is_gitignored(self) -> None:
        """The licence forbids redistributing the data, so this matters."""
        gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
        assert "data/" in gitignore

    def test_paths_are_all_inside_the_project(self) -> None:
        from src.config import (
            DATA_RAW,
            DOCS_DIR,
            MLRUNS_DIR,
            MODELS_DIR,
            MONITORING_OUTPUTS,
        )

        for path in (DATA_RAW, DOCS_DIR, MLRUNS_DIR, MODELS_DIR, MONITORING_OUTPUTS):
            assert Path(PROJECT_ROOT) in Path(path).parents or path == PROJECT_ROOT
