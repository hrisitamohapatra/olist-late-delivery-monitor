"""The leakage tests. These are the tests that matter most in this project.

A model that uses the delivery date to predict lateness scores almost
perfectly and is worthless. These tests make that failure impossible to ship
quietly: they fail loudly the moment a post-purchase column reaches the
feature matrix.

None of them need the Olist data, so they run in CI from the first push.
"""

from __future__ import annotations

import pytest

from src.config import ALLOWED_FEATURES, FORBIDDEN_COLUMNS
from src.leakage import (
    LeakageError,
    assert_features_allowed,
    assert_no_leakage,
    forbidden_columns_in,
    is_forbidden,
)


class TestForbiddenColumnsAreRejected:
    """Each named post-purchase column must be caught individually."""

    @pytest.mark.parametrize("column", sorted(FORBIDDEN_COLUMNS))
    def test_every_configured_forbidden_column_is_detected(self, column: str) -> None:
        assert is_forbidden(column), f"{column} is in the blocklist but was not caught"

    @pytest.mark.parametrize(
        "column",
        [
            "order_delivered_customer_date",
            "order_delivered_carrier_date",
            "order_approved_at",
            "order_status",
            "review_score",
            "payment_value",
            "is_late",
        ],
    )
    def test_the_obvious_leaks_are_detected(self, column: str) -> None:
        assert is_forbidden(column)

    @pytest.mark.parametrize(
        "column",
        [
            "ORDER_DELIVERED_CUSTOMER_DATE",
            "  order_status  ",
            "Review_Score",
        ],
    )
    def test_detection_ignores_case_and_whitespace(self, column: str) -> None:
        """CSV headers are untidy; the guard must not be fooled by it."""
        assert is_forbidden(column)

    @pytest.mark.parametrize(
        "column",
        [
            "days_to_carrier_handoff",
            "mean_review_score_by_seller",
            "payment_installments_binned",
            "delivered_within_promise",
            "approved_to_purchase_hours",
        ],
    )
    def test_newly_invented_leaky_columns_are_caught_by_pattern(
        self, column: str
    ) -> None:
        """The substring guard is what protects us from our future selves.

        Nobody will remember to update the blocklist before inventing a
        feature, so the patterns have to do the remembering.
        """
        assert is_forbidden(column)


class TestApprovedFeaturesArePermitted:
    """The guard is useless if it also blocks the features we want."""

    @pytest.mark.parametrize("column", ALLOWED_FEATURES)
    def test_no_approved_feature_is_flagged(self, column: str) -> None:
        assert not is_forbidden(column), (
            f"{column} is on the approved list but the leakage guard rejects it. "
            "Either the name or a FORBIDDEN_PATTERNS entry needs changing."
        )

    def test_a_clean_feature_matrix_passes_both_gates(
        self, synthetic_feature_columns: list[str]
    ) -> None:
        assert_no_leakage(synthetic_feature_columns)
        assert_features_allowed(synthetic_feature_columns)


class TestAssertionsRaise:
    """The whole point: a leak must raise, not warn."""

    def test_assert_no_leakage_raises_on_a_delivery_date(
        self, synthetic_feature_columns: list[str]
    ) -> None:
        columns = [*synthetic_feature_columns, "order_delivered_customer_date"]
        with pytest.raises(LeakageError, match="order_delivered_customer_date"):
            assert_no_leakage(columns)

    def test_the_error_names_every_offender_not_just_the_first(
        self, synthetic_feature_columns: list[str]
    ) -> None:
        columns = [*synthetic_feature_columns, "order_status", "review_score"]
        with pytest.raises(LeakageError) as err:
            assert_no_leakage(columns)
        message = str(err.value)
        assert "order_status" in message
        assert "review_score" in message

    def test_an_unrecognised_column_fails_the_allowlist(
        self, synthetic_feature_columns: list[str]
    ) -> None:
        """Not forbidden by name, but not approved either, so it must not pass."""
        columns = [*synthetic_feature_columns, "some_untracked_new_column"]
        assert_no_leakage(columns)  # the blocklist has no reason to object
        with pytest.raises(LeakageError, match="some_untracked_new_column"):
            assert_features_allowed(columns)

    def test_identifiers_pass_the_allowlist_but_are_not_features(
        self, synthetic_feature_columns: list[str]
    ) -> None:
        """order_id has to survive the join; it must never be a feature.

        The allowlist tolerates it as a known identifier, and Stage 3 drops
        identifiers before fitting.
        """
        assert_features_allowed([*synthetic_feature_columns, "order_id"])
        assert "order_id" not in ALLOWED_FEATURES

    def test_forbidden_columns_in_returns_empty_for_clean_input(
        self, synthetic_feature_columns: list[str]
    ) -> None:
        assert forbidden_columns_in(synthetic_feature_columns) == []


class TestSyntheticFixtureIsItselfClean:
    """A fixture carrying a leaky column would hide a real bug."""

    def test_fixture_rows_contain_only_approved_columns_and_order_id(
        self, synthetic_order_rows: list[dict[str, object]]
    ) -> None:
        for row in synthetic_order_rows:
            assert_features_allowed(row.keys())

    def test_fixture_ids_are_not_olist_shaped(
        self, synthetic_order_rows: list[dict[str, object]]
    ) -> None:
        """Real Olist IDs are 32 hex characters. Ours must look nothing like it."""
        for row in synthetic_order_rows:
            order_id = str(row["order_id"])
            assert len(order_id) != 32
            assert "-" in order_id
