"""The README and the model card must not drift from the artifacts.

The project rule is that every number in the documentation comes from a real
run. A rule like that decays: someone retrains, a metric moves, and the
README keeps quoting the old figure forever because nothing checks it.

These tests close that gap. Each headline figure is read out of the committed
JSON, formatted the way the documents format it, and looked for as a literal
string. Retrain and change a metric, and the build fails here - which is the
point. Fix the document, do not weaken the test.

What is deliberately NOT asserted: prose, interpretation, and figures that
appear only in docs/data_quality.md (which is itself generated from a run and
regenerated with the data build). This file guards numbers that would
embarrass the project if they were stale.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "monitoring" / "outputs"

README = ROOT / "README.md"
MODEL_CARD = ROOT / "docs" / "model_card.md"


def _load(name: str) -> dict:
    return json.loads((OUTPUTS / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def metrics() -> dict:
    return _load("model_metrics.json")


@pytest.fixture(scope="module")
def drift() -> dict:
    return _load("drift.json")


@pytest.fixture(scope="module")
def performance() -> dict:
    return _load("performance.json")


@pytest.fixture(scope="module")
def readme() -> str:
    return README.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def model_card() -> str:
    return MODEL_CARD.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# The documents exist and are not placeholders
# ---------------------------------------------------------------------------


class TestDocumentsExist:
    def test_readme_exists(self, readme: str) -> None:
        assert len(readme) > 2000

    def test_model_card_exists(self, model_card: str) -> None:
        assert len(model_card) > 2000

    def test_readme_no_longer_says_no_results_yet(self, readme: str) -> None:
        """The Stage 1 README promised results at Stage 8. This is Stage 8."""
        assert "this README carries no results" not in readme
        assert "Stage 1 of 8" not in readme


# ---------------------------------------------------------------------------
# Headline metrics
# ---------------------------------------------------------------------------


class TestHeadlineMetrics:
    def test_test_pr_auc(self, readme: str, model_card: str, metrics: dict) -> None:
        value = f"{metrics['test']['pr_auc']['point']:.5f}"
        assert value in readme, f"README does not quote test PR-AUC {value}"
        assert value in model_card

    def test_test_pr_auc_interval(self, readme: str, metrics: dict) -> None:
        pr = metrics["test"]["pr_auc"]
        assert f"{pr['ci_low']:.5f}" in readme
        assert f"{pr['ci_high']:.5f}" in readme

    def test_test_lift(self, readme: str, metrics: dict) -> None:
        lift = metrics["test"]["lift_over_no_skill"]
        assert f"{lift:.2f}x" in readme, f"expected {lift:.2f}x"

    def test_test_calibration_error(self, readme: str, metrics: dict) -> None:
        assert f"{metrics['test']['expected_calibration_error']:.5f}" in readme

    def test_roc_auc(self, readme: str, metrics: dict) -> None:
        assert f"{metrics['test']['roc_auc']['point']:.5f}" in readme

    def test_no_skill_floor(self, readme: str, metrics: dict) -> None:
        assert f"{metrics['test']['no_skill_pr_auc']:.5f}" in readme


class TestTheUnflatteringNumbers:
    """If the model stops losing to do-nothing, the README must stop saying
    it does - and if it starts losing by a different amount, the figure must
    change with it."""

    def test_the_readme_admits_it_loses_to_doing_nothing(
        self, readme: str, metrics: dict
    ) -> None:
        assert metrics["test"]["beats_trivial_strategy"] is False, (
            "The model now beats the trivial strategy. Update the README: it "
            "currently says it does not."
        )
        assert "**No**" in readme

    def test_the_cost_gap_is_quoted(self, readme: str, metrics: dict) -> None:
        gap = metrics["test"]["cost_vs_best_trivial"]
        assert f"{gap:,.0f}" in readme

    def test_the_trivial_and_model_costs_are_quoted(
        self, readme: str, metrics: dict
    ) -> None:
        assert f"{metrics['test']['cost_baselines']['best_trivial']:,.0f}" in readme
        assert f"{metrics['test']['threshold']['expected_cost']:,.0f}" in readme

    def test_the_costs_are_declared_placeholders(self, metrics: dict) -> None:
        assert metrics["costs"]["are_placeholders"] is True

    def test_assumed_cost_ratio_saving(self, readme: str, metrics: dict) -> None:
        assumed = metrics["costs"]["ratio"]
        row = next(
            r
            for r in metrics["cost_ratio_sensitivity_validation"]
            if r["cost_ratio"] == assumed
        )
        assert f"{row['saving_vs_trivial_pct']:.2f}%" in readme


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


class TestSplits:
    def test_every_split_size_appears(self, readme: str, metrics: dict) -> None:
        for row in metrics["split"]["sizes"]:
            assert f"{row['orders']:,}" in readme, f"{row['split']} size missing"

    def test_every_split_late_rate_appears(self, readme: str, metrics: dict) -> None:
        for row in metrics["split"]["sizes"]:
            assert f"{row['late_rate_pct']:.2f}%" in readme, row["split"]

    def test_split_sizes_also_in_the_model_card(
        self, model_card: str, metrics: dict
    ) -> None:
        for row in metrics["split"]["sizes"]:
            assert f"{row['orders']:,}" in model_card


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------


class TestSelection:
    def test_the_selected_model_is_named(self, readme: str, metrics: dict) -> None:
        assert metrics["selection"]["selected"] in readme

    def test_the_rolling_fold_lifts_are_quoted(
        self, readme: str, metrics: dict
    ) -> None:
        """1.956 against 1.877 is the comparison that actually decided this."""
        note = metrics["selection"]["note"]
        for number in re.findall(r"\d+\.\d+", note):
            assert number in readme, f"selection note quotes {number}, README does not"

    def test_the_near_tie_is_quoted_at_full_precision(
        self, model_card: str, metrics: dict
    ) -> None:
        baselines = metrics["baselines_validation_pr_auc"]
        assert f"{baselines['lightgbm_not_selected']['point']:.5f}" in model_card
        assert f"{baselines['selected_uncalibrated']['point']:.5f}" in model_card

    def test_calibration_cannot_change_pr_auc(self, metrics: dict) -> None:
        """Platt is monotone, so the claim in both documents must hold."""
        uncalibrated = metrics["baselines_validation_pr_auc"]["selected_uncalibrated"]
        calibrated = metrics["validation"]["pr_auc"]
        assert uncalibrated["point"] == calibrated["point"]


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


class TestFeatures:
    def test_feature_count(self, model_card: str, metrics: dict) -> None:
        # Anchored to a phrase, not the bare number: "23" appears in a dozen
        # unrelated places and an assertion that cannot fail is not a test.
        n = metrics["model"]["n_features"]
        assert f"All {n} are knowable at purchase time" in model_card

    def test_top_five_shap_shares(self, model_card: str, metrics: dict) -> None:
        for row in metrics["shap_importance"][:5]:
            assert f"{row['share_pct']:.2f}%" in model_card, row["feature"]
            assert row["feature"] in model_card

    def test_the_geography_share_claim(self, readme: str, metrics: dict) -> None:
        """Both documents say geography carries 32% of the weight. That is a
        sum of two published shares, so it must be recomputed, not trusted."""
        shares = {r["feature"]: r["share_pct"] for r in metrics["shap_importance"]}
        combined = shares["seller_state"] + shares["customer_state"]
        assert f"{combined:.0f}%" in readme, f"combined share is {combined:.2f}%"


# ---------------------------------------------------------------------------
# Drift and the monitoring story
# ---------------------------------------------------------------------------


class TestDriftTable:
    def test_every_batch_is_listed(self, readme: str, drift: dict) -> None:
        for batch in drift["batches"]:
            assert batch["batch"] in readme

    def test_promised_days_psi_per_batch(self, readme: str, drift: dict) -> None:
        for batch in drift["batches"]:
            feature = next(
                f for f in batch["features"] if f["feature"] == "promised_days"
            )
            assert f"{feature['psi']:.3f}" in readme, (
                f"{batch['batch']} promised_days PSI {feature['psi']:.3f} missing"
            )

    def test_promised_days_means_per_batch(self, readme: str, drift: dict) -> None:
        for batch in drift["batches"]:
            feature = next(
                f for f in batch["features"] if f["feature"] == "promised_days"
            )
            assert f"{feature['current_mean']:.2f}" in readme, batch["batch"]

    def test_the_reference_mean(self, readme: str, drift: dict) -> None:
        feature = next(
            f for f in drift["batches"][0]["features"] if f["feature"] == "promised_days"
        )
        assert f"{feature['reference_mean']:.2f}" in readme

    def test_score_psi_per_batch(self, readme: str, drift: dict) -> None:
        for batch in drift["batches"]:
            assert f"{batch['score_drift']['psi']:.3f}" in readme, batch["batch"]

    def test_replay_window_size(self, readme: str, drift: dict) -> None:
        assert f"{drift['replay_window']['orders']:,}" in readme

    def test_the_synthetic_batch_figures(self, readme: str, drift: dict) -> None:
        shifted = drift["shifted_synthetic_batch"]
        assert shifted["detector_fired"] is True
        assert f"{shifted['summary']['max_psi']:.3f}" in readme
        assert f"{shifted['score_drift']['psi']:.3f}" in readme
        assert f"{shifted['summary']['major']} major features" in readme


class TestPerformanceTable:
    def test_lift_per_batch(self, readme: str, performance: dict) -> None:
        for batch in performance["batches"]:
            lift = batch["complete"]["lift"]
            assert f"{lift:.2f}x" in readme, f"{batch['batch']} lift {lift:.2f}x"

    def test_verdict_per_batch(self, readme: str, performance: dict) -> None:
        for batch in performance["batches"]:
            action = batch["triggers_in_hindsight"]["decision"]["action"]
            assert action in readme, f"{batch['batch']} verdict {action}"

    def test_the_two_views_agreed(self, readme: str, performance: dict) -> None:
        """The README says on-duty and hindsight agreed in all five months.
        If a retrain makes that false, the sentence must go."""
        for batch in performance["batches"]:
            on_duty = batch["triggers_on_duty"]["decision"]["action"]
            hindsight = batch["triggers_in_hindsight"]["decision"]["action"]
            assert on_duty == hindsight, batch["batch"]
        assert "agreed in all five months" in readme

    def test_nothing_was_refitted(self, performance: dict) -> None:
        assert performance["model"]["refitted_during_replay"] is False

    def test_label_coverage_claim(self, readme: str, performance: dict) -> None:
        timing = performance["label_delay"]["timing_over_replay_window"]
        assert f"{timing['pct_labelled_within_30_days']:.2f}%" in readme


# ---------------------------------------------------------------------------
# Licence and privacy obligations
# ---------------------------------------------------------------------------


class TestLicenceBlock:
    """CC BY-NC-SA 4.0 requires attribution, a licence link and a statement of
    changes. These assertions are the licence compliance check."""

    @pytest.mark.parametrize(
        "required",
        [
            "Brazilian E-Commerce Public Dataset by Olist",
            "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce",
            "https://creativecommons.org/licenses/by-nc-sa/4.0/",
            "CC BY-NC-SA 4.0",
            "Changes made to the data",
            "educational, non-commercial",
        ],
    )
    def test_readme_carries_the_attribution_block(
        self, readme: str, required: str
    ) -> None:
        assert required in readme

    def test_model_card_repeats_the_licence(self, model_card: str) -> None:
        assert "CC BY-NC-SA 4.0" in model_card
        assert "https://creativecommons.org/licenses/by-nc-sa/4.0/" in model_card
        assert "non-commercial" in model_card

    def test_exclusion_counts_are_stated(self, readme: str, model_card: str) -> None:
        """The licence section must say how many orders were dropped."""
        for document in (readme, model_card):
            assert "99,441" in document
            assert "96,470" in document
            assert "2,963" in document


class TestRepositoryLicence:
    """The repository is CC BY-NC-SA 4.0, matching the data it is built on.

    This is the one part of the documentation where being wrong has
    consequences outside the project: a reader who believes they may use
    this commercially, because a stale README said so, has been actively
    misled. So the licence file, the README section and the data attribution
    are asserted to agree with each other.
    """

    LICENCE_FILE = ROOT / "LICENSE"

    def test_a_licence_file_exists(self) -> None:
        assert self.LICENCE_FILE.is_file(), "no LICENSE at the repository root"

    @pytest.mark.parametrize(
        "required",
        [
            "CC BY-NC-SA 4.0",
            "Attribution-NonCommercial-ShareAlike 4.0",
            "https://creativecommons.org/licenses/by-nc-sa/4.0/",
            "NO WARRANTY",
        ],
    )
    def test_the_licence_file_names_the_licence(self, required: str) -> None:
        text = self.LICENCE_FILE.read_text(encoding="utf-8")
        assert required in text

    def test_the_licence_file_disclaims_the_data(self) -> None:
        """The dataset is not in the repository, so the licence must not
        appear to license it to anyone."""
        text = self.LICENCE_FILE.read_text(encoding="utf-8")
        assert "No row of it is included in this repository" in text
        assert "data/" in text

    def test_the_readme_links_the_licence_file(self, readme: str) -> None:
        assert "[LICENSE](LICENSE)" in readme

    def test_the_readme_states_non_commercial_and_personal(
        self, readme: str
    ) -> None:
        lowered = readme.lower()
        assert "personal portfolio project" in lowered
        assert "not available for commercial use" in lowered

    def test_no_permissive_licence_is_offered_anywhere(
        self, readme: str, model_card: str
    ) -> None:
        """MIT or Apache here would contradict the data's NonCommercial
        term. Naming MIT while explaining why it was *not* used is fine;
        offering the project under it is not."""
        licence_text = self.LICENCE_FILE.read_text(encoding="utf-8")
        for document in (readme, model_card, licence_text):
            for claim in (
                "licensed under the mit",
                "mit licence",
                "mit license",
                "apache 2.0",
            ):
                assert claim not in document.lower(), claim

    def test_the_licence_matches_the_data_licence(
        self, readme: str, model_card: str
    ) -> None:
        """One licence across code, model and docs. If the data block and
        the project block ever name different licences, that is the bug this
        catches."""
        licence_text = self.LICENCE_FILE.read_text(encoding="utf-8")
        for document in (readme, model_card, licence_text):
            assert "CC BY-NC-SA 4.0" in document


class TestNoDeploymentClaim:
    """The project rules forbid claiming deployment. It is containerized with
    CI, which is a different and smaller claim."""

    def test_the_readme_says_containerized_not_deployed(self, readme: str) -> None:
        assert "not deployed" in readme.lower()
        assert "containerized" in readme.lower()

    def test_no_sentence_claims_a_live_service(self, readme: str) -> None:
        for phrase in ("is deployed", "in production at", "live at https"):
            assert phrase not in readme.lower(), phrase


class TestDocumentsCarryNoIdentifiers:
    def test_no_olist_identifier_columns_are_named_as_data(
        self, readme: str, model_card: str
    ) -> None:
        """Mentioning `order_id` while explaining that none is published is
        fine; a 32-character hex identifier is not."""
        hex_id = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{32}(?![0-9a-fA-F])")
        for document in (readme, model_card):
            assert hex_id.search(document) is None


# ---------------------------------------------------------------------------
# Screenshots
# ---------------------------------------------------------------------------


class TestNodeVersionClaim:
    """The README's Node requirement must be the one package.json declares.

    These two disagreed and CI found it: `engines.node` said `>=22.12.0`,
    which was Vite's floor adopted as the whole project's floor without
    checking the rest of the tree. jsdom 31 needs ^22.22.2, eslint 10 needs
    ^22.13.0, undici needs >=22.19.0 - and eslint excludes Node 23 while
    jsdom and vitest exclude 25, so even a corrected floor would have been
    wrong as a `>=` claim.

    A version range is a promise to whoever clones this. It is checked here
    for the same reason every metric is.
    """

    @staticmethod
    def _engines_node() -> str:
        manifest = json.loads(
            (ROOT / "frontend" / "package.json").read_text(encoding="utf-8")
        )
        return manifest["engines"]["node"]

    def test_the_readme_quotes_the_engines_range_verbatim(
        self, readme: str
    ) -> None:
        assert self._engines_node() in readme, (
            "package.json declares a Node range the README does not quote"
        )

    def test_the_ci_matrix_versions_satisfy_the_declared_range(self) -> None:
        """Every version CI tests must be one the project claims to support.
        Testing a version outside the range proves nothing about the claim."""
        workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(
            encoding="utf-8"
        )
        match = re.search(r"node:\s*\[([^\]]+)\]", workflow)
        assert match, "could not find the Node matrix in ci.yml"

        versions = re.findall(r'"([^"]+)"', match.group(1))
        assert versions, "the Node matrix is empty"

        declared = self._engines_node()
        majors = {int(m) for m in re.findall(r"[\^>=]+\s*(\d+)", declared)}
        for version in versions:
            major = int(version.split(".")[0])
            assert major in majors, (
                f"CI tests Node {version}, which the engines range "
                f"{declared!r} does not cover"
            )

    def test_the_lowest_supported_major_is_actually_tested(self) -> None:
        """The point of the lower matrix leg is to test the floor. If it
        drifts upward the leg stops meaning anything."""
        workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(
            encoding="utf-8"
        )
        declared = self._engines_node()
        floor = re.match(r"\^?(\d+\.\d+\.\d+)", declared)
        assert floor, f"could not read a floor from {declared!r}"
        assert floor.group(1) in workflow, (
            f"the declared floor {floor.group(1)} is not in the CI matrix"
        )


class TestEncoding:
    """Guards against a corruption that actually happened to this README.

    A PowerShell round trip read the file with `Get-Content -Raw` (which on
    Windows PowerShell 5.1 assumes the ANSI code page when there is no BOM)
    and wrote it back with `Set-Content -Encoding utf8` (which adds one). The
    arrows in "7.95% -> 5.53%" came back as `a-dagger-quote`, and the check
    meant to confirm the restore compared the corrupted read against itself,
    so it passed.

    Nothing else noticed: the figures are ASCII, so every other test in this
    file still passed against a visibly broken document. These three tests
    are what would have caught it.
    """

    DOCUMENTS = ("README.md", "docs/model_card.md", "docs/screenshots.md", "LICENSE")

    # The signature of UTF-8 bytes decoded as Windows-1252 and re-encoded:
    # a lead byte of a multi-byte sequence left stranded as a Latin-1 letter.
    MOJIBAKE = re.compile("[ÂÃâ][\u0080-¿–-€™]")

    @pytest.mark.parametrize("relative", DOCUMENTS)
    def test_no_double_encoded_characters(self, relative: str) -> None:
        text = (ROOT / relative).read_text(encoding="utf-8")
        found = self.MOJIBAKE.findall(text)
        assert not found, f"{relative} contains double-encoded text: {found[:5]}"

    @pytest.mark.parametrize("relative", DOCUMENTS)
    def test_no_byte_order_mark(self, relative: str) -> None:
        raw = (ROOT / relative).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"{relative} starts with a BOM"

    @pytest.mark.parametrize("relative", DOCUMENTS)
    def test_ends_with_a_newline(self, relative: str) -> None:
        assert (ROOT / relative).read_bytes().endswith(b"\n"), relative


class TestTestCounts:
    """The README quotes how many tests there are. That number went stale
    within one stage of being written - it said 381 while the suite had grown
    to 430 - which is the same decay this whole file exists to stop, so it is
    checked the same way.

    Only on a full run: `pytest tests/test_docs.py` collects a handful of
    tests and the count would be meaninglessly small, so a partial run skips
    rather than failing.
    """

    @staticmethod
    def _is_full_run(config) -> bool:
        return not (
            config.getoption("file_or_dir")
            or config.getoption("keyword")
            or config.getoption("markexpr")
            or config.getoption("deselect")
        )

    def test_readme_quotes_the_real_python_test_count(self, readme: str, request) -> None:
        if not self._is_full_run(request.config):
            pytest.skip("partial run; the collected count would not be the suite's")

        collected = request.session.testscollected
        assert f"{collected} Python tests" in readme, (
            f"the suite collects {collected} tests; the README says otherwise"
        )


class TestScreenshots:
    def test_every_image_the_readme_links_exists(self, readme: str) -> None:
        for relative in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme):
            assert (ROOT / relative).is_file(), f"README links a missing image: {relative}"

    def test_every_linked_document_exists(self, readme: str) -> None:
        links = re.findall(r"(?<!!)\[[^\]]*\]\((docs/[^)]+)\)", readme)
        assert links, "the README should link to the docs"
        for relative in links:
            assert (ROOT / relative).is_file(), relative
