# Stage log

One entry per stage, appended at its handoff. **Only numbers produced by a
real run appear here** - nothing estimated, nothing expected, nothing
rounded up from hope.

---

## Stage 1 - Setup

**Date:** 2026-12-05

**Built:** the repository skeleton and the project's written policy, before
any data was read or any model trained.

- `src/config.py` - one source of truth for paths, the approved feature list,
  the forbidden-column list, the time-split rule and the (placeholder) costs.
- `src/leakage.py` - the leakage guard: a blocklist of post-purchase columns,
  a substring guard for columns not yet invented, and a stricter allowlist
  gate. Raises `LeakageError`.
- `docs/decisions.md` - metric (PR-AUC), split rule, feature policy, licence
  handling and the assumed costs, all recorded before seeing results.
- `tests/` - synthetic fixtures plus the leakage and policy test suites. No
  test needs the Olist data.
- `.github/workflows/ci.yml` - installs `requirements.txt`, runs pytest, and
  fails the build if a raw Olist CSV is ever committed.

**Environment (measured):** Windows 11 build 26300, directly on the machine
(not a container). Python 3.13.17, pip 26.2.2 in a project-local `.venv`.
Node and npm are **not installed** on this machine - a Stage 6 blocker only;
Stages 1-5 are pure Python and CI runners supply their own Node.

**Test results (real run, 2026-12-05):** `pytest -q` - **79 passed, 0 failed,
0 skipped, in 0.19s**. All 79 run on synthetic fixtures; none touches
`data/raw/`.

**Dependency versions installed (real):** pandas 3.1.2, numpy 2.5.5,
scikit-learn 1.9.1, lightgbm 4.7.0, shap 0.54.1, scipy 1.18.1, mlflow 3.18.0,
fastapi 0.165.1, uvicorn 0.55.0, pydantic 2.14.4, httpx 0.29.0, pytest 9.2.0.
102 packages in total including transitive dependencies.

**Numbers from the data:** none. No Olist file has been read yet; `data/raw/`
is empty by design at this stage.

---

## Stage 2 - Data build and exploration

**Date:** 2026-12-05

**Built:** the join from nine raw CSVs to one row per order, the target, the
purchase-time features, and the time-split machinery.

- `src/data_load.py` - explicit dtypes and date parsing per table; zip
  prefixes as nullable `Int32` so join keys cannot turn into floats.
- `src/geo.py` - zip-prefix centroids (median, Brazil bounding box) and a
  vectorised haversine distance.
- `src/build_dataset.py` - the join, the target, the feature derivations and
  exclusion accounting. Returns features, label and metadata as three
  separate objects so a leaky column cannot survive by accident.
- `src/splits.py` - time-based split assignment plus candidate evaluation.
- `src/data_report.py` - the aggregate-only exploration report.

**Numbers from the real run (`python -m src.data_report`, 2026-12-05):**

| Figure | Value |
|---|---|
| Raw orders | 99,441 |
| Delivered | 96,478 |
| Excluded: not delivered | 2,963 |
| Excluded: delivered but no delivery timestamp | 8 |
| **Kept for modelling** | **96,470** |
| Late orders | 6,534 |
| **Overall late rate** | **6.77%** |
| Purchase date range (kept) | 2016-09-15 to 2018-08-29 |
| Months covered | 23 (2016-11 absent from the data entirely) |
| Median delivery lag | 10.22 days (p95 29.27, max 209.63) |

Raw table sizes: geolocation 1,000,163 rows; order_items 112,650; orders
99,441; customers 99,441; products 32,951; sellers 3,095; category
translation 71.

Late rate by month ranges from 1.16% (2018-06) to 18.96% (2018-03), with
2017-11 at 12.40% and 2018-02 at 14.13%. Full monthly table in
`docs/data_quality.md`.

**Data-quality findings (counts out of 96,470):** product_category missing
1,332 (1.381%); distance_km missing 477 (0.494%); freight_total == 0 336
(0.348%); n_sellers > 1 1,275 (1.322%); product_weight_g == 0 22 (0.023%);
promised_days > 90 19 (0.020%); shipping_limit_gap_days > 60 5 (0.005%).
Nothing was imputed or removed - see decisions section 10.

**Right-censoring:** orders purchased in 2018-09 and 2018-10 exist in the raw
table but none had been delivered when the dataset was published, so they
cannot carry a label and are absent from the modelling set.

**Test results (real run):** `pytest -q` - **131 passed, 0 failed, in 1.29s**
(79 from Stage 1, 52 new). All synthetic; none reads `data/raw/`.

**Split cutoffs:** proposed at this handoff, awaiting approval. `SplitConfig`
in `src/config.py` is still `None`, and the test asserting that still passes.

---

## Stage 3 - Model

**Date:** 2026-12-05

**Split adopted (Option A, approved):** train < 2018-04-01 (64,320 orders,
7.95% late) | validation Apr-May 2018 (13,547, 5.53%) | test Jun-Jul 2018
(12,252, 2.28%, **279 positives**).

**Built:** `src/seller_history.py` (point-in-time seller aggregates),
`src/metrics.py` (PR-AUC, bootstrap intervals, cost threshold, calibration,
cost baselines), `src/model.py` (baselines, LightGBM, calibration, artifact
IO), `src/tune.py` (validation-only selection), `src/train.py` (orchestration,
MLflow, SHAP).

### Model comparison - validation PR-AUC, 95% bootstrap CI (real run)

| Model | PR-AUC | 95% CI |
|---|---|---|
| Majority class (no-skill floor) | 0.0553 | [0.0514, 0.0593] |
| Logistic regression | 0.1393 | [0.1245, 0.1564] |
| **LightGBM, calibrated (selected)** | **0.1629** | **[0.1430, 0.1871]** |

Selection sweep (validation only, 400 resamples): the original 31-leaf
LightGBM scored 0.1281 [0.1097, 0.1487], *below* logistic regression's 0.1416.
Shallow trees without `purchase_month` reached 0.1629 [0.1437, 0.1885].

### Final test metrics (test set applied once, after freezing)

| Metric | Value | 95% CI |
|---|---|---|
| PR-AUC | **0.0539** | [0.0439, 0.0697] |
| ROC-AUC | 0.6966 | [0.6671, 0.7263] |
| Brier | 0.0249 | - |
| Expected calibration error | 0.0350 | - |
| No-skill PR-AUC (prevalence) | 0.0228 | - |
| Lift over no-skill | **2.37x** | - |

Chosen threshold 0.27339 (validation). On test: precision 0.098, recall 0.047,
flag rate 1.09%, 13 true positives, 120 false positives, 266 false negatives.

### The headline finding

At the assumed 4:1 cost ratio the chosen threshold costs **5,920 on test
against 5,580 for flagging nothing** - it loses by 340. On validation it won
by 365 (14,615 vs 14,980). The model ranks orders better than chance but is
not worth acting on at these costs and this prevalence; the cause is
prevalence shift between the validation and test windows (5.53% to 2.28%),
which leaves the calibrated probabilities systematically too high. Recorded in
decisions section 11. No currency saving is claimed.

### SHAP global importance (top 5, validation sample)

promised_days 19.6% | customer_state 16.5% | seller_past_late_rate 12.4% |
freight_total 10.7% | distance_km 7.1%

**Artifact:** `models/late_delivery_model.joblib`, **0.11 MB** (budget 10 MB),
with a `.meta.json` sidecar. MLflow run logged to the local `mlruns/` file
store.

**Test results (real run):** `pytest -q` - **200 passed, 0 failed, in 8.35s**
(131 from Stages 1-2, 69 new), warning-free. All synthetic.

Two bugs the new tests caught: `coerce_for_model` cast text columns to float
(under pandas 3 a string column is an extension dtype), and unknown category
values triggered a pandas deprecation that will become an error.

---

## Stage 3 revised - rolling-origin selection

**Date:** 2026-12-05

**Why:** the first attempt selected on a single two-month validation window and
chose a model that scored 0.1629 there and 0.0539 on test - worse than the one
it beat. The design was fixed rather than the model swapped again.

**Built:** `src/cv.py` (rolling-origin folds, lift aggregation, leak check),
`PlattCalibrator` and `ModelArtifact.contributions` in `src/model.py`,
`bayes_threshold` and `cost_ratio_sensitivity` in `src/metrics.py`; `src/tune.py`
rewritten for fold-based selection; `src/train.py` rewritten so each split does
one job.

### Rolling-origin folds (real run, selected model, out-of-fold)

| Fold | Trains on | Scores | Rows | Late rate | PR-AUC | Lift | ROC-AUC |
|---|---|---|---|---|---|---|---|
| 1 | 14,199 | Jul–Aug 2017 | 8,065 | 2.85% | 0.0520 | 1.824 | 0.6085 |
| 2 | 22,264 | Sep–Oct 2017 | 8,628 | 4.28% | 0.0950 | 2.221 | 0.6773 |
| 3 | 30,892 | Nov–Dec 2017 | 12,801 | 10.27% | 0.1662 | 1.618 | 0.6449 |
| 4 | 43,693 | Jan–Feb 2018 | 13,624 | 9.75% | 0.2239 | 2.296 | 0.7055 |
| 5 | 57,317 | Mar 2018 | 7,003 | 18.96% | 0.3456 | 1.823 | 0.6819 |

### Selection outcome

**Logistic regression selected**, mean lift 1.956 (worst fold 1.618) against
1.877 for the best LightGBM, better on 4 of 5 folds. `purchase_month`
**reinstated** - keeping it scores 1.956 vs 1.850 without, reversing the
single-window finding. `FEATURES_EXCLUDED_BY_SELECTION` is now empty.

### Final test metrics (scored once per design; three looks total, disclosed)

| Metric | Revised | First attempt |
|---|---|---|
| PR-AUC | **0.0694** [0.0543, 0.0938] | 0.0539 [0.0439, 0.0697] |
| Lift over no-skill | **3.05×** | 2.37× |
| ROC-AUC | **0.7128** [0.6831, 0.7416] | 0.6966 |
| Recall at threshold | **20.4%** | 4.7% |
| Brier | 0.0414 | 0.0249 |
| Calibration error | 0.1173 | **0.0350** |
| Artifact size | **0.01 MB** | 0.11 MB |

Validation PR-AUC 0.1416 [0.1262, 0.1589], ROC-AUC 0.7409, lift 2.56×.
Threshold 0.33744, chosen on validation only.

### Cost sensitivity on validation - the headline

Bayes threshold at the assumed costs: **0.200** = c_FP/(c_FP+c_FN).

| Cost ratio | Saving vs best trivial | Recall |
|---|---|---|
| 1:1 | 0.00% | 0.0% |
| 2:1 | 0.00% | 0.0% |
| **4:1 (assumed)** | **0.97%** | 17.0% |
| 6:1 | 8.81% | 29.6% |
| 10:1 | 21.08% | 46.3% |
| 15:1 | 32.30% | 60.0% |
| 20:1 | 31.43% | 78.6% |

At the assumed 4:1 the model is within 1% of doing nothing; it becomes
worthwhile only around 10:1 or above. On test the chosen threshold costs 7,200
against 5,580 for flagging nothing, so `beats_trivial_strategy` is `false`.
Calibration error rose because the pooled out-of-fold calibration set runs at
~9.1% late while test runs at 2.28% - prevalence shift that cannot be fixed at
training time, making a recalibration trigger a required Stage 5 deliverable.

### SHAP global importance (top 5, exact for a linear model)

seller_state 16.6% | customer_state 15.4% | promised_days 14.4% |
product_category 9.5% | distance_km 9.1%

**Test results (real run):** `pytest -q` - **233 passed, 0 failed, in 8.18s**
(33 new this revision), warning-free.

A bug found in my own experiment: the first rolling sweep produced four pairs
of byte-identical rows because `prepare()` already dropped `purchase_month`, so
the "drop month" candidates were dropping a column that was already gone. The
ablation had measured nothing. Fixed with `apply_selection_exclusions=False`.

---

## Stage 4 - API (2026-12-05)

### What was built

A FastAPI service in five small modules, so that no single file has to be
trusted on reading:

* `app/schemas.py` - the request and response contracts. 19 purchase-time
  inputs, 7 features derived server-side, 4 cross-field validators, and no
  identifier field anywhere.
* `app/logging_config.py` - one line of JSON per event, with the six
  row-level identifier keys redacted on every record.
* `app/model_service.py` - loads the joblib artifact once at startup, scores
  a request, and ranks the top reasons by absolute SHAP contribution.
* `app/monitoring_store.py` - serves the committed aggregate JSON from
  `monitoring/outputs/`, caches on (mtime, size), and refuses any payload
  containing an identifier key.
* `app/main.py` - six routes, one CORS origin, four exception handlers.

Routes: `GET /health`, `POST /predict`, `GET /model/metrics`,
`GET /monitoring/drift`, `GET /monitoring/performance`,
`GET /monitoring/outputs`.

### Test results (real run)

`pytest -q` - **287 passed, 0 failed, in 10.05s**, 54 of them new in
`tests/test_api.py`. Two warnings remain and both come from inside installed
libraries (FastAPI importing a deprecated OpenTelemetry module; Starlette's
TestClient suggesting `httpx2`). The 26 warnings this project was raising
itself are gone.

### Live run against uvicorn on 127.0.0.1:8000 (real numbers)

| Call | Result |
|---|---|
| `GET /health` | 200, `model_loaded: true`, threshold 0.3374375203364963, 23 features |
| `POST /predict` (documented example order) | 200, `late_probability` 0.287092, `flagged` false |
| `GET /model/metrics` | 200, 22,704 bytes, 12 top-level keys |
| `GET /monitoring/outputs` | 200, model_metrics available, drift and performance not yet |
| `GET /monitoring/drift` | 503 naming `python -m monitoring.replay` |
| `POST /predict` with two bad fields | 422 listing all 13 field failures |
| `OPTIONS /predict` from `http://localhost:5173` | 200, origin echoed |
| `OPTIONS /predict` from `http://evil.example` | 400, no CORS header |

The top reasons for the example order were `customer_state` (RJ, +1.195),
`promised_days` (20.35 days, +0.339), `seller_state` (SP, +0.254),
`distance_km` (357 km, -0.216) and `n_items` (2, -0.144). The promise being
shorter than the training average pushes risk up; the moderate distance pulls
it down.

### Two deliberate gaps

`distance_km` and the seller-history features are optional and imputed when
absent. The API cannot compute them without shipping zip-level Olist records
(forbidden by the licence rules) or a point-in-time seller store (which would
be the exact leak `src/seller_history.py` prevents). A prediction made with
less information is preferable to one made with invented information.

### FastAPI telemetry

FastAPI 0.165 installs OpenTelemetry instrumentation by default. Reading the
installed source confirmed it exports nothing unless OTLP environment
variables or `FASTAPI_OTEL_AUTO_CONFIGURE=true` are set, so nothing was
leaving the process. It is disabled explicitly anyway, because its `logs`
channel records validation failures including exception text, which the
redaction in `app/logging_config.py` does not cover.

---

## Stage 5 - Monitoring (2026-12-05)

### What was built

Four modules under `monitoring/`:

* `drift.py` - PSI (numeric and categorical) and two-sample KS per feature,
  plus drift of the model's own score distribution. Nulls are their own bin.
* `performance.py` - calendar-month batching, label-delay handling, and each
  batch scored twice: complete and as-of.
* `triggers.py` - seven rules with published bounds and rationales, producing
  a verdict of none, investigate, recalibrate or retrain.
* `replay.py` - the orchestrator, writing `drift.json` and `performance.json`.

### Test results (real run)

`pytest -q` - **377 passed, 0 failed, in 10.53s**, 89 of them new in
`tests/test_monitoring.py`. The same two library-internal warnings as Stage 4.

### Drift by batch (real run, watchable features only)

| Batch | Orders | Worst feature | Max PSI | Major | Moderate | Score PSI | Mean score |
|---|---|---|---|---|---|---|---|
| 2018-04 | 6,798 | seller_past_late_rate | 0.740 | 2 | 2 | 0.150 | 0.1458 |
| 2018-05 | 6,749 | seller_past_late_rate | 0.820 | 2 | 4 | 0.149 | 0.1482 |
| 2018-06 | 6,096 | seller_past_late_rate | 0.799 | 4 | 2 | 0.032 | 0.1141 |
| 2018-07 | 6,156 | shipping_limit_gap_days | 0.566 | 4 | 2 | 0.276 | 0.1657 |
| 2018-08 | 6,351 | promised_days | 1.446 | 4 | 1 | 0.577 | 0.1797 |

### Performance by batch - complete view

| Batch | Late | Prev % | Mean pred % | PR-AUC | Lift | ECE | Pred/obs | Flag % |
|---|---|---|---|---|---|---|---|---|
| 2018-04 | 306 | 4.50 | 14.58 | 0.1411 | 3.134 | 0.1008 | 3.24 | 4.38 |
| 2018-05 | 443 | 6.56 | 14.82 | 0.1477 | 2.251 | 0.0826 | 2.26 | 4.56 |
| 2018-06 | 71 | 1.17 | 11.41 | 0.0295 | 2.533 | 0.1025 | 9.80 | 2.25 |
| 2018-07 | 208 | 3.38 | 16.57 | 0.0922 | 2.730 | 0.1319 | 4.90 | 7.67 |
| 2018-08 | 393 | 6.19 | 17.97 | 0.0759 | 1.226 | 0.1178 | 2.90 | 8.25 |

### Verdicts

April, May, June and July: **recalibrate**. August: **retrain**
(`ranking_below_floor`, lift 1.226 against a floor of 1.40). The on-duty and
hindsight verdicts were identical in all five months.

### The finding the replay produced

Olist tightened its delivery promises sharply over the replay window. Mean
`promised_days` ran 24.7 days in training, then 23.7, 22.9, 27.8, 19.7 and
**15.2** by August; `shipping_limit_gap_days` fell from 6.9 to 4.9 over the
same period.

`promised_days` is the model's third-strongest feature (14.4% of SHAP
importance). Its drift escalated month by month - stable in April (PSI 0.061),
moderate in May (0.184), major in June (0.263) and July (0.430), then 1.446 in
August - while ranking held at lift 2.3 to 2.7 through July and only collapsed
to 1.226 in August.

That single sequence demonstrates both halves of what drift monitoring is
worth, and they pull in opposite directions:

* drift in a top feature **preceded** the performance collapse by two months,
  which is the whole argument for watching features rather than waiting for
  labels;
* and major drift in June and July came with **no loss of ranking at all**,
  which is the argument against treating drift as proof of harm.

Score drift corroborated it independently and without labels: score PSI rose
from 0.032 in June to 0.276 in July to 0.577 in August.

### Calibration, as expected

The model over-predicts in every month, with predicted-over-observed from 2.26
to 9.80 (June: predicting 11.4% late when 1.17% were). ECE stayed between
0.083 and 0.132 against a recalibration bound of 0.05. This is the Stage 3
prevalence-shift finding reappearing exactly where it was predicted to, which
is why a recalibration trigger was promoted to a required deliverable.

### Label delay (real run, 32,150 replay orders)

Median 8.05 days from purchase to label, mean 9.82, p90 18.18, p99 35.01, max
143.41. 83.9% labelled within 15 days, 98.1% within 30, 99.9% within 60.

Consequently label coverage at the as-of cut-off was 98.8% or better in every
batch and the measured prevalence bias never exceeded 1.09 percentage points.
**The label-delay machinery changed no verdict in this replay.** It is tested
on synthetic batches where the bias is 50 percentage points, and it would
matter in a business with slower fulfilment, but on this dataset it earned
nothing and is not claimed to have.

### The deliberately shifted batch

Built from the 6,351 orders of August 2018 with five documented shifts. The
detector fired: 7 watchable features in the major band, max PSI 5.036
(`customer_state`), score PSI 2.275, verdict `investigate` with the
label-based rules correctly skipped because no target was invented for it.

### A bug in my own monitor, found by running it

The first run reported `purchase_month` as the worst-drifting feature in all
five batches at PSI 12 to 14 - an artefact of comparing one month against a
fifteen-month reference. It was not merely noise: it was `worst_feature` every
time, it inflated the major counts, and it made the shifted synthetic batch
look no worse than the ordinary month it was built from, hiding the signal
that batch exists to show. Fixed by flagging such features
`expected_by_construction` and excluding them from the summary and the rules
while still publishing their PSI.

---

## Stage 6 - React + TypeScript dashboard (2026-12-05)

### Node

Reported before anything was installed, per the project's rules:
`node --version` -> **v26.14.0**, `npm --version` -> **11.21.3**, installed at
`C:\Program Files\nodejs`. Nothing about that installation was changed and
no global package was installed.

### Install

Twenty packages, approved in advance by exact name, all pinned with
`--save-exact`:

* dependencies: react 19.3.1, react-dom 19.3.1, react-is 19.3.1,
  @tanstack/react-query 5.108.4, recharts 3.11.3
* devDependencies: vite 8.4.1, @vitejs/plugin-react 6.3.1, typescript 6.0.3,
  @types/react 19.3.3, @types/react-dom 19.3.0, @types/node 26.6.11,
  vitest 5.1.2, jsdom 31.0.1, @testing-library/react 16.3.3,
  @testing-library/dom 10.4.2, @testing-library/jest-dom 8.0.0,
  eslint 10.16.0, @eslint/js 10.0.1, typescript-eslint 8.74.0,
  eslint-plugin-react-hooks 7.1.1

`npm audit` -> **found 0 vulnerabilities**. `node_modules` is **165.8 MB**
across 15,429 files, against an estimate of 250-350 MB; `package-lock.json`
is 140.4 KB. Everything was installed inside `frontend/` only.

Two required peers were caught by querying the registry before installing
rather than after: `react-is` (required by recharts) and
`@testing-library/dom` (required by @testing-library/react). Both would have
produced unmet-peer warnings, and the second probably broken matchers.

### Test results (real run)

* `npx tsc --noEmit` - clean
* `npx eslint .` - clean, after fixing the two defects it found
* `npx vitest run` - **101 passed, 0 failed**
* `npx vite build` - succeeded, 675 modules, `dist/assets/index-*.js`
  759.06 kB (219.10 kB gzipped), built in 3.87s
* `pytest -q` re-run after the frontend work - **377 passed, 0 failed**

### Verified live against the running API

Both servers were started and the dashboard was driven in a browser:

| Check | Result |
|---|---|
| Health strip | `ok`, model loaded, threshold 0.3374, 23 features, all 3 outputs present |
| Model panel | test PR-AUC 0.0694, lift 3.05x, ECE 0.1173, "beats flagging nothing: no" |
| Drift panel | five batches, worst feature and score PSI per batch, set-aside table for purchase_month |
| Monitoring panel | mean lift 2.38x, worst 1.23x in 2018-08, worst calibration 9.80x in 2018-06 |
| `POST /predict` through CORS | 28.71%, matching the API's 0.287092 exactly |

### What the live run found that the tests did not

`promised_days` rendered as `20.354166666666668`. The API sends feature values
as strings because a value may be a number, a category or missing, and `str()`
is the one representation covering all three - so the formatting problem
belongs to the frontend. Fixed with `readableValue`, which trims numeric
strings to three decimals and passes category codes through untouched, with
six tests.

### What ESLint found that TypeScript did not

Two defects, both invisible to the type checker and both real:

1. `import.meta.env.VITE_API_BASE_URL` was `any`, because Vite's
   `ImportMetaEnv` has an index signature returning `any`, and that `any` was
   flowing into the exported `API_BASE_URL`.
2. `input.toString()` on a `Request` in the test helper would yield
   `"[object Object]"`, so a stubbed route would silently never match.

This is the concrete payoff of pinning TypeScript to 6.0.3 to keep
type-aware linting, and it appeared on the first run.

### A near-tie worth recording

Rendering the validation baselines revealed that LightGBM scored **0.14164**
and the shipped logistic regression **0.14161** on that window - a difference
of 0.00003. The single-window comparison that Stage 3 originally relied on
could not have separated them at all. The rolling-fold criterion that
replaced it (mean lift 1.956 against 1.877, better on 4 of 5 folds) is what
actually carried the signal.

---

## Stage 7 - CI and container (2026-12-05)

### What was added

* `Dockerfile` - two-stage build of the API image, `python:3.13.17-slim`,
  non-root user, `libgomp1` for LightGBM, HEALTHCHECK against `/health`
* `.dockerignore` - excludes `data/` above all, plus environments, the
  frontend, tests and docs
* `requirements-api.txt` - the serving subset of `requirements.txt`, ten
  packages instead of fourteen, with mlflow, shap, pytest and httpx dropped
* `.github/fixtures/example_order.json` - the synthetic order CI posts at the
  running container
* `.github/workflows/ci.yml` - rewritten from one job to three
* `tests/test_api.py` - `TestCiFixture`, four tests

### Test results (real run)

* `pytest -q` - **381 passed, 2 warnings, 10.69s** (377 before; the four new
  ones are `TestCiFixture`)
* the CI fixture was posted at the real app through `TestClient` before CI
  was written to depend on it: **HTTP 200, late_probability 0.287092**,
  identical to the figure the dashboard showed in Stage 6
* `.github/workflows/ci.yml` parses as YAML; jobs resolve to `python-tests`,
  `frontend` (matrix 22.22.2 and 26) and `container`
* `npm ci --dry-run` - lockfile and package.json agree, "up to date in 1s"
* the four npm scripts CI calls all exist, and `npm test` is `vitest run`,
  not the watcher

### What is NOT verified, and cannot be here

**The image has never been built.** Docker is not installed on this machine
and the rules forbid installing it, so the Dockerfile, the base image pin,
the apt install and the healthcheck are all unproven until the first push.
The most likely failure is the one the job was shaped around: a missing
system library that only appears on Linux.

Everything that could be checked without Docker was: the import graph of
`app/` and `src/` reaches only the ten packages in `requirements-api.txt`
(pandas, numpy, scipy, scikit-learn, joblib, lightgbm, fastapi, uvicorn,
pydantic and the standard library), the paths the Dockerfile copies match
what `src/config.py` computes from `PROJECT_ROOT`, and the model plus the
three monitoring JSON files total 162 KB, so the image is self-contained
with no volume and no download at startup.

### Two deprecation warnings, left alone

`pytest` reports two, both from inside FastAPI's own dependencies:
`opentelemetry._logs` is deprecated, and Starlette's TestClient wants
`httpx2`. Neither comes from this project's code and neither fails anything.
Fixing the second would mean changing a pinned dependency, which needs
approval and gains nothing today - recorded here so it is a known quantity
rather than a surprise later.

---

## Stage 8 - Documentation (2026-12-05)

### What was written

* `README.md` - rewritten from the Stage 1 placeholder. Leads with the result
  and with the fact that the model loses to doing nothing at the assumed
  costs; four screenshots; run instructions for the API, the dashboard and
  the container; the full CC BY-NC-SA 4.0 attribution block
* `docs/model_card.md` - 11 sections, every figure sourced
* `tests/test_docs.py` - 59 tests asserting the documents match the artifacts

### Test results (real run)

* `pytest -q` - **440 passed, 2 warnings, 10.77s** (381 before; the 59 new
  ones are `test_docs.py`)
* mutation check: one README figure changed to a wrong value made
  `TestHeadlineMetrics::test_test_pr_auc` fail and nothing else; the file was
  then restored byte-for-byte
* pre-copy scan - 94 files, nothing found

### Numbers the README now carries, and where each comes from

All from `monitoring/outputs/`, none typed from memory:

| Figure | Value | Source |
|---|---|---|
| Test PR-AUC | 0.06938 (0.05430-0.09377) | `model_metrics.json` |
| Test lift over no-skill | 3.05x | same |
| Beats flagging nothing | **false**, 1,620 worse | same |
| Saving at the assumed 4:1 | 0.97% | same |
| Saving at 10:1 | 21.08% | same |
| Selection | mean lift 1.956 vs 1.877, 4 of 5 folds | same |
| promised_days mean, train to 2018-08 | 24.68 -> 15.19 days | `drift.json` |
| promised_days PSI, 2018-08 | 1.4464 | same |
| Score PSI, 2018-08 | 0.5772 | same |
| Lift, 2018-04 to 2018-08 | 3.13x -> 1.23x | `performance.json` |
| Verdicts | recalibrate x4, retrain in 2018-08 | same |
| Labels known within 30 days | 98.13% | same |
| Synthetic batch | 7 major features, max PSI 5.036 | `drift.json` |

### The new tests caught the new README

The run instructions said "all 381 pass". That was true when the README was
drafted and false by the time `test_docs.py` existed, which is precisely the
decay the file was written to stop - so the count became self-checking rather
than merely corrected. `test_readme_quotes_the_real_python_test_count` reads
the collected count from the pytest session and asserts the README quotes it,
skipping on a partial run. The suite is **440**.

### The same mistake, twice, and the second half of it

The mutation check corrupted the README in two ways, and only one was found
at the time.

`Get-Content -Raw` on Windows PowerShell 5.1 assumes the ANSI code page when
a file has no BOM, and `Set-Content -Encoding utf8` writes one. So the round
trip (a) added a BOM and stripped the trailing newline, and (b) read the
three UTF-8 bytes of each `->` arrow as three Windows-1252 characters and
wrote them back as nine bytes. The BOM was spotted because a failing
assertion printed the file. The mangled arrows were not, and survived into
the finished README - two lines of visible gibberish in the most-read
document in the repository.

The restore check could not catch either: it compared the corrupted read
against itself. Nor could any of the other 49 tests, because every figure
they assert is ASCII and all of them passed against a visibly broken file.

Found on a read-through of the finished README. `TestEncoding` now asserts,
for the README, the model card and the screenshot sheet: no double-encoded
sequences, no BOM, and a trailing newline. The README is now pure ASCII.

The lesson is narrower than "be careful": a verification step is code too,
and this one had no test. The check that was supposed to prove the file
survived was the thing that broke it.

### A mistake made and corrected in this stage

The mutation check was run with PowerShell's `Set-Content -Encoding utf8`,
which on Windows PowerShell 5.1 writes UTF-8 **with** a byte-order mark. The
README came back from the round trip byte-identical in content but with a BOM
prepended and its trailing newline removed - and the comparison used to
confirm the restore could not see either, because `Get-Content -Raw` strips
the BOM on read.

It was caught only because the failing assertion printed the file's contents
and the `\ufeff` was visible in the message. Both were fixed by rewriting the
file through `System.IO.File.WriteAllText` with `UTF8Encoding($false)`.

Worth recording because the verification step was the thing that introduced
the defect, and the check that was supposed to confirm the restore was blind
to exactly the kind of damage it caused.

### Stage 8 closes the build

Eight stages, all handed off and reviewed. Final state:

* **456 Python tests**, **101 frontend tests**
* 3 CI jobs: Python, frontend on Node 22.22.2 and 26, container build-run-check
* No Olist row committed anywhere; every fixture synthetic; everything under
  `monitoring/outputs/` and `docs/` aggregate-only
* Containerized with CI. Not deployed, and the README does not say otherwise.

---

## Stage 8a - Licence (2026-12-05)

### What was added

* `LICENSE` - CC BY-NC-SA 4.0 by name and URL, with a component-by-component
  breakdown, the reasoning against a permissive licence, a plain-words
  may/must/may-not summary, and a no-warranty notice
* `README.md` - a "Licence, and what this project is for" section placed
  immediately before the closing author note, stating plainly that this is a
  personal portfolio project not available for commercial use
* `docs/model_card.md` - section 11 extended to cover the repository, not
  only the data
* `tests/test_docs.py` - `TestRepositoryLicence`, 10 tests

### The choice

CC BY-NC-SA 4.0 across the whole repository, matching the dataset. MIT was
rejected: it grants commercial use, and the model artifact, the monitoring
outputs and the documentation figures are all derived from NonCommercial
data, so that permission is not the author's to give.

The split option - MIT for code, CC for artifacts - was also rejected,
because the boundary is genuinely unclear (is a feature module that encodes
decisions taken by looking at the data a derivative of it?) and a reader
should not have to adjudicate that to know what they may do.

The full legal text is referenced by URL rather than transcribed. A licence
that drifts from the real one by a clause is worse than a link.

### Test results (real run)

* `pytest -q` - **453 passed, 2 warnings, 10.85s** (440 before; 13 new -
  10 licence tests plus 3 more from adding LICENSE to the encoding sweep)
* the count test failed first, as designed, and was resolved by correcting
  the README rather than by relaxing the assertion

---

## Stage 7a - Node floor corrected after a red CI run (2026-12-05)

### The failure

First push: `Dashboard (Node 22.12)` failed. The job was added to catch
exactly this, and it did.

`engines.node` said `>=22.12.0`, which was **Vite's** floor adopted as the
project's floor without checking the rest of the tree. Seventeen installed
packages exclude 22.12. The binding constraints are jsdom 31.0.1 and
w3c-xmlserializer 6.0.0, both `^22.22.2 || ^24.15.0 || >=26.0.0`.

### How the real floor was found (real run)

Every `engines.node` in `frontend/node_modules` - 157 valid ranges - was run
through the semver library already installed in the project, against a
ladder of candidate versions:

| Node | Satisfies everything? | Blocked by |
|---|---|---|
| 22.12.0 | no | `@eslint/*`, jsdom, undici (+13) |
| 22.19.0 | no | jsdom, w3c-xmlserializer |
| 22.22.1 | no | jsdom, w3c-xmlserializer |
| **22.22.2** | **yes** | |
| 23.11.0 | no | `@eslint/*`, jsdom (+14) |
| 24.14.0 | no | jsdom, w3c-xmlserializer |
| **24.15.0** | **yes** | |
| 25.0.0 | no | jsdom, vitest, w3c-xmlserializer |
| **26.0.0** | **yes** | |

Node 23 and 25 are excluded outright, so a corrected floor of `>=22.22.2`
would still have been a false claim. The field is now the full set.

### Changed

* `frontend/package.json` - `engines.node` is now
  `^22.22.2 || ^24.15.0 || >=26.0.0`
* `frontend/package-lock.json` - the root `engines` copy, which `npm ci`
  compares against `package.json` and fails on if they differ. Missing this
  would have caused a second red build while fixing the first
* `.github/workflows/ci.yml` - matrix is now `["22.22.2", "26"]`
* `README.md` - quotes the range instead of claiming a floor
* `tests/test_docs.py` - `TestNodeVersionClaim`, 3 tests

### Test results (real run)

* `pytest -q` - **456 passed, 2 warnings, 10.04s** (453 before)
* `npm ci --dry-run` - "up to date", lockfile and package.json agree again
* `npm run typecheck` - clean
* `npm run lint` - clean
* `npm test` - **101 passed** (5 files)
* `npm run build` - 675 modules, built in 388ms

### Verified on the next push - CI run #2, all green

Run #2 on commit `bd2ae3c`, **success in 1m 4s**:

| Job | Result |
|---|---|
| Python tests | passed, 49s |
| Dashboard (Node 22.22.2) | **passed, 23s** |
| Dashboard (Node 26) | passed, 30s |
| API container | **passed, 1m 0s** |

Two claims that had never been tested anywhere are now tested:

**Node 22.22.2 runs this project.** The floor was derived from the
dependency graph rather than observed, and the derivation held.

**The container builds and works.** The image had never been built on any
machine. On its first build it came up, answered `/health` with the model
loaded, and returned a probability for a real `POST /predict` - the steps
that assert those both `exit 1` on failure, so a green job is the evidence.
`libgomp1` was the right call: without it the container would have started,
listened, and failed to load the model.

### One warning, now fixed

`Node.js 20 is deprecated. The following actions target Node.js 20 but are
being forced to run on Node.js 24: actions/checkout@v4.`

Nothing was broken: GitHub already forces it onto Node 24, which is why the
run was green. But a deprecation warning is a dated promise of a future
failure - that job stops the day Node 20 support leaves the runners.

`actions/checkout` bumped v4 to v5 in all three jobs.
`actions/setup-python@v5` and `actions/setup-node@v4` were **not** bumped:
GitHub flagged neither, so they already run on a supported Node, and
changing an action nobody complained about is how a green pipeline turns
red for no reason.

---
