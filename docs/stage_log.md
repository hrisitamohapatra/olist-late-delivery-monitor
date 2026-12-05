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
