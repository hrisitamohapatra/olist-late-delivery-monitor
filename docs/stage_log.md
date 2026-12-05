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
