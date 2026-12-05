# Olist late-delivery monitor

Predict at **purchase time** whether a Brazilian e-commerce order will arrive
later than the date promised to the customer at checkout - then serve that
model through an API and watch it for drift until it tells you to retrain.

The interesting result is not the model. It is what the monitoring caught:
**Olist tightened its delivery promises from a mean of 24.7 days to 15.2 over
five months, and the model's ranking collapsed from 3.13x to 1.23x lift.**
The drift was visible two months before the damage was.

![The model, and what it honestly achieves](docs/images/01-overview-health-and-model.png)

> Every number in this README comes from a run: the tables carry figures as
> measured, and the prose rounds only for readability. Nothing is invented or
> carried over from a previous version, and `tests/test_docs.py` fails the
> build if a figure here stops matching the artifacts. The model is
> **containerized with CI**; it is **not deployed** anywhere.

---

## The headline, including the unflattering half

On a test window scored once, after every choice was frozen:

| | |
|---|---|
| Test PR-AUC | **0.06938** (95% CI 0.05430 to 0.09377) |
| No-skill floor (prevalence) | 0.02277 |
| **Lift over no-skill** | **3.05x** |
| ROC-AUC | 0.71282 |
| Expected calibration error | 0.11726 |
| **Beats flagging nothing, at the assumed costs?** | **No** |

That last row is the honest one. At the costs this project assumes - a miss
worth 20, a false alarm worth 5 - flagging nothing costs 5,580 on the test
window and the model costs 7,200. It is **1,620 worse than doing nothing**.

Those costs are invented, because Olist publishes none. So rather than pick a
number and hide behind it, the project reports how the answer depends on it:

| Cost ratio (miss : false alarm) | Saving vs the best do-nothing strategy |
|---|---|
| 2:1 | 0% |
| **4:1 (assumed)** | **0.97%** |
| 6:1 | 8.81% |
| 10:1 | 21.08% |
| 15:1 | 32.30% |
| 20:1 | 31.43% |
| 50:1 | 9.33% |

The model becomes clearly worthwhile around 10:1 and peaks near 15:1. It falls
away again after that, which is not the model getting worse: from 20:1 onwards
a miss is so expensive that *flagging every order* becomes the best trivial
strategy (12,798 against 14,980 for flagging nothing), and the bar the model
has to clear rises with it.

Whether a missed late delivery really costs ten needless warnings is a
business question, and this project does not pretend to answer it. A single
expected-cost figure would have concealed the whole shape.

![Saving against do-nothing, as the assumed cost ratio varies](docs/images/02-cost-ratio-sensitivity.png)

---

## What the monitoring found

Five monthly batches after the training cut-off, 32,150 orders, scored by the
frozen artifact with **nothing refitted at any point**.

| Batch | `promised_days` PSI | Mean promised days | Score PSI | Lift | Verdict |
|---|---|---|---|---|---|
| 2018-04 | 0.061 | 23.68 | 0.150 | 3.13x | recalibrate |
| 2018-05 | 0.184 | 22.89 | 0.149 | 2.25x | recalibrate |
| 2018-06 | 0.263 | 27.77 | 0.032 | 2.53x | recalibrate |
| 2018-07 | 0.430 | 19.69 | 0.276 | 2.73x | recalibrate |
| 2018-08 | **1.446** | **15.19** | **0.577** | **1.23x** | **retrain** |

The training reference mean was 24.68 days. `promised_days` is the model's
third-strongest feature, and Olist cut it by more than nine days.

![Feature and score drift, by month](docs/images/07-drift-over-time.png)

One thing to read carefully in that chart: its blue line and its `MAX PSI`
column track the *worst* feature in each batch, which is
`seller_past_late_rate` until July. The table above follows `promised_days`
instead - not because it drifted most, but because it is the feature that
drifted **and** mattered, being third by SHAP importance. A feature can drift
hard without harming anything, which is the next point.

This replay makes both halves of the case for drift monitoring, and they cut
in opposite directions:

- **Drift came first.** `promised_days` entered the major band in June, two
  months before lift collapsed. Score PSI crossed 0.25 in July - and score
  drift needs **no labels at all**, so it is available the moment predictions
  are made, long before any outcome is known.
- **Drift is not proof of harm.** June and July each had four features in the
  major band while lift sat at 2.5x and 2.7x, above the training mean.
  Treating drift alone as a retrain trigger would have caused two needless
  retrains.

That is why the rules keep **recalibrate** and **retrain** apart rather than
raising one alarm:

![The seven rules and what each watches](docs/images/13-trigger-rules.png)

April through July the ranking was intact and only the score-to-probability
mapping had gone stale, so the verdict is recalibrate. August is the one month
where ranking itself failed, and the verdict changes to retrain.

![Predicted against observed late rate, every month](docs/images/11-calibration-predicted-vs-observed.png)

The detector was also shown to fire: a synthetic batch built from 2018-08 with
five documented shifts produced 7 major features, a max PSI of 5.036 and a
score PSI of 2.275. A drift detector that is never seen firing is an untested
alarm.

---

## Scoring one order

`POST /predict` returns a calibrated probability, the decision at the stored
threshold, exact SHAP reasons, and the caveats that apply to every prediction.

The dashboard's form is every field the API accepts, and nothing else. Three
are optional - `distance_km` and the two seller-history fields - because the
API cannot compute them: it holds no zip-to-coordinates table, since shipping
one would mean redistributing zip-level Olist records. Left blank, the model
imputes them, which is a prediction made with less information rather than
one made with invented information.

![The example order, as the dashboard pre-fills it](docs/images/14-score-an-order-form.png)

The order shown is **invented**, not a row from the dataset - the same example
the OpenAPI schema carries and CI posts at the container. Submitting it
returns 28.71%, which matches the API's raw `0.287092` exactly:

![The result, with exact SHAP reasons and the standing caveats](docs/images/15-prediction-and-reasons.png)

The reasons are exact rather than sampled: for a linear model, a feature's
SHAP value is its coefficient times the feature's distance from the mean. They
are ranked by **absolute** contribution, because a strong reason an order will
arrive on time is as informative as a strong reason it will be late.

No identifier appears anywhere in the request or the response. The schema
defines none, so there is nowhere to put an `order_id` even by accident.

---

## Predicting at purchase time, and the leakage guard

Knowing a parcel is late once it is already with the carrier is nearly
useless - the promise has been made and the customer is already waiting.
Scoring at checkout is what makes action possible: warn the customer, pick a
different seller, or change the promise.

That constraint is the hard part, and it is enforced in code rather than by
discipline. The Olist tables are full of columns recorded days after purchase:
carrier handoff, delivery dates, review scores, payment rows, `order_status`
itself. Any one of them would make this model look excellent offline and
worthless in production.

`src/leakage.py` blocks them three ways - by name, by substring pattern, and
by an allowlist gate that rejects anything not explicitly permitted - and
`tests/test_leakage.py` **fails the build** if a forbidden column reaches the
feature matrix. The optional seller-history features use only orders delivered
strictly before the purchase timestamp, with their own test proving no future
order contributes.

---

## How it was evaluated

Time-based splits on purchase timestamp. Nothing is shuffled anywhere.

| Split | Orders | Late | Late rate | Window |
|---|---|---|---|---|
| train | 64,320 | 5,113 | 7.95% | 2016-09-15 to 2018-03-31 |
| validation | 13,547 | 749 | 5.53% | 2018-04-01 to 2018-05-31 |
| test | 12,252 | 279 | 2.28% | 2018-06-01 to 2018-07-31 |
| held out entirely | 6,351 | 393 | 6.19% | 2018-08-01 to 2018-08-29 |

The late rate falls 7.95% to 5.53% to 2.28% across consecutive periods. That is
the central difficulty of this dataset: **PR-AUC cannot be compared between
windows with different prevalence**, so every cross-period comparison here uses
lift over the no-skill floor instead.

Model selection used rolling-origin cross-validation inside the training
window - five folds, criterion mean lift, worst fold as tie-breaker. The
logistic regression beat LightGBM on **mean lift 1.956 against 1.877, better
on 4 of 5 folds**. On the single validation window the two are tied to within
0.00003 PR-AUC, which is exactly why the decision rested on five folds and not
on one.

![Rolling-origin folds and the time-based splits](docs/images/05-fold-selection-and-splits.png)

Full reasoning, written before any result was seen, is in
[docs/decisions.md](docs/decisions.md). The model card is
[docs/model_card.md](docs/model_card.md).

---

## Running it

Python 3.13 and Node `^22.22.2 || ^24.15.0 || >=26.0.0` - the dependency
tree excludes Node 23 and 25, so the range is spelled out rather than given
as a floor. Everything binds to localhost.

**1. Create the environment and install:**

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Run the tests** - all 456 pass without the Olist data, because every
fixture is synthetic:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

**3. Start the API:**

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Interactive docs at <http://127.0.0.1:8000/docs>.

**4. Start the dashboard** in a second terminal:

```powershell
npm --prefix frontend ci
```

```powershell
npm --prefix frontend run dev
```

Then open <http://localhost:5173>. The dev server must have port 5173: the API
allows exactly that one CORS origin, so Vite is configured with
`strictPort: true` to fail rather than silently move to 5174.

### Rebuilding everything from the raw data

Only needed if you want to retrain. Download the dataset manually into
`data/raw/` first - there is no Kaggle API call anywhere in this project.

```powershell
.venv\Scripts\python.exe -m src.build_dataset
```

```powershell
.venv\Scripts\python.exe -m src.train
```

```powershell
.venv\Scripts\python.exe -m monitoring.replay
```

### The container

```powershell
docker build -t olist-late-delivery-api .
```

```powershell
docker run --rm -p 127.0.0.1:8000:8000 olist-late-delivery-api
```

The image serves the API only, carries the model and the monitoring outputs
(162 KB in total, so no volume and no download at startup), and runs as a
non-root user. It publishes on the host's loopback only.

**This image has never been built on the machine that wrote it** - Docker is
not installed there. GitHub Actions builds it on every push, runs it, waits
for `/health`, checks that the model actually loaded, and posts a real order
through it. That is the only evidence it works, and it is why this README says
*containerized*, not *deployed*.

---

## What is in the repository

| Path | What it holds |
|---|---|
| `src/` | data build, geo distance, leakage guard, splits, CV, features, training, metrics |
| `app/` | FastAPI service: `/health`, `/predict`, three read-only monitoring endpoints |
| `monitoring/` | PSI and KS drift, rolling performance with label delay, trigger rules, the replay |
| `frontend/` | React 19 + TypeScript dashboard (Vite, strict mode, TanStack Query, Recharts) |
| `tests/` | 456 Python tests, all runnable without the dataset |
| `docs/` | decisions, model card, data-quality report, stage log, screenshots |
| `.github/` | the three-job CI pipeline and its synthetic fixture |

**Tests:** 456 Python, 101 frontend. CI runs the Python suite, the frontend
suite on Node 22.22.2 and 26, and the container build-run-healthcheck, on every
push.

---

## Known limitations

1. **Undelivered orders are invisible.** The target only exists for orders that
   arrived, so 2,963 excluded orders - every cancellation among them - are
   absent from both training and the replay. A parcel that never arrives is
   arguably the worst outcome there is, and this model cannot see it.
2. **The costs are invented placeholders.** Everything downstream of the
   threshold inherits that assumption.
3. **Geography carries 32% of the model's weight.** `seller_state` and
   `customer_state` are the two strongest features. The model is substantially
   learning that some regions are harder to deliver to - true, and also a
   reason it will be systematically more pessimistic about remote and poorer
   areas. Used to warn customers earlier that is helpful; used to rank or
   restrict service it would penalise people for where they live.
4. **The label-delay machinery changed no verdict here.** Olist delivers fast
   enough that 98.13% of outcomes were known within 30 days, so the on-duty and
   hindsight views agreed in all five months. The code is correct and tested,
   and it earned nothing in this particular replay. Saying otherwise would be
   false.
5. **Replay is a simulation.** Clean calendar months of a static dataset, with
   none of the late-arriving rows, pipeline faults or schema changes that real
   monitoring faces.
6. **2016-2018 Brazil, one marketplace.** Nothing here transfers anywhere else.

More, with the reasoning, in [docs/model_card.md](docs/model_card.md).

---

## Data and licence attribution

This project uses the **Brazilian E-Commerce Public Dataset by Olist**,
published on Kaggle at
<https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce> (approximately
100,000 orders placed between 2016 and 2018).

The dataset is licensed under **Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**:
<https://creativecommons.org/licenses/by-nc-sa/4.0/>

**Changes made to the data:** the separate tables (orders, order items,
customers, sellers, products, geolocation, payments, reviews and the
category-name translation file) were joined into a single row per order; the
data was filtered to delivered orders only (99,441 orders in, 96,470 kept -
2,963 not delivered and 8 delivered with no delivery date recorded); and
features were engineered from the remaining columns, including a haversine
seller-to-customer distance, a promised-delivery-days field, and
point-in-time seller history.

**This project is for educational, non-commercial use only.** The licence
applies to the model as well as the data.

No row of the Olist dataset is included in this repository. `data/` is
gitignored, the dataset must be downloaded manually into `data/raw/`, every
test fixture is synthetic, and everything committed under
`monitoring/outputs/` and `docs/` - the screenshots included - is
aggregate-only, with no order, customer or seller identifiers. The example
order shown in the dashboard and used by CI is invented, not a dataset row.

### Getting the data

Nine CSV files, downloaded manually from the Kaggle link above (no API, no
credentials), placed directly in `data/raw/`:

```
olist_orders_dataset.csv            olist_products_dataset.csv
olist_order_items_dataset.csv       olist_geolocation_dataset.csv
olist_customers_dataset.csv         olist_order_payments_dataset.csv
olist_sellers_dataset.csv           olist_order_reviews_dataset.csv
product_category_name_translation.csv
```

---

## Licence, and what this project is for

**This is a personal portfolio project, built to learn from and to be read.
It is not a product, it is not maintained for anyone else's use, and it is
not available for commercial use by anybody.**

The whole repository is licensed **CC BY-NC-SA 4.0** - the same licence as
the data it is built on. The full terms are in [LICENSE](LICENSE) and the
authoritative text is at
<https://creativecommons.org/licenses/by-nc-sa/4.0/>.

### Why that licence, rather than MIT

The Olist dataset is CC BY-NC-SA 4.0, and **NonCommercial** and
**ShareAlike** follow the work downstream. The trained model in `models/`,
the monitoring outputs in `monitoring/outputs/` and every figure in `docs/`
are derived from that data.

A permissive licence would have been the wrong choice, not just a loose one.
MIT grants commercial use - and that is a permission this project is not in
a position to give for anything derived from NonCommercial data. Matching
the data's own licence leaves no component with unclear terms.

### What that means in practice

| | |
|---|---|
| **You may** | read it, run it, fork it, modify it, learn or teach from it, cite it, and share your changes |
| **You must** | give attribution to this project and to the Olist dataset, say what you changed, and license anything built from it under CC BY-NC-SA 4.0 as well |
| **You may not** | use it commercially - including a business using it internally, selling it, or building a paid product or service on it |

The dataset itself is **not** in this repository and is not covered by the
licence above: `data/` is gitignored and each user downloads the CSV files
from Kaggle themselves, under Olist's own terms. Third-party dependencies
keep their own licences.

**No warranty, and explicitly not fit for any real logistics, commercial or
customer-facing decision.** On its own test window this model does not beat
flagging nothing, at the costs the project assumes. Do not deploy it.

## A note on how this was built

Built with assistance from Claude Code (Anthropic); I designed the approach,
reviewed and tested the code, and can explain each part.

The reasoning behind every decision - including the ones that were later
revised, and why - is recorded in [docs/decisions.md](docs/decisions.md), and
the stage-by-stage build log with the real numbers from each run is in
[docs/stage_log.md](docs/stage_log.md).
