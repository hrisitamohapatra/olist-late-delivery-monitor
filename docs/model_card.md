# Model card: Olist late-delivery risk

Every number in this card comes from a real run. The source for each is named
so it can be checked: `monitoring/outputs/model_metrics.json` for evaluation,
`monitoring/outputs/drift.json` and `performance.json` for monitoring,
`models/late_delivery_model.meta.json` for the artifact, and
`docs/data_quality.md` for the data build.

Artifact trained **2026-12-05T15:10:39**. If you retrain, this card is stale
until you regenerate it.

---

## 1. Model details

| | |
|---|---|
| **Task** | Binary classification: will this order arrive after its promised date? |
| **Decision point** | The moment of purchase, before anything ships |
| **Type** | Logistic regression with balanced class weights, inside a scikit-learn pipeline (median impute + standardise for numerics, one-hot for categoricals) |
| **Calibration** | Platt scaling fitted on pooled out-of-fold predictions from 5 rolling folds. No validation data was used to fit it |
| **Features** | 23, all knowable at purchase time |
| **Artifact** | `models/late_delivery_model.joblib`, 0.007 MB |
| **Primary metric** | PR-AUC, with lift over the no-skill floor for comparisons across periods |
| **Threshold** | 0.3374, chosen on validation by expected cost |
| **Framework** | scikit-learn 1.9.1, Python 3.13 |

### Why a linear model

Stage 3 committed in advance to shipping the logistic baseline unless a
boosted model beat it on rolling-origin cross-validation. LightGBM did not:
**mean lift 1.877 against 1.956**, better on only 1 of 5 folds. On the single
validation window the two are tied to within 0.00003 PR-AUC (0.14164 against
0.14161), which is precisely why the decision rested on five folds rather than
one.

The linear model also makes the explanation exact rather than approximate. For
a linear model the SHAP value of a feature is its coefficient times the
feature's distance from the mean, so `/predict` returns true attributions and
not a sampled estimate.

---

## 2. Intended use

**Intended:** a portfolio and teaching artifact demonstrating leakage control,
time-based evaluation, cost-sensitive thresholding, calibration and drift
monitoring on a public dataset.

**Not intended, and not fit for:**

* any real logistics or customer-facing decision
* any commercial use whatsoever - the training data is licensed CC BY-NC-SA 4.0
* any population other than Brazilian Olist marketplace orders from 2016-2018
* any decision about an individual customer, seller or courier

The model does not beat "flag nothing" on the test window at the costs this
project assumes. That is stated here and in the API's response to every single
prediction, not buried in a limitations section.

---

## 3. Training data

**Brazilian E-Commerce Public Dataset by Olist**, from Kaggle
(<https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>), licensed
**CC BY-NC-SA 4.0**
(<https://creativecommons.org/licenses/by-nc-sa/4.0/>). No row of it is
redistributed in this repository.

### What was excluded, and how many

From 99,441 orders:

| Reason | Orders |
|---|---|
| Not delivered (shipped, canceled, unavailable, invoiced, processing, created, approved) | 2,963 |
| Delivered but no delivery date recorded | 8 |
| **Kept for modelling** | **96,470** |

Of those, 6,534 were late: an overall rate of **6.77%**.

The target exists only for delivered orders, which is a real limitation rather
than a technicality - see section 7.

### Target

`late = order_delivered_customer_date > order_estimated_delivery_date`, on
delivered orders only.

### Splits

Time-based on purchase timestamp, no shuffling. Nothing is shuffled anywhere
in this project: a random split would let the model learn from the future.

| Split | Orders | Late | Late rate | Window |
|---|---|---|---|---|
| train | 64,320 | 5,113 | 7.95% | 2016-09-15 to 2018-03-31 |
| validation | 13,547 | 749 | 5.53% | 2018-04-01 to 2018-05-31 |
| test | 12,252 | 279 | 2.28% | 2018-06-01 to 2018-07-31 |
| held out of training entirely | 6,351 | 393 | 6.19% | 2018-08-01 to 2018-08-29 |

The late rate moves from 7.95% to 5.53% to 2.28% across consecutive periods.
That is not noise, and it is the single most important fact about this
dataset: **PR-AUC is not comparable between windows with different
prevalence**, which is why every cross-period comparison in this project uses
lift over the no-skill floor instead.

---

## 4. Features, and what is deliberately absent

All 23 are knowable at purchase time:

* **Location** - customer and seller zip prefix and state, haversine distance
  between them
* **Product** - category, weight, length, height, width, derived volume
* **Order** - item count, seller count, price total, freight total, freight
  ratio
* **The promise** - promised days (estimated delivery minus purchase),
  shipping-limit gap
* **Timing** - purchase hour, weekday, month
* **Seller history** - past order count and past late rate, computed strictly
  from orders delivered **before** this order's purchase timestamp

### The leakage rules, enforced in code

The Olist tables contain columns recorded days after purchase. Any of them
would make this model look excellent offline and useless in production:
carrier handoff date, delivery dates, review score and timing, payment rows,
and `order_status` itself.

`src/leakage.py` blocks them by name, by substring pattern, and by an
allowlist gate that rejects anything not explicitly permitted.
`tests/test_leakage.py` fails the build if a forbidden column reaches the
feature matrix. The seller-history features have their own test proving no
future order contributes to a past rate.

### What the model leans on

Share of total mean absolute SHAP value:

| Feature | Share |
|---|---|
| seller_state | 16.58% |
| customer_state | 15.35% |
| promised_days | 14.37% |
| product_category | 9.47% |
| distance_km | 9.12% |
| customer_zip_prefix | 6.23% |
| seller_zip_prefix | 5.73% |
| seller_past_late_rate | 4.66% |
| seller_past_order_count | 4.28% |

Geography and the promise itself carry most of the signal. `promised_days`
being third matters for section 6: it is the feature that drifted hardest.

---

## 5. Evaluation

The test window was scored **once**, after every choice was frozen. Intervals
are 95% bootstrap, 1,000 resamples.

### Test (2018-06 to 2018-07, 12,252 orders, 2.28% late)

| Metric | Value |
|---|---|
| PR-AUC | **0.06938** (0.05430 to 0.09377) |
| No-skill floor | 0.02277 |
| **Lift over no-skill** | **3.05x** |
| ROC-AUC | 0.71282 (0.68305 to 0.74164) |
| Brier | 0.04136 |
| Expected calibration error | 0.11726 |

At the 0.3374 threshold: precision 0.094, recall 0.204, flag rate 4.97%
(57 true positives, 552 false positives, 222 missed).

### Validation (2018-04 to 2018-05, 13,547 orders, 5.53% late)

| Metric | Value |
|---|---|
| PR-AUC | 0.14161 (0.12621 to 0.15888) |
| Lift over no-skill | 2.56x |
| ROC-AUC | 0.74089 |
| Expected calibration error | 0.09172 |

### Baselines, on validation

| | PR-AUC |
|---|---|
| Majority class (the prevalence floor) | 0.05529 |
| LightGBM, not selected | 0.14164 |
| This model, before calibration | 0.14161 |
| **This model, calibrated** | **0.14161** |

The last two are identical rather than merely close, because Platt scaling is
monotone and PR-AUC depends only on the ranking. Calibration cannot change it,
and anyone reporting an improvement there has made a mistake.

---

## 6. The honest part

### It does not beat doing nothing

At the assumed costs, on the test window, flagging nothing costs 5,580 and
this model costs 7,200 - **1,620 worse**. `beats_trivial_strategy: false`.

The costs are **invented placeholders**: a miss costs 20, a false alarm costs
5, a ratio of 4:1. Olist publishes nothing about the real cost of a late
delivery, so no currency saving is claimed anywhere in this project.

Because the costs are assumed, the sensible thing is to report how the answer
depends on them:

| Cost ratio (miss : false alarm) | Saving against the best do-nothing strategy |
|---|---|
| 1:1 | 0% (the model flags nothing) |
| 2:1 | 0% |
| **4:1 (assumed)** | **0.97%** |
| 6:1 | 8.81% |
| 10:1 | 21.08% |
| 15:1 | 32.30% |
| 20:1 | 31.43% |
| 50:1 | 9.33% |

The model becomes clearly worthwhile somewhere around 10:1. Whether a missed
late delivery really costs ten times a needless warning is a business
question, not a modelling one, and this project does not pretend to answer it.

A single expected-cost number would have hidden all of this.

### The probabilities read high

ECE is 0.11726 on test against 0.09172 on validation. The calibrator was
fitted on pooled out-of-fold predictions spanning periods that averaged about
9.1% late; the test window ran at 2.28%. When prevalence falls that far, a
calibrator trained on the busier period over-predicts.

**The ranking survived the shift and the probabilities did not.** That is the
distinction the whole monitoring stage is built around, and it is why the
trigger rules keep "recalibrate" and "retrain" apart.

---

## 7. Monitoring, and what it found

Five monthly batches from 2018-04 to 2018-08, 32,150 orders, scored by the
frozen artifact. **Nothing was refitted at any point** in the replay.

### Olist tightened its delivery promises, and the model broke

| Batch | promised_days PSI | mean promised days | score PSI | lift | verdict |
|---|---|---|---|---|---|
| 2018-04 | 0.061 | 23.68 | 0.150 | 3.13x | recalibrate |
| 2018-05 | 0.184 | 22.89 | 0.149 | 2.25x | recalibrate |
| 2018-06 | 0.263 | 27.77 | 0.032 | 2.53x | recalibrate |
| 2018-07 | 0.430 | 19.69 | 0.276 | 2.73x | recalibrate |
| 2018-08 | **1.446** | **15.19** | **0.577** | **1.23x** | **retrain** |

Reference mean was 24.68 days. By August the promise had tightened to 15.19 -
and `promised_days` is the model's third-strongest feature.

This replay demonstrates both halves of the argument for drift monitoring, and
they point in opposite directions:

* **Drift preceded the failure.** `promised_days` crossed into the major band
  in June, two months before lift collapsed. Score PSI - which needs no labels
  at all, and so is available immediately - crossed 0.25 in July, a month
  ahead.
* **Drift is not proof of harm.** June and July both carried four features in
  the major band while lift stayed between 2.5x and 2.7x, comfortably above
  the training mean. Treating drift alone as a retrain signal would have
  triggered two needless retrains.

### Verdicts

April through July: **recalibrate** - the ranking held and the
score-to-probability mapping went stale. August: **retrain** - lift fell to
1.226, below the 1.40 floor.

The on-duty view (only labels that had arrived 30 days later) and the
hindsight view (every label) agreed in all five months.

### The detector was shown to fire

A drift detector that never fires is an untested alarm. A synthetic batch was
built from 2018-08 with five documented shifts (distance tripled, promise cut
by 5 days, freight x1.5, weight x2.5, 60% of customer states reassigned). The
detector fired: 7 watchable features in the major band, max PSI **5.036**
(`customer_state`), score PSI **2.275**. No target was invented for it, so only
the label-free rules were evaluated - the rest are correctly reported as
skipped.

### Label delay: correct, and it earned nothing here

An order's outcome is known only at delivery, so recent batches are the least
labelled - and early labels belong disproportionately to **fast** deliveries,
which flatters the model. Every batch is therefore reported twice.

Measured over the replay window: median delay **8.05 days**, mean 9.82, p90
18.18, and **98.13% of outcomes known within 30 days**. Coverage reached
98.75% or better in every batch, and the prevalence bias never exceeded 1.09
percentage points.

So the machinery changed no verdict in this replay. It is still correct, still
tested, and would matter in a business with slower fulfilment - but claiming
it made a difference here would be false, so this card says it did not.

---

## 8. Limitations

1. **Undelivered orders are invisible.** The target only exists for orders that
   arrived, so 2,963 excluded orders - including every cancellation - are
   absent from training *and* from the replay. A never-delivered order is
   arguably the worst outcome for a customer, and this model cannot see it.
2. **The costs are invented.** Everything downstream of the threshold inherits
   that assumption.
3. **2016-2018 Brazil, one marketplace.** Logistics, geography and seller mix
   have all changed; nothing here transfers.
4. **Geography dominates.** `seller_state` and `customer_state` together carry
   32% of the model's weight. The model is substantially predicting that some
   regions are harder to deliver to, which is true and which also means it
   will be systematically more pessimistic about remote and poorer areas.
   Acting on it - deprioritising those orders, say - would deepen the
   disadvantage it merely measured.
5. **Replay is a simulation, not production.** Batches are clean calendar
   months of a static dataset. Real monitoring faces late-arriving rows,
   pipeline bugs and schema changes.
6. **`purchase_month` is excluded from drift decisions** - not hidden, but set
   aside. It scores a PSI above 12 in every batch purely because batches are
   calendar months, which is drift guaranteed by construction and nothing to
   do with the world changing. It is still measured and published.
7. **One artifact, no retraining pipeline.** The monitoring says *when* to
   retrain. Doing it is manual.

---

## 9. Ethical considerations

The dataset contains no personal identifiers in the columns used here - the
finest geographic resolution is a five-digit zip prefix, which covers a
neighbourhood rather than an address. No identifier of any kind appears in the
API's responses, because the response schemas define none.

The fairness concern is limitation 4 above, and it is not hypothetical: a
model whose strongest signals are seller state and customer state will assign
higher risk to orders going to less-connected regions. Used to warn customers
earlier, that is helpful. Used to rank or restrict service, it would penalise
people for where they live. Nothing in this repository should be deployed for
the second purpose.

---

## 10. Reproducing this

```powershell
.venv\Scripts\python.exe -m src.build_dataset
.venv\Scripts\python.exe -m src.train
.venv\Scripts\python.exe -m monitoring.replay
```

The dataset must be downloaded manually into `data/raw/` first; there is no
Kaggle API call anywhere in this project. Seeds are fixed, but exact
reproduction also requires the pinned versions in `requirements.txt`.

Tests run without the data at all - every fixture is synthetic:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

---

## 11. Licence

The **repository** - this model artifact included - is licensed CC BY-NC-SA
4.0, matching the data it was trained on. See [LICENSE](../LICENSE). A
permissive licence would have granted commercial use, which is not a
permission the author can give for a model derived from NonCommercial data.

The **data** is CC BY-NC-SA 4.0
(<https://creativecommons.org/licenses/by-nc-sa/4.0/>). This constrains the
model trained from it: **educational and non-commercial use only**. See the
attribution block in the README for the full statement of changes made to the
data.

No Olist row is committed to this repository. Everything under
`monitoring/outputs/` and `docs/` is aggregate-only, every test fixture is
synthetic, and `data/` is gitignored.
