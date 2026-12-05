# Decisions

Written at Stage 1, **before any model was trained and before any result was
looked at**. That order matters: choosing the metric and the threshold rule
after seeing which choice flatters the model is how projects fool themselves.
If any decision here changes later, the change and the reason are recorded in
the Revisions section at the bottom rather than edited away.

---

## 1. The problem

Predict, **at the moment an order is placed**, whether it will be delivered
later than the estimated delivery date shown to the customer at checkout.

Framing it at purchase time is a deliberate constraint. A model that predicts
lateness once the parcel is already with the carrier is easier and far less
useful: by then nobody can change the promise, pick a different seller, or warn
the customer early.

## 2. Target

```
is_late = order_delivered_customer_date > order_estimated_delivery_date
```

- Defined for **delivered orders only** (`order_status == "delivered"`).
- Cancelled, unavailable and otherwise undelivered orders have no observed
  outcome and are **dropped**, not treated as negatives. Treating a cancelled
  order as "on time" would teach the model something false.
- Stage 2 reports exactly how many rows each exclusion removes.
- Equality counts as on time: arriving on the promised date is keeping the
  promise.

## 3. Primary metric: PR-AUC

**PR-AUC (average precision) is the primary metric.** Everything else is
secondary.

Why not accuracy: late orders are the minority class. A model that predicts
"never late" for every order scores well on accuracy and is worth nothing. The
majority-class baseline in Stage 3 exists to make that concrete.

Why not ROC-AUC: ROC-AUC rewards ranking across both classes and stays
optimistic under class imbalance, because the large number of true negatives
keeps the false-positive rate low. PR-AUC only ever looks at precision and
recall on the positive class, which is the class the business cares about.

Reported alongside it, for honesty rather than for selection:

- ROC-AUC (familiar, comparable to other write-ups)
- Brier score and a calibration curve (are the probabilities believable?)
- Precision, recall and expected cost at the chosen threshold
- **Bootstrap confidence intervals** (1,000 resamples, 95%) on the headline
  numbers. A single point estimate hides how much of the difference between
  two models is noise.

## 4. Split rule: time-based, never random

Orders are sorted by `order_purchase_timestamp` and cut at fixed dates:

| Split | Purpose |
|---|---|
| **Train** | fit the model |
| **Validation** | choose the model, the features and the decision threshold |
| **Test** | used **once**, at the very end, to report final numbers |
| **Replay** | Stage 5 monitoring - streamed month by month as if live |

Rules that follow from this:

1. **No shuffling and no random split.** A random split lets the model train
   on December orders and be scored on November ones. Production never works
   that way, and the inflated score would be a lie.
2. **The test set is touched once.** It does not pick the model, the features
   or the threshold. If I look at it and then change something, it has stopped
   being a test set.
3. **The threshold is chosen on validation only.**
4. Any aggregate computed across orders - seller history, category rates -
   uses only orders **delivered strictly before** the purchase timestamp of
   the row it describes. A seller's "past late rate" computed over the whole
   dataset is future information wearing a plausible disguise.

**The four cutoff dates are deliberately not yet fixed.** Stage 2 prints the
real monthly order counts and the late rate by month, then proposes concrete
dates for approval. Picking them now would be guessing at the shape of the
data. `SplitConfig` in `src/config.py` holds `None` until then, and a test
asserts it.

## 5. Feature policy: what the model may see

Allowed, because a value is knowable the instant the customer checks out:

- **Geography** - customer and seller zip-code prefix and state, plus a
  haversine distance in km computed from the geolocation table
- **Product** - category, weight, the three dimensions, derived volume
- **Order size** - number of items, number of distinct sellers
- **Money** - item price total, freight total, freight as a share of price
- **The promise** - promised days (estimated delivery date minus purchase
  timestamp), and the shipping-limit gap
- **Timing** - purchase hour, weekday, month
- **Optional seller history** - past order count and past late rate, computed
  only from orders delivered strictly before this purchase

### Forbidden columns (the leakage list)

Never, under any transformation:

| Column | Why it is unknowable at purchase time |
|---|---|
| `order_delivered_customer_date` | the answer itself |
| `order_delivered_carrier_date` | carrier handoff happens days later |
| `order_approved_at` | payment approval follows the purchase |
| `order_status` | reveals the eventual outcome |
| `review_*` (score, comments, dates) | written after delivery |
| `payment_*` (type, installments, value) | excluded by project rule |
| `delivery_days`, `delay_days`, `is_late` | computed from the outcome |

Plus a **substring guard** on `delivered`, `approved`, `review`, `payment`,
`status` and `carrier`, so a newly invented column such as
`days_to_carrier_handoff` is caught even though nobody remembered to add it to
the list. Enforcement lives in `src/leakage.py`; `tests/test_leakage.py` fails
if a forbidden column reaches the feature matrix, and a second, stricter gate
rejects any column that is not explicitly approved.

## 6. Decision threshold: cost-based, on assumed costs

A probability is not a decision. To act on a score we need a cutoff, and 0.5
is an arbitrary one. So the threshold is the value minimising expected cost on
the **validation set**:

```
expected_cost = (false negatives x cost_FN) + (false positives x cost_FP)
```

**The costs are invented placeholders and are labelled as such everywhere.**

| Quantity | Placeholder value | Stands in for |
|---|---|---|
| `cost_false_negative` | 20.0 | a late order nobody warned the customer about: support contact, refund risk, lost goodwill |
| `cost_false_positive` | 5.0 | an on-time order we needlessly intervened on: a wasted apology or shipping upgrade |
| ratio | **4:1** | a miss is assumed four times worse than a false alarm |

Olist publishes no such figures. I have not measured them and will not pretend
otherwise: the README and the model card both state the assumption. The honest
way to read anything derived from these numbers is **"here is how the
threshold moves as the cost ratio changes"** - which is why Stage 6 plots a
cost-threshold curve rather than a single number - and never "this saved X
reais". No currency saving will be claimed anywhere in this project.

## 7. Class imbalance

Handled with LightGBM's class weighting (`scale_pos_weight` / balanced class
weights), not by resampling. Resampling distorts the predicted probabilities,
and this project needs calibrated probabilities both for the cost threshold
and for the drift monitoring in Stage 5. Calibration is checked explicitly
rather than assumed.

## 8. Data, licence and privacy

The **Brazilian E-Commerce Public Dataset by Olist**
(Kaggle: `olistbr/brazilian-ecommerce`) is licensed
**CC BY-NC-SA 4.0**. Consequences adopted as hard rules:

1. **No Olist row ever enters this repository.** `data/` is gitignored. The
   data is downloaded manually into `data/raw/`; no Kaggle API, no
   credentials.
2. **CI fixtures are synthetic**, invented in `tests/conftest.py`, with
   obviously fake IDs (`order-0001`) that cannot be mistaken for the
   32-character hex Olist identifiers.
3. **Everything committed under `monitoring/outputs/` and `docs/` is
   aggregate-only**: metrics, PSI values, monthly summaries. No `order_id`,
   `customer_id`, `seller_id` or zip-level record.
4. **Nothing row-level is logged or printed**, including by the API. Stage 4
   logs feature values and predictions, never identifiers.
5. **Attribution** appears in the README and is repeated in the model card:
   dataset title, Kaggle link, licence link, the changes made (joined tables,
   filtered to delivered orders, engineered features) and a statement that
   this project is educational and non-commercial.
6. Non-commercial means **non-commercial**: this is a portfolio and learning
   project, nothing more.

## 9. Scope boundaries

Deliberately out of scope, to keep the project explainable end to end:
Kubernetes, cloud deployment, a feature store, deep learning, any
state-management library beyond TanStack Query, and any claim of being
deployed. The API will be **containerized and exercised in CI** - that is the
accurate description and the one that will be used.

---

## 10. Stage 2 build decisions

Recorded when the data was first joined. Each is a judgement call, not a fact.

### Aggregating items to one row per order

An order can contain several item lines, so anything item-level must be
collapsed. How it is collapsed is a modelling choice:

| Field | Rule | Reasoning |
|---|---|---|
| `price_total`, `freight_total` | sum | what the customer actually paid |
| `product_weight_g`, `product_volume_cm3` | sum | the whole consignment's bulk has to be moved |
| dimensions (L/H/W) | **max** | three small boxes do not make one tall box; the largest single item constrains handling |
| `n_items` | count of lines | |
| `n_sellers` | distinct sellers | more sellers means more independent shipments, each able to be the slow one |
| `product_category` | from the **highest-priced** item | the order's headline product; averaging categories is meaningless and encoding every category present would explode the feature count |
| `shipping_limit_gap_days` | from the **earliest** limit | the tightest deadline is the one that binds |

The seller attributes (state, zip prefix, and therefore distance) come from
the same highest-priced item. For the 1.3% of orders with more than one
seller this describes the main shipment rather than all of them - a known
simplification, recorded here rather than buried.

### Defining "late" at day granularity

`order_estimated_delivery_date` is a date at midnight; the delivery
timestamp has a real time of day. Comparing them directly would mark a
delivery at 14:00 on the promised day as late. The comparison is therefore
made on the calendar date, which is also how a customer reads the promise.
Arriving on the promised day counts as on time.

### Missing values are kept, not imputed

LightGBM handles missing values natively, learning which side of a split an
absent value belongs on. Imputing a median distance for the 0.49% of orders
whose zip prefix is absent from the geolocation table would invent
information; dropping those orders would bias the dataset towards
well-mapped cities. So they stay, missing. The same applies to the 1.38% with
no product category.

### Distance is an estimate, and only ever prefix-to-prefix

Olist records a 5-digit zip prefix, never an address. Distance is the
haversine distance between the **median** coordinate of each prefix in the
geolocation table, after discarding points outside Brazil's bounding box.
Median rather than mean because the table contains clearly erroneous
coordinates. The resulting figure is good to a few km at best, which is
ample for a feature and useless for anything else.

### What was *not* cleaned

Extreme values were left in place after being counted. A 1,052-day
shipping-limit gap and a 184 kg product look like data-entry errors, but they
are a handful of rows, trees are insensitive to monotone outliers, and
inventing a cleaning rule to remove rows that happen to be hard is a good way
to flatter a model. They are reported in `docs/data_quality.md` instead.

---

## 11. Stage 3, first attempt — SUPERSEDED by section 12

> **Kept deliberately, not tidied away.** Every conclusion in this section was
> reached by selecting on a single two-month validation window, and section 12
> shows that two of them were artefacts of that window rather than facts about
> the problem. The section is left standing because the reversal is the most
> instructive thing in the project: the reasoning below reads as sound, and it
> was still wrong.

### `purchase_month` was dropped, on validation evidence

It is not a leak - the month is known at checkout, and section 5 permits it.
It was removed because it **hurts out-of-period performance**. In the first
run it was the second-strongest feature by SHAP, and what it had learned was
"March is bad", from March 2018 running at 18.96% late. Applied to April and
May, where the real rate is 4.5% and 6.6%, that is a confident wrong answer.
Removing it, together with shallower trees, raised validation PR-AUC from
0.1281 to 0.1629.

`purchase_hour` and `purchase_weekday` stay: they describe a recurring weekly
rhythm, not a single stretch of calendar time.

### The first LightGBM lost to logistic regression

The 31-leaf configuration scored **0.1281** on validation against logistic
regression's **0.1416**. Rather than accept or ignore that, `src/tune.py`
compared eight pre-declared candidates on validation. With ~5,100 positive
training orders, 31-leaf trees were memorising; 7 leaves with
`min_child_samples=200` and `reg_lambda=5.0` generalised better.

If no boosted configuration had beaten the linear baseline, the right
decision would have been to ship logistic regression. The baselines are there
to be taken seriously.

### Calibration: Platt scaling, fitted on validation

`FrozenEstimator` keeps the LightGBM exactly as trained and learns only the
score-to-probability mapping. Sigmoid rather than isotonic, chosen in advance:
isotonic needs far more positives than the ~750 available.

**A limitation, stated plainly.** Validation is used three times - to choose
the model, to fit the calibrator, and to choose the threshold. The cleaner
design carves a separate calibration slice out of the end of the training
window. That was not done here because it would have cost the model the
Feb-Mar 2018 stress period during fitting, which matters more. The
consequence is that the validation calibration error (0.0035) is optimistic;
the test figure (0.0350) is the honest one.

### The test set, and the fact that it was evaluated twice

The test window was scored once for the original configuration and once for
the final one. **Neither number influenced any choice** - the model, the
features, the calibrator and the threshold were all selected on validation,
and `src/tune.py` never touches test. The final reported test metrics come
from the second evaluation.

This is disclosed rather than smoothed over, because the test estimate is
only as independent as the process that produced it, and a reader deserves to
judge that for themselves.

### The finding that matters most: the threshold is not worth acting on

At the assumed 4:1 cost ratio:

| Window | Chosen threshold | Flag nothing | Verdict |
|---|---|---|---|
| Validation | 14,615 | 14,980 | beats doing nothing by 365 (2.4%) |
| **Test** | **5,920** | **5,580** | **loses to doing nothing by 340** |

The model ranks orders usefully - test ROC-AUC 0.697, PR-AUC 2.37x the
no-skill floor - but at this cost ratio and the test window's 2.28%
prevalence, **acting on it would cost more than ignoring it**. The cause is
prevalence shift: the threshold and calibrator were fitted where 5.53% of
orders were late and applied where 2.28% were, so the model systematically
over-predicts (test bin 0.1-0.2 predicts 0.138 against an observed 0.042).

`cost_baselines` in `src/metrics.py` now reports the flag-nothing and
flag-everything costs beside every threshold, so this comparison cannot be
overlooked again. No currency saving is claimed anywhere in this project, and
the README will carry this finding rather than only the favourable metrics.

It also sets up Stage 5 honestly: the thing that needs monitoring is not a
hypothetical drift but the measured fact that this model's probabilities
decay as prevalence moves.

---

## 12. Stage 3, revised: rolling-origin selection

Section 11's design had one evaluation window doing three jobs - choosing the
model, fitting the calibrator and setting the threshold - and the window was
only two months wide. It picked a configuration that scored 0.1629 there and
0.0539 on test, worse than the configuration it had beaten. The response was
to fix the design rather than keep hunting for a better model.

### Selection now uses five rolling-origin folds inside the training window

The origin walks forward; each fold trains on everything before it and scores
the block just after. All five live inside the training window, so validation
and test are untouched by selection.

| Fold | Trains on | Scores | Orders scored | Late rate |
|---|---|---|---|---|
| 1 | < 2017-07-01 (14,199) | Jul–Aug 2017 | 8,065 | 2.85% |
| 2 | < 2017-09-01 (22,264) | Sep–Oct 2017 | 8,628 | 4.28% |
| 3 | < 2017-11-01 (30,892) | Nov–Dec 2017 | 12,801 | 10.27% |
| 4 | < 2018-01-01 (43,693) | Jan–Feb 2018 | 13,624 | 9.75% |
| 5 | < 2018-03-01 (57,317) | Mar 2018 | 7,003 | 18.96% |

A configuration now has to hold up across late rates spanning sevenfold.

### The criterion is mean lift, not mean PR-AUC

Declared before the sweep ran. PR-AUC scales with prevalence - the no-skill
floor is 0.0285 on fold 1 and 0.1896 on fold 5 - so averaging raw PR-AUC
across these folds would mostly average their late rates, and a configuration
could win simply by doing well where lateness is common. Dividing by each
fold's floor removes that. Lift is still PR-AUC, just normalised so the folds
are comparable. Worst-fold lift is the tie-breaker, because a model that is
strong on average and poor in the hardest period is the wrong one to deploy
into a drifting world.

### Logistic regression ships

Same eight pre-declared candidates, re-scored:

| Candidate | Mean lift | Worst fold | Mean ROC-AUC |
|---|---|---|---|
| **logistic_regression** | **1.956** | 1.618 | 0.6636 |
| lgbm_shallow_no_month | 1.877 | 1.570 | 0.6647 |
| logistic_no_month | 1.850 | 1.537 | 0.6542 |
| lgbm_shallow | 1.846 | 1.625 | 0.6618 |
| lgbm_very_shallow | 1.839 | 1.576 | 0.6577 |
| lgbm_shallow_no_month_no_zip | 1.814 | 1.400 | 0.6561 |
| lgbm_shallow_no_zip | 1.796 | 1.532 | 0.6489 |
| lgbm_300x31 | 1.745 | 1.349 | 0.6440 |

Logistic regression wins on mean lift and is the better model on four of the
five folds. Stage 3 committed in advance to shipping the linear baseline if no
boosted configuration beat it. None did, so it ships.

This is a good outcome, not a disappointing one. With ~5,100 positive training
orders and a genuinely weak signal there is little non-linear structure to
find, and the linear model is smaller (10 KB against 113 KB), better
calibrated, and can explain any prediction with an exact dot product instead
of loading `shap` into the serving container.

### `purchase_month` is reinstated

Section 11 excluded it on one window's evidence, with a compelling story
attached. Across five folds, keeping it scores 1.956 against 1.850 without.
The exclusion was an artefact of which two months happened to be validation.

**The transferable lesson is not about months.** It is that a feature ablation
measured on a single period is not evidence, and that a persuasive mechanism
("it learned March is bad and cannot extrapolate") is not a substitute for
measurement across periods. `FEATURES_EXCLUDED_BY_SELECTION` is now empty.

### Each split now does exactly one job

| Split | Job |
|---|---|
| Train | fit the model; fit the calibrator via rolling folds |
| Validation | choose the decision threshold — nothing else |
| Test | scored once, at the end |

Calibration is Platt scaling fitted on the **pooled out-of-fold predictions**
from the five folds, so no validation data is used and the mapping is not
tuned to one window's prevalence. `PlattCalibrator` is hand-rolled rather than
`CalibratedClassifierCV` because the latter refits the estimator per fold and
averages five models, and "the served probability comes from an ensemble while
the explanation comes from one model" is not a sentence worth defending.

### What improved, and what got worse

| | Section 11 (single window, LightGBM) | Section 12 (rolling CV, logistic) |
|---|---|---|
| Test PR-AUC | 0.0539 [0.0439, 0.0697] | **0.0694 [0.0543, 0.0938]** |
| Test lift over no-skill | 2.37× | **3.05×** |
| Test ROC-AUC | 0.6966 | **0.7128** |
| Test recall at threshold | 4.7% | **20.4%** |
| Test calibration error | **0.0350** | 0.1173 |
| Cost vs flag-nothing | −340 (loses) | −1,620 (loses more) |
| Artifact size | 0.11 MB | **0.01 MB** |

Ranking improved; calibration got markedly worse, and the reason is
mechanical. The pooled out-of-fold calibration set runs at about 9.1% late,
while test runs at 2.28%, so the calibrator maps scores into a world roughly
four times more late-prone than the one it is applied to. Section 11's
calibrator happened to be fitted on validation at 5.53%, which is closer to
2.28% — it was better calibrated **by luck of proximity, not by design**.

Choosing calibration data for its closeness to test would be selecting on
test. So this is not "fixed" here. **Prevalence shift of this size cannot be
corrected at training time** - it needs detection and recalibration after
deployment, which is precisely what Stage 5 exists to do, and a recalibration
trigger is now a required Stage 5 deliverable rather than a nice-to-have.

### The cost conclusion, made independent of the invented numbers

The Bayes-optimal threshold for a calibrated model is
`c_FP / (c_FP + c_FN)` - at the assumed 20/5 placeholders, **p > 0.20**. In a
population where 2.28% of orders are late, an order must be nearly ten times
riskier than average before intervening pays, and a model with ROC-AUC ~0.71
does not push many orders that far. "Flag nothing" winning on test is the
arithmetic working correctly, not the model failing.

Because the costs are invented, the deliverable is a sensitivity curve rather
than one expected-cost figure. On validation:

| Cost ratio (miss : false alarm) | Saving vs best trivial strategy | Recall |
|---|---|---|
| 1:1 | 0.00% (optimum is to flag nothing) | 0.0% |
| 2:1 | 0.00% (optimum is to flag nothing) | 0.0% |
| **4:1 (assumed)** | **0.97%** | 17.0% |
| 6:1 | 8.81% | 29.6% |
| 10:1 | 21.08% | 46.3% |
| 15:1 | 32.30% | 60.0% |
| 20:1 | 31.43% | 78.6% |

**The honest headline: at the assumed 4:1 the model is within 1% of doing
nothing. It becomes meaningfully worth acting on only at roughly 10:1 or
above.** That statement survives the costs being guesses, which a single
expected-cost number never could. No currency saving is claimed anywhere.

### Disclosure: the test set has now been scored three times

Once for section 11's original configuration, once for its revision, and once
for the design in this section. **No test number influenced any choice** -
selection ran on rolling folds inside train, the threshold on validation, and
`src/tune.py` never reads either validation or test. But a test estimate is
only as independent as the process behind it, and after three looks a reader
should treat the reported interval as slightly optimistic. Said plainly rather
than smoothed over.

---

## 13. Stage 4: the API

### The request schema carries no identifier, by construction

`PredictRequest` has no `order_id`, `customer_id` or `seller_id` field, and
`extra="forbid"` means one cannot be smuggled in. This is the strongest
version of the privacy rule available: the API does not refuse to log an
identifier, it is incapable of receiving one. `app/logging_config.py` still
redacts the forbidden keys on every record, because "it cannot happen" stops
being true the first time somebody adds a field.

### What the API asks for, and what it computes

The caller sends 19 facts that are knowable at purchase time. The schema then
derives 7 more with `@computed_field` - `promised_days`,
`shipping_limit_gap_days`, `product_volume_cm3`, `freight_ratio`,
`purchase_hour`, `purchase_weekday`, `purchase_month` - and `to_feature_row()`
assembles the 23 columns the model expects, in the order it expects.

Deriving them server-side rather than asking for them is deliberate. These are
the features most likely to be computed inconsistently by a caller, and
`promised_days` in particular is the model's second-strongest signal; a client
that computed it in whole days while training used fractional days would
quietly shift every prediction.

### Two features are optional, for a reason that is not convenience

`distance_km` and the two seller-history fields default to `None`:

* **`distance_km`** needs the zip-prefix to latitude/longitude table. Shipping
  that table with the API would mean committing zip-level records from the
  Olist dataset, which section 8 forbids. So the API accepts the distance if
  the caller can compute it and imputes it otherwise.
* **`seller_past_order_count` / `seller_past_late_rate`** need a store of the
  seller's prior deliveries as of the purchase date. The API holds no such
  store, and inventing one would be exactly the point-in-time leak that
  `src/seller_history.py` exists to prevent.

Both are imputed by the pipeline's median imputer, which is honest about what
it is: a prediction made with less information, not a prediction made with
pretend information.

### Four cross-field validators

Single-field bounds cannot catch an internally impossible order. These can:

1. the promised delivery date must be after the purchase (a promise in the
   past is a data error, and `promised_days` would go negative);
2. the shipping limit must not precede the purchase;
3. sellers cannot outnumber items;
4. a seller with no history cannot have a late rate, and a seller with history
   must have one.

Each returns a 422 naming the field, not a 500 and not a silent prediction on
nonsense.

### The caveats travel with the prediction

Every `/predict` response carries four strings saying that the costs behind
the threshold are assumed, that at those costs the model saves under 1%
against flagging nothing, that the probabilities are calibrated on periods
averaging about 9% late, and that this is a non-commercial educational
project. Putting that in the response body rather than only in the README
means a caller who never reads the documentation still learns it.

### A missing model artifact does not stop the API from starting

`ModelService.load` returns an unloaded service instead of raising. The API
boots, `/health` reports `model_loaded: false`, and the monitoring endpoints
keep serving. An API that refuses to start tells an operator nothing; one that
starts and names its own fault tells them exactly what to fix.

### The monitoring endpoints serve files, not computations

Drift and rolling performance are produced offline by Stage 5 and committed as
small aggregate JSON. The API hands them over. That keeps pandas out of the
request path and, more importantly, means the dashboard shows the numbers that
were reviewed and committed rather than numbers recomputed on the fly.

A file that has not been generated yet is answered with **503 naming the
command that produces it**, not 404 and not an empty object. An empty drift
object would be read as "no drift", which is a different and much worse claim
than "not measured yet". `assert_aggregate_only` additionally refuses to serve
any payload containing an identifier key, since these endpoints feed a
browser.

### FastAPI telemetry is switched off explicitly

FastAPI 0.165 installs OpenTelemetry instrumentation by default. It exports
nothing unless OTLP environment variables or `FASTAPI_OTEL_AUTO_CONFIGURE` are
set, so the default configuration sends nothing off the machine - this was
checked in the installed source, not assumed. It is still disabled by
`telemetry={"tracing": False, "metrics": False, "logs": False}`, because the
`logs` channel records validation failures including exception messages, which
is a second path for request data that the redaction in
`app/logging_config.py` would not cover.

### No authentication

There is nothing to protect and nothing to mutate: every endpoint is a read,
the service keeps no state between requests, it binds to 127.0.0.1 only, CORS
allows exactly one origin, and it is not deployed. Adding a token here would
be security theatre, and the Stage 8 docs say so rather than implying the
service is hardened.

---

## 14. Stage 5: monitoring

### Two statistics, because each answers a question the other cannot

PSI says *how big* a distribution shift is, on a scale that does not depend on
sample size, but it has no notion of significance. KS gives a p-value, but on
6,000 orders a month it turns significant for differences too small to care
about. Reported together, PSI gives the magnitude and KS gives the confidence.
A monitor with only PSI could not tell a real shift from a small month's
noise; one with only KS would raise an alarm every month.

KS is reported as null for categorical features rather than as 0.0. It is a
test on a continuous distribution and does not apply there, and a dashboard
must not be handed an invented number it can plot.

### The PSI bands are borrowed, and that is said out loud

0.10 and 0.25 are the conventional credit-scorecard cut-offs. They were **not
derived from this dataset**. Inventing project-specific bands would need
production history that does not exist here, and a band fitted to the 2018
replay would simply be a band fitted to 2018. So the convention is used, its
provenance is published inside `drift.json` itself, and
`monitoring/triggers.py` treats a band as one input to a decision rather than
as the decision.

### Nulls are a bin

`distance_km` and the two seller-history features are optional at the API, for
the reasons in section 13. A caller silently stopping sending one is a
realistic failure, and dropping nulls before measuring would hide it
completely: the remaining values would look identical and the PSI would be
near zero. Nulls therefore get their own bin and the missing rate is reported
per feature.

### The calendar-feature problem, found by running it

The first real run reported `purchase_month` as the worst-drifting feature in
**every single batch**, at PSI 12 to 14 - larger than everything else
combined. The number is arithmetically correct and completely uninformative.
The reference window spans fifteen calendar months and each batch holds
exactly one, so every batch puts all its mass in one bin of a twelve-bin
reference. It was measuring the calendar advancing.

The damage was not cosmetic. It was `worst_feature` for all five months, it
inflated the major count, and it made the deliberately shifted synthetic batch
look no worse than the ordinary month it was built from - hiding the one
signal that batch exists to demonstrate.

The fix: features listed in `EXPECTED_BY_CONSTRUCTION` are still measured and
still published per feature, flagged `expected_by_construction`, and excluded
from the summary and from the trigger rules. Excluding them from the *summary*
rather than from the *measurement* is the part that matters - a reader sees the
number and sees why it is set aside, instead of wondering why a feature went
unwatched.

The transferable point is sharper than the fix: **a feature can be legitimate
for a model and useless for a drift monitor.** Stage 3 measured
`purchase_month` as worth keeping (mean lift 1.956 with it against 1.850
without). Both findings stand. They answer different questions.

### Recalibrate and retrain are different verdicts

Stage 3 found the model's ranking surviving a prevalence collapse while its
calibration fell apart. Those need different responses: ranking lost means the
learned relationships no longer hold and only refitting helps; calibration
lost with ranking intact means the score-to-probability mapping is stale,
usually because the base rate moved, and refitting the Platt calibrator is
enough.

A monitor with a single "model is bad" alarm would have sent us to retrain in
a situation where recalibrating was correct and far cheaper. So there are two
verdicts, with precedence rather than a vote: a retrain subsumes a
recalibration, because refitting the model refits the calibrator anyway.

The replay vindicated the split. Four of the five months asked for a
recalibration and one asked for a retrain.

### Every bound is a judgement with a named anchor

None was tuned, because tuning a trigger needs production history. Each
constant in `monitoring/triggers.py` carries the observed number it is
anchored on:

| Bound | Value | Anchored on |
|---|---|---|
| retrain lift floor | 1.40 | below every lift ever measured here (worst fold 1.618) |
| retrain relative floor | 60% of 1.956 | catches a slide that stays above the absolute floor |
| recalibrate ECE | 0.05 | the model managed 0.035 when prevalence matched |
| calibration ratio band | 0.60 to 1.60 | wide, so a noisy month's observed rate cannot fire it |
| prevalence shift | 2x | the shift that broke Stage 3 was 4x |
| score PSI | 0.25 | the conventional major band |

Two consequences worth noticing rather than being told. The retrain floor sits
below anything observed, so it is deliberately reluctant - retraining is the
expensive action. And the recalibration bound is **already exceeded by this
model's own validation and test numbers**, so these rules fire on the shipped
model. That is correct, not embarrassing: Stage 3 concluded this model needs
recalibrating, and a rule set that stayed silent about it would be decoration.

### A rule that cannot be checked is reported as skipped, never as passed

`evaluate_triggers` is total: every rule appears in every result, either
evaluated or marked `evaluated: false` with the reason. A rule that silently
vanishes when its input is missing is how a monitor comes to look green while
measuring nothing.

### Labels arrive late, and the labels that arrive early are the fast ones

An order's outcome is knowable only at delivery. So a monitor always looks at
a partially labelled recent past, and the most recent weeks - the ones it most
wants to know about - are the least labelled. Worse, the bias points the wrong
way: among orders bought in a month, the ones already delivered by a cut-off
are the quick ones, because late orders are by definition still in transit.
Conditioning on "we have a label" under-counts late orders and makes the
recent past look better than it was.

Every batch is therefore reported twice: a **complete** view with every label
(only possible in hindsight) and an **as-of** view from the labels that had
arrived 30 days after the batch closed (what a monitor on duty would have
seen), with `label_coverage_pct` and `prevalence_bias_pp` beside it so the gap
is a reported quantity. A dashboard showing only the as-of view would lie
gently; one showing only the complete view would be useless on duty, since it
cannot be computed on duty.

Label-based rules are additionally blocked below 90% coverage. Recalibrating
on early-arriving labels would teach the calibrator that late deliveries are
rarer than they are - making the problem worse while appearing to fix it.

**What the replay showed about this, stated against my own design:** Olist
delivers fast enough that coverage reached 98.8% or better in every batch, and
the as-of and hindsight verdicts were **identical in all five months**. The
label-delay machinery did not change a single decision here. It is correct, it
is tested on synthetic data where the bias is severe, and in this dataset it
earned nothing. In a business with slower fulfilment it would matter a great
deal. I am not going to claim credit for it on the strength of this replay.

### The deliberately shifted batch

A drift detector that is never shown to fire is an untested alarm, so the
committed output contains one batch where it does fire, built by applying
documented shifts to the last real month: distance tripled, promise cut by
five days, freight x1.5, weight x2.5, and 60% of rows reassigned to the
rarest state in the reference window.

It carries **no target**. An invented outcome would be a fabricated result, so
only the label-free rules can be evaluated on it - which is itself visible in
the output, as a verdict of `investigate` with the label rules skipped.

### What this replay is not

It is a simulation of monitoring, not a second evaluation of the model. The
replay window deliberately overlaps validation and test: a model trained to
March 2018 really would have faced April onwards. Nothing here is a new claim
about model quality, and the one clean held-out number in this project remains
the Stage 3 test metric, scored once. Nothing was refitted at any point in the
replay, which `performance.json` records as `refitted_during_replay: false`.

One limitation stated up front: the target exists only for delivered orders,
so orders that never delivered are absent from the replay entirely. A real
monitor would see them sitting unresolved. `label_coverage_pct` here therefore
means "of the orders that eventually delivered, how many had delivered by the
cut-off" - a slightly kinder question than production would ask.

---

## 15. Stage 6: the dashboard

### TypeScript 6, not 7, and the reason is linting

TypeScript's current release is 7.0.2, the rewritten compiler. `typescript-eslint`
8.74.0 declares `typescript: ">=4.8.4 <6.1.0"`, and no release or prerelease of
it supports TypeScript 7 - the canary is still on the same cap. ESLint cannot
parse `.ts` or `.tsx` at all without a TypeScript parser, so this is not
"ESLint minus a plugin", it is ESLint or nothing.

TypeScript 6.0.3 with type-aware linting was the trade taken. Being one major
behind costs this project nothing, because it uses no TS 7 feature. Losing
`eslint-plugin-react-hooks` would cost something real: it catches
conditionally-called hooks, which typecheck cleanly and misbehave at runtime.

The decision paid for itself immediately. The first ESLint run found two real
defects that the type checker had passed:

* `import.meta.env.VITE_API_BASE_URL` typed as `any`, because Vite's
  `ImportMetaEnv` carries an index signature returning `any`. The `any` was
  flowing straight into the exported `API_BASE_URL`. Fixed by declaring the
  variable in `src/vite-env.d.ts`.
* `input.toString()` on a `string | URL | Request` in the test helper, which
  yields `"[object Object]"` for a `Request`. A stubbed route would silently
  never match, and the failure would have looked like a missing route.

Neither is reachable without type-aware rules.

### No code generation for the API types

`src/api/types.ts` is hand-written, from the real JSON rather than from
memory: the key names were read out of `monitoring/outputs/*.json` and off
live responses. For five endpoints an OpenAPI generator would be more
machinery than it saves, and a hand-written type that disagrees with the
server is worse than no type at all - it makes the compiler confidently
wrong. Fixtures copied from real responses pin the shapes in the tests.

Worth noting what is absent: no identifier field appears anywhere in these
types, because the API has none to send. The dashboard is structurally
incapable of displaying an `order_id`, and a test asserts it.

### TanStack Query is the only state, and retrying is mostly off

Every piece of state here is server state. A store would be a second copy of
the server's data that can disagree with it, which is why the brief's "no
state-management library beyond TanStack Query" was easy to honour.

The default three retries are wrong for this API. A 503 meaning "drift.json
has not been generated" will be a 503 on all three attempts; retrying only
delays the correct message and makes the dashboard look broken. `shouldRetry`
therefore retries **only** when `status === 0` - the request never reached the
API, which a retry can genuinely fix because the user may be starting the
server at that moment - and then only once.

TypeScript cannot infer an error type from a `queryFn`, since there is no way
to know what a function throws, so each hook declares `ApiError` explicitly.
Without that the error is `unknown` and every component would re-narrow it
before reaching the 503 handling.

### Two display rules that are about honesty, not taste

**A missing number renders as "not measured", never as 0.** The Python
withholds a metric when a batch has too few late orders to support one. A
withheld lift shown as `0.00x` would read as "the model has no skill" - a far
stronger and quite different claim from "we could not measure this".
`format.test.ts` asserts that every formatter returns the absent marker for
null, undefined and NaN, and that the string contains no digit.

**Drift guaranteed by the batching is shown, greyed, with the reason.**
`purchase_month` scores a PSI of 12 or more in every batch. The dashboard
puts those rows in a separate "set aside" table rather than hiding them, so a
reader sees the number and sees why it does not count.

### Five decimals on the validation baselines

Rendered at four, three rows collapsed to `0.1416` and looked like a
rendering fault. They are not:

* LightGBM scored 0.14164 and the logistic regression 0.14161 on that window
  - a tie to within 0.00003. That is the single clearest argument for the
  rolling-fold selection that actually decided between them, and rounding it
  away would have thrown the evidence out.
* `selected_uncalibrated` equals the calibrated figure **exactly**, because
  Platt scaling is monotone and PR-AUC depends only on the ranking.
  Calibration cannot change it.

Both facts are now stated in a caption beneath the table.

### `strictPort: true`

The API's CORS policy allows exactly one origin, `http://localhost:5173`. If
Vite quietly moved to 5174 when the port was busy, every request would fail
in a way that looks like a bug in the API. Failing to start is the better
outcome. There is no `host` key and `--host` is never passed, so the dev
server binds to localhost only.

### The bundle is 759 kB, and that is left alone

219 kB gzipped, dominated by Recharts. Vite warns above 500 kB and suggests
code-splitting. Every panel of this dashboard is visible on one page and
loads at once, so splitting would add complexity and move no bytes off the
critical path. Recorded rather than silently ignored.

### What was verified live

The dashboard was run against the real API on 127.0.0.1:8000 and every panel
rendered from real data, including a `POST /predict` through CORS that
returned 28.71% - matching the API's `0.287092` exactly. That check found one
cosmetic defect the tests could not: `promised_days` rendering as
`20.354166666666668`, since the API sends feature values as strings. Fixed
with `readableValue`, which trims numeric strings and leaves category codes
untouched.

---

## 16. Stage 7: CI and the container

### The image has never been built on the machine that wrote it

Docker is not installed on this computer and the project rules forbid
installing it. So the Dockerfile was written without ever being run, which
is a guess until something proves otherwise, and GitHub Actions is that
something: the `container` job builds the image on every push.

This is the reason the job does not stop at `docker build`. A build that
succeeds proves the layers assemble; it says nothing about whether the
application starts. The job therefore runs the container, waits for
`/health`, and then asserts two specific things:

* `"model_loaded":true` - a process that is listening but could not unpickle
  the artifact passes a TCP check and fails this one.
* a real `POST /predict` returns a probability - which exercises validation,
  the pipeline, the Platt calibrator and the SHAP explanation inside the
  image.

If the README is going to say "containerized", this is what has to be true
for that word to mean anything. The README may not say "deployed", because
it is not.

### libgomp1, the one difference Windows hid

`src/model.py` imports LightGBM at module level, and the API imports
`src/model.py`. LightGBM's Linux wheel links against the GNU OpenMP runtime
and does not vendor it, so on `python:3.13-slim` the import fails with an
`OSError` about `libgomp.so.1`. The Windows wheel bundles its own runtime,
so nothing in local development could ever have revealed this.

The container installs `libgomp1` from apt in the runtime stage. Put it in
the builder stage instead and it would be discarded with that stage.

### LightGBM stays in the runtime image, although the model is linear

The shipped artifact is a logistic regression, so no normal request touches
LightGBM, and dropping it would cut the image substantially. It stays for a
reason that outlives this particular artifact: **joblib cannot unpickle a
LightGBM pipeline unless the library is installed.** Stage 3 chose the linear
model by a margin of 0.08 in mean lift, and the whole point of Stage 5's
monitoring is that a future batch may say "retrain". If that retrain picks
the boosted model, the same image must still be able to load the result.

What was dropped instead, into a separate `requirements-api.txt`: mlflow
(experiment tracking is a development concern and the largest dependency in
the project), shap (the API computes exact SHAP for a linear model by hand,
so the library is never imported at serving time), and pytest and httpx
(tests run against the source tree, not the image).

### `--host 0.0.0.0` in the container is not a broken promise

The project rule is that servers bind to localhost. Inside a container that
rule would be self-defeating: a container has its own network namespace, so
`127.0.0.1` means "reachable only from inside this container" and a published
port would reach nothing.

The promise is kept one level out, at the publish flag. CI runs
`docker run -p 127.0.0.1:8000:8000`, and the README will say the same. The
container listens on all of its own interfaces; the host exposes it on
loopback only.

### Two Node versions, because an untested minimum is a claim

`frontend/package.json` declared `engines.node >= 22.12.0`. Nothing had ever
verified that - the dashboard was developed and tested only on Node 26. The
frontend job runs the full typecheck, lint, test and build on both the floor
and the 26 it was written on, because a failure on the floor alone would
mean the engines field is wrong.

**It did fail, on the first push, and the engines field was wrong.** See
section 19.

### A test for a fixture that lives outside the test tree

The container job posts `.github/fixtures/example_order.json` at the running
image. That file sits far from the schema it has to satisfy, so a change to
`PredictRequest` would leave it quietly broken until a push, and the failure
would surface in a container job rather than beside the change that caused
it. `TestCiFixture` asserts the fixture parses, equals the OpenAPI example,
is accepted by the API, and carries no identifier field.

That last assertion matters for the licence as much as for correctness: the
rules require CI fixtures to be synthetic. This order is invented - round
figures chosen by hand, a 1.8 kg item at 40x20x30 cm - and `app/schemas.py`
now says so at the point of definition, because the same order appears in the
dashboard's pre-filled form and therefore in the committed screenshots.

### Image size is reported, not asserted

The job prints `docker image ls` and moves on. A size threshold would fail
the build the first time scikit-learn gains a transitive dependency, which
says nothing about whether this project is correct. The number is worth
seeing; it is not worth gating on.

---

## 17. Stage 8: documentation

### The README's numbers are tested

The project rule is that every figure in the README comes from a real run.
A rule like that decays silently: someone retrains, a metric moves, and the
README goes on quoting the old number forever because nothing checks it. The
rule was only ever as strong as somebody remembering it.

`tests/test_docs.py` makes it a build failure instead. Fifty-nine tests read
each headline figure out of the committed JSON, format it the way the
document formats it, and assert the literal string is present: test PR-AUC
and its interval, every split size and late rate, the cost-ratio table, the
per-batch PSI and lift and verdicts, the label-coverage claim, the selection
lifts, the SHAP shares.

Three of them guard claims rather than numbers:

* `test_the_readme_admits_it_loses_to_doing_nothing` fails if
  `beats_trivial_strategy` ever becomes true while the README still says it
  is false. A model that quietly got better and a README that quietly got
  wrong are the same bug.
* `test_the_two_views_agreed` recomputes that on-duty and hindsight verdicts
  match in every batch, because the README says they did.
* `test_the_geography_share_claim` re-adds `seller_state` and
  `customer_state` rather than trusting the 32% written in the prose.

The file then caught the README while the ink was still wet. The run
instructions said "all 381 pass", which had been true an hour earlier and was
false the moment `test_docs.py` itself was added. Rather than just correct it,
the count became self-checking: `test_readme_quotes_the_real_python_test_count`
reads `request.session.testscollected` and asserts the README quotes it. It
skips on a partial run, because `pytest tests/test_docs.py` collects fifty-nine
tests and failing on that would be noise. The number is now 440, and it cannot
go stale without the build saying so.

Two assertions were weakened by accident on the first pass - `str(23)` and
`str(7)` appear in a dozen unrelated places, so they could not fail. Both
were anchored to a phrase instead. An assertion that cannot fail is not a
test, and in a file whose whole purpose is to catch staleness it is worse
than nothing.

The harness was then checked by mutation: one README figure was changed to a
wrong value, the suite failed on exactly that assertion, and the file was
restored.

### The README leads with the unflattering number

The headline table ends with "Beats flagging nothing, at the assumed costs?
**No**", and the paragraph under it gives the size of the loss: 7,200 against
5,580, so 1,620 worse than doing nothing.

Burying that under the PR-AUC would have been the normal thing to do and
would have made every other number untrustworthy by association. It is also
the most interesting fact about the project, because it is what motivates the
cost-ratio sensitivity table - the model is worth nothing at 4:1 and worth
21% at 10:1, and a single expected-cost figure would have concealed that the
answer depends entirely on an assumption nobody has measured.

The same honesty is why the limitations section says the label-delay
machinery **changed no verdict** in this replay. It is correct, tested, and
it earned nothing here.

### Screenshots are committed, and they are aggregate-only

Four images carry the argument in the README; fifteen are in `docs/images/`
with a caption sheet at `docs/screenshots.md`. Every number visible in them
is an aggregate, and no identifier appears because the API's response schemas
define none.

The one thing that needed checking rather than assuming: the pre-filled order
in two of the screenshots shows zip prefixes and states, which looks exactly
like a redistributed dataset row. It is invented. `app/schemas.py` now says so
at the point of definition, because that order appears in the OpenAPI schema,
in the dashboard form, in the CI fixture and in committed images - four
places, and the question "is this real data?" should be answerable from the
one that defines it.

### What the model card carries that the README does not

The README is an argument; the model card is a record. It holds the full
confidence intervals, the operating point at the chosen threshold (57 true
positives, 552 false positives, 222 missed), the complete exclusion
accounting, the fairness discussion, and the reproduction commands.

Section 9 is the one that matters most and is easiest to skip. The two
strongest features are `seller_state` and `customer_state`, 32% of the
model's weight between them. The model is substantially learning that some
regions are harder to deliver to. That is true, and it means the model will
be systematically more pessimistic about remote and poorer areas. Used to
warn customers earlier, that is useful; used to rank or restrict service, it
would penalise people for where they live. Writing that down is part of the
work, not an appendix to it.

---

## 18. The repository licence

### CC BY-NC-SA 4.0, not MIT, and the reason is not caution

The obvious choice for a portfolio repository is MIT: short, permissive,
what reviewers expect. It would have been wrong here, and wrong in a
specific way rather than merely loose.

MIT grants commercial use. The Olist dataset is CC BY-NC-SA 4.0, whose
**NonCommercial** and **ShareAlike** conditions follow the work downstream -
and the trained model in `models/`, the aggregate outputs in
`monitoring/outputs/` and every figure in `docs/` are derived from that
data. Offering those under MIT would be granting a permission that is not
the author's to give.

So the whole repository takes the data's own licence. The alternative - MIT
for the code and CC BY-NC-SA for the artifacts - is defensible, and was
rejected because it leaves a reader working out which file falls under
which term, and the boundary is genuinely unclear. Is a feature-engineering
module that encodes decisions made by looking at the data a derivative of
it? One licence across everything needs no answer to that.

Creative Commons advises against CC licences for software: they do not
address patents, linking, or distribution of compiled artifacts. That advice
is real and is noted in the LICENSE file rather than quietly ignored. It
loses to the consistency argument because nothing here is intended for reuse
inside software anyone ships - this is a project to read and learn from, and
the licence should say that rather than imply a library.

### The licence text is referenced, not reproduced

`LICENSE` names the licence and links to the canonical text instead of
pasting seven thousand words of legal prose into the repository. A
transcription that drifts from the real licence by one clause is worse than
no transcription at all, and naming a licence by title, version and URL is
standard practice that courts and tooling both recognise. What the file does
hold is the part that is specific to this project: which component is
covered, what the data's status is, and a plain-words summary of may / must
/ may not.

### Tested, because being wrong here misleads someone

`TestRepositoryLicence` asserts that the LICENSE file exists and names the
licence and its URL, that the README links it and states the project is
personal and non-commercial, that no document offers the project under MIT
or Apache, and that the data block and the project block name the **same**
licence.

That last one is the real guard. Documentation going stale is normally an
embarrassment; here it is a reader who believes they may use this
commercially because a file said so. The project-wide rule that every
documented claim is asserted somewhere matters more for this page than for
any metric on it.

---

## 19. The Node floor was wrong, and CI said so

### What happened

The first push turned the `Dashboard (Node 22.12)` job red. That job existed
precisely to catch this, so it is a success rather than a setback - but the
mistake underneath it is worth being specific about, because it is a common
one.

`engines.node` said `>=22.12.0`. That number came from Vite 8, which is the
most visible dependency in the project and does declare
`^20.19.0 || >=22.12.0`. It was adopted as the whole project's floor without
checking anything else in the tree. The dev dependencies are stricter:

| Package | Requires |
|---|---|
| jsdom 31.0.1 | `^22.22.2 \|\| ^24.15.0 \|\| >=26.0.0` |
| w3c-xmlserializer 6.0.0 | `^22.22.2 \|\| ^24.15.0 \|\| >=26.0.0` |
| undici 8.14.1 | `>=22.19.0` |
| whatwg-url 17.3.0, tr46 7.0.0 | `^22.14.0 \|\| >=24.0.0` |
| eslint 10.16.0 and six `@eslint/*` | `^20.19.0 \|\| ^22.13.0 \|\| >=24` |

Seventeen installed packages exclude 22.12.

### How the real answer was found

Not by guessing a higher number. Every `engines.node` in `node_modules` was
collected and run through the **semver library already installed in the
project**, against a ladder of candidate versions. That turns an opinion
into a computation:

```
22.12.0   no    blocked by @eslint/*, jsdom, undici (+13)
22.19.0   no    blocked by jsdom, w3c-xmlserializer
22.22.1   no    blocked by jsdom, w3c-xmlserializer
22.22.2   YES
23.11.0   no    blocked by @eslint/*, jsdom (+14)
24.14.0   no    blocked by jsdom, w3c-xmlserializer
24.15.0   YES
25.0.0    no    blocked by jsdom, vitest, w3c-xmlserializer
26.0.0    YES
```

### The field is now a set, not a floor

```
"node": "^22.22.2 || ^24.15.0 || >=26.0.0"
```

The second error only became visible once the first was fixed: a corrected
`>=22.22.2` would **still** have been untrue, because Node 23 and 25 are
excluded - eslint rejects 23, jsdom and vitest reject 25. Those are the
odd-numbered, non-LTS lines, and tooling routinely skips them. A floor
cannot express "not 23", so the range is spelled out instead.

### Two things this changed beyond the version string

**The lockfile had to move with it.** `package-lock.json` carries a copy of
the root package's `engines`, and `npm ci` fails outright when the two
disagree. Changing only `package.json` would have turned the job red again
with a different error - a second red build caused by fixing the first. The
lockfile entry was edited to match and `npm ci --dry-run` confirmed they
agree.

**The claim is now tested.** `TestNodeVersionClaim` asserts that the README
quotes the `engines` range verbatim, that every version in the CI matrix
falls inside it, and that the declared floor is actually one of the versions
CI tests. The last one matters most: if the floor rises again and the matrix
is not updated, the lower leg silently stops testing the floor and goes back
to being decoration.

### What this says about the practice

An untested claim about compatibility is not a cautious claim, it is an
unverified one, and it was wrong in two independent ways. CI cost one red
build to find both. The alternative - someone cloning this on Node 22.12
and hitting an obscure jsdom failure - would have cost them an afternoon and
told them the project was broken.

---

## Revisions

| Date | Stage | Decision changed | Why |
|---|---|---|---|
| 2026-12-05 | 3 | `purchase_month` dropped from the model | Encodes *when* training data was collected; cost 0.035 validation PR-AUC. Still listed in ALLOWED_FEATURES as leakage-free, excluded via FEATURES_EXCLUDED_BY_SELECTION. |
| 2026-12-05 | 3 | LightGBM depth reduced from 31 to 7 leaves | 31 leaves scored below logistic regression on validation. |
| 2026-12-05 | 3 revised | Selection moved from a single validation window to 5 rolling-origin folds inside train | The single window chose a model that scored 0.1629 on it and 0.0539 on test. See section 12. |
| 2026-12-05 | 3 revised | Selection criterion changed to mean PR-AUC lift, worst fold as tie-breaker | Raw PR-AUC is not comparable across folds whose late rates span 2.85%–18.96%. |
| 2026-12-05 | 3 revised | **`purchase_month` reinstated** — reverses the row above | Across five folds, keeping it scores 1.956 mean lift vs 1.850 without. The exclusion was an artefact of one validation window. |
| 2026-12-05 | 3 revised | **Served model changed from LightGBM to logistic regression** | Mean lift 1.956 vs 1.877 across five folds, better on 4 of 5. Stage 3 had committed in advance to shipping the linear baseline if unbeaten. |
| 2026-12-05 | 3 revised | Calibration moved off validation onto pooled out-of-fold predictions | Frees validation to do only one job (the threshold) and spans five prevalence regimes instead of one. Cost: worse test calibration, for the reason given in section 12. |
| 2026-12-05 | 3 revised | Cost reporting changed from one expected-cost figure to a ratio sensitivity curve | The costs are invented, so the defensible deliverable is "at what ratio does this become worth acting on", not a single saving. |

| 2026-12-05 | 5 | `purchase_month` excluded from the drift summary and the trigger rules | PSI 12-14 in every batch, purely because each batch is one month and the reference is fifteen. Still measured and published; see section 14. |
| 2026-12-05 | 5 | Stage 4's "ungenerated output" tests rewritten against an empty temporary directory | They asserted `drift.json` did not exist, which was true when Stage 4 was written and false the moment Stage 5 ran - a test of the calendar, not of the code. |

| 2026-12-05 | 6 | TypeScript pinned to 6.0.3 rather than the current 7.0.2 | typescript-eslint 8.74.0 caps at `<6.1.0` and ESLint cannot parse TypeScript without it. Type-aware linting was judged worth more than a major version. |
| 2026-12-05 | 6 | Validation baselines shown to five decimals | At four, a genuine 0.00003 tie between LightGBM and logistic regression looked like a rendering fault. |

| 2026-12-05 | 7 | Container binds 0.0.0.0 rather than 127.0.0.1 | Inside a container's network namespace, binding loopback makes a published port unreachable. The localhost promise moved to the `docker run -p 127.0.0.1:8000:8000` flag. |
| 2026-12-05 | 7 | LightGBM kept in the runtime image despite a linear shipped model | joblib cannot unpickle a LightGBM pipeline without the library, and Stage 5's monitoring exists to trigger retrains that might select it. |

| 2026-12-05 | 8 | README figures asserted by tests rather than checked by eye | "Every number comes from a run" decays the moment someone retrains. `tests/test_docs.py` turns it into a build failure. |

| 2026-12-05 | 8 | Repository licensed CC BY-NC-SA 4.0 rather than MIT | The model and outputs derive from NonCommercial data, so a permissive licence would grant a permission the author does not hold. |

| 2026-12-05 | 7 | `engines.node` corrected from `>=22.12.0` to `^22.22.2 \|\| ^24.15.0 \|\| >=26.0.0` | CI rejected 22.12. The floor was Vite's, not the tree's; jsdom 31 needs 22.22.2, and Node 23 and 25 are excluded entirely. |
| 2026-12-05 | 7 | CI Node matrix changed from 22.12 to 22.22.2 | The lower leg must test the real floor or it tests nothing. |

Each later change to a decision above is appended here with its reason.
