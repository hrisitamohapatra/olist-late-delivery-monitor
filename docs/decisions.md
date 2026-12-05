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

## Revisions

Each later change to a decision above is appended here with its reason. None
yet.

| Date | Stage | Decision changed | Why |
|---|---|---|---|
| - | - | - | - |
