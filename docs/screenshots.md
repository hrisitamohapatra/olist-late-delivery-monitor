# Dashboard screenshots

Fifteen screenshots of the running dashboard, taken on 2026-12-05 against the
real API with the model loaded and all three monitoring outputs present. They
live in `docs/images/` and are numbered in the order the panels appear on the
page.

This file is the caption sheet. Stage 8 writes the README; it should pull from
here rather than inventing captions, and it should not use all fifteen - four
or five carry the argument, and the rest are reference.

## What is in these images, and why that is safe to commit

Every number visible is an aggregate: counts, rates, PSI values, metric
summaries. No `order_id`, `customer_id` or `seller_id` appears, because the
API never sends one - the response schemas define no identifier field, so
the dashboard is structurally incapable of displaying one.

The one apparent exception is the pre-filled order in images 14 and 15, which
shows two zip prefixes and a state pair. That order is **invented**, not a
dataset row: it is the example from the API's own OpenAPI schema, hand-chosen
to be plausible (a 1.8 kg item, 40x20x30 cm, two items from one seller) for
exactly this reason. `app/schemas.py` says so at the point of definition.

So these images satisfy the licence rule that committed files under `docs/`
be aggregate-only.

## The recommended README set

The README uses these five. They cover what the project is, what it honestly
achieves, the finding that justifies the monitoring, and both sides of the
thing a user actually touches.

| Order | Image | Why this one |
|---|---|---|
| 1 | `01-overview-health-and-model.png` | The whole claim in one strip: a logistic regression at 0.0694 PR-AUC, 3.05x lift, and "beats flagging nothing: **no**". Leading with the unflattering number sets the tone for everything else. |
| 2 | `07-drift-over-time.png` | The central finding. Feature drift crosses the major band in 2018-07 and score PSI follows, two months before the ranking collapses. |
| 3 | `11-calibration-predicted-vs-observed.png` | Two lines that should coincide and do not: the model predicts 11-18% late against an observed 1-6%. This is why the verdict is recalibrate, not retrain. |
| 4 | `14-score-an-order-form.png` | The invented example order as the dashboard pre-fills it - the input side of the prediction. |
| 5 | `15-prediction-and-reasons.png` | One scored order with exact SHAP reasons and the caveats the API attaches to every prediction. |

`12-verdicts.png` is the strongest of the rest - it shows the rules firing
per batch, which is the part that makes this monitoring rather than charting.

## Every image

| File | Panel | What it shows |
|---|---|---|
| `01-overview-health-and-model.png` | Header, health strip, model tiles | API ok, model loaded, threshold 0.3374, 23 features. Test PR-AUC 0.0694 (0.0543-0.0938), lift 3.05x over the 2.28% prevalence floor, ECE 0.1173, and "beats flagging nothing: no". |
| `02-cost-ratio-sensitivity.png` | Is the model worth acting on? | Saving against the best do-nothing strategy as the cost of a miss varies. At the assumed 4:1 the saving is 0.97%; it peaks near 15:1 at about 33%. A single expected-cost figure would have hidden this. |
| `03-calibration-test-window.png` | Calibration on test | Reliability curve against the diagonal. The model sits below the line throughout - it over-predicts lateness on the test window. |
| `04-shap-importance.png` | What the model uses | Share of mean absolute SHAP. `seller_state` 16.7%, `customer_state` 15.1%, `promised_days` 14.4%. Exact for a linear model, not approximated. |
| `05-fold-selection-and-splits.png` | How the model was chosen | Five rolling-origin folds, late rate spanning 2.85% to 18.96% - which is why selection used lift rather than raw PR-AUC. Selected over LightGBM on mean lift 1.956 against 1.877, better on 4 of 5 folds. Below it, the time-based split sizes. |
| `06-validation-baselines-and-drift-setup.png` | Validation baselines, drift setup | The five-decimal table: LightGBM 0.14164 against the shipped 0.14161, and uncalibrated identical to calibrated because Platt is monotone. Then the drift reference window of 64,320 orders and 32,150 replayed. |
| `07-drift-over-time.png` | Drift over time | Worst watchable feature PSI and score PSI by month, against the 0.25 major line. Score PSI runs 0.150, 0.149, 0.032, 0.276, 0.577 - stable, then major. |
| `08-per-feature-drift.png` | Per-feature drift, 2018-08 | `promised_days` PSI 1.4464 with its mean falling from 24.68 days to 15.19, and `shipping_limit_gap_days` 1.0110 falling from 6.91 to 4.87. Olist tightened its promises sharply. |
| `09-rolling-performance.png` | Rolling performance tiles | Mean lift 2.38x against a training mean of 1.956, worst batch 1.23x in 2018-08, worst calibration 9.80x in 2018-06, median label delay 8.1 days, nothing refitted during the replay. Includes the label-delay caveat. |
| `10-lift-over-no-skill.png` | Ranking over time | Lift holds between 2.2x and 2.7x through July, then falls to 1.23x in August - below the 1.40 retrain floor. |
| `11-calibration-predicted-vs-observed.png` | Calibration over time | Mean predicted against observed late rate per month, plus the per-batch table with coverage and bias. The gap never closes. |
| `12-verdicts.png` | Verdicts | Per-batch verdict cards with the rules that fired highlighted. April through July recalibrate; August retrains. |
| `13-trigger-rules.png` | The rules | All seven rules with their action, whether they need labels, and their bound. Recalibrate and retrain are separate answers to separate failures. |
| `14-score-an-order-form.png` | Score an order | The form with the invented example order filled in, three optional fields marked, and the result beginning: 28.71%, not flagged at the 0.3374 threshold. |
| `15-prediction-and-reasons.png` | Result and reasons | Exact SHAP contributions in log-odds, ranked by absolute effect so that reasons to expect on-time delivery appear alongside reasons to expect lateness. Below them, the four caveats the API attaches to every prediction. |

## Ready to paste

```markdown
![The model, and what it honestly achieves](docs/images/01-overview-health-and-model.png)

![Feature drift crosses the major band two months before the ranking collapses](docs/images/07-drift-over-time.png)

![Predicted against observed late rate: the gap that makes the verdict "recalibrate"](docs/images/11-calibration-predicted-vs-observed.png)

![The example order, as the dashboard pre-fills it](docs/images/14-score-an-order-form.png)

![The result, with exact SHAP reasons and the standing caveats](docs/images/15-prediction-and-reasons.png)
```

## Retaking them

Start the API, then the dev server, and open http://localhost:5173:

```
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
npm --prefix frontend run dev
```

The numbers will match these images as long as `models/` and
`monitoring/outputs/` are the committed artifacts. If you retrain, retake the
shots - a screenshot is the one place in this repo where a stale number cannot
be caught by a test.
