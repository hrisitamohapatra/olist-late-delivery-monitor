# Olist late-delivery monitor

Predict at **purchase time** whether a Brazilian e-commerce order will arrive
later than the delivery date promised to the customer at checkout - then serve
that model through an API and watch it for drift.

> **Status: Stage 1 of 8 (setup).** The repository skeleton, the written
> decisions and the leakage guard exist and are tested. No model has been
> trained yet, so this README carries no results. Headline metrics, the
> architecture diagram and the run instructions arrive at Stage 8, and **every
> number in them will come from a real run.**

## Why predict at purchase time

Knowing a parcel is running late once it is already with the carrier is nearly
useless - the promise has been made and the customer is already waiting.
Scoring the risk the moment the order is placed is what makes action possible:
warn the customer early, pick a different seller, or adjust the promise.

That constraint is the hard part of the project, and it is enforced in code.
The Olist tables contain columns recorded days after purchase - carrier
handoff, delivery date, review score, payment details. Any of them would make
the model look excellent offline and worthless in production, so
`src/leakage.py` blocks them and `tests/test_leakage.py` fails if one reaches
the feature matrix.

## Planned shape

| Part | What it does |
|---|---|
| `src/` | data build, features, model training, evaluation |
| `app/` | FastAPI service: `/health`, `/predict`, read-only monitoring endpoints |
| `monitoring/` | replay the months after the training cutoff, PSI/KS drift, rolling PR-AUC, retrain triggers |
| `frontend/` | React + TypeScript dashboard (Vite, strict mode) |
| `tests/` | the suites, all runnable without the Olist data |
| `docs/` | decisions, model card, stage log |

Primary metric is **PR-AUC**, the split is **time-based**, and the decision
threshold is cost-based on **openly assumed placeholder costs**. The reasoning
behind each choice, written before any result was seen, is in
[docs/decisions.md](docs/decisions.md).

## Data and licence attribution

This project uses the **Brazilian E-Commerce Public Dataset by Olist**,
published on Kaggle at
<https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>
(approximately 100,000 orders placed between 2016 and 2018).

The dataset is licensed under
**Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
(CC BY-NC-SA 4.0)**: <https://creativecommons.org/licenses/by-nc-sa/4.0/>

**Changes made to the data:** the separate tables (orders, order items,
customers, sellers, products, geolocation, payments, reviews and the
category-name translation file) were joined into a single row per order;
the data was filtered to delivered orders only; and features were engineered
from the remaining columns, including a haversine seller-to-customer distance
and a promised-delivery-days field.

**This project is for educational, non-commercial use only.**

No row of the Olist dataset is included in this repository. `data/` is
gitignored, the dataset must be downloaded manually into `data/raw/`, all test
fixtures are synthetic, and everything committed under `monitoring/outputs/`
and `docs/` is aggregate-only - no order, customer or seller identifiers.

## Getting the data

The nine CSV files are downloaded manually from the Kaggle link above (no
Kaggle API, no credentials) and placed directly in `data/raw/`:

```
data/raw/olist_orders_dataset.csv
data/raw/olist_order_items_dataset.csv
data/raw/olist_customers_dataset.csv
data/raw/olist_sellers_dataset.csv
data/raw/olist_products_dataset.csv
data/raw/olist_geolocation_dataset.csv
data/raw/olist_order_payments_dataset.csv
data/raw/olist_order_reviews_dataset.csv
data/raw/product_category_name_translation.csv
```

## Running the tests

With the project-local virtual environment created and `requirements.txt`
installed:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

Every test runs on synthetic fixtures, so this works on a machine that has
never downloaded the dataset. That is also how CI runs it.
