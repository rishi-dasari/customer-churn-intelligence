# Customer Churn Intelligence

A multi-table churn prediction tool that ingests three CSVs (`customers`,
`subscriptions`, `events`), engineers leakage-safe features over monthly
snapshots, trains an ensemble of seven models with a stacking meta-learner,
and produces per-subscription churn probabilities with SHAP-based explanations.

---
**Live demo:** [churn-intelligence.app](https://customer-churn-intel.streamlit.app/)
---
## What it does

- **Auto-detects schema** via an alias dictionary; falls back to a mapping UI
  for unmatched columns.
- **Engineers ~40 features per subscription** at each monthly snapshot —
  tenure, recency, 7/30/90-day frequency windows (total and per-event-type),
  trend ratios, monetary sums, plus subscription and customer metadata as
  one-hot.
- **Trains 7 models** (Logistic Regression, Random Forest, Gradient Boosting,
  XGBoost, Decision Tree, KNN, Naive Bayes) with `class_weight="balanced"` and
  GroupKFold by `subscription_id` to prevent within-sub leakage.
- **Stacks them** with a logistic-regression meta-learner trained on
  out-of-fold predictions.
- **Evaluates on a temporal holdout** — last N months are never seen during
  training.
- **Explains predictions** with SHAP, showing which features pushed each
  at-risk subscription's probability up or down.

---

## Stack

Python · pandas · numpy · scikit-learn · XGBoost · SHAP · Streamlit · Plotly

---

## Run locally

​```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
​```

Open the URL Streamlit prints. Click **Load synthetic data** on the Train page
to see the full pipeline run end-to-end without uploading anything. To use your
own data, upload three CSVs matching (or close to) the canonical schema in
[`docs/schema.md`](./docs/schema.md).

---

## Deploy

Push to GitHub → connect the repo on
[Streamlit Community Cloud](https://share.streamlit.io) → set entrypoint to
`app.py`. No build configuration needed.

---

## Documentation

- [`docs/schema.md`](./docs/schema.md) — canonical input schema, churn label
  definition, leakage rules, worked example
- [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) — module layout, pipeline
  diagram, key design decisions
- [`docs/SCALING.md`](./docs/SCALING.md) — roadmap from prototype to
  multi-tenant SaaS

---

## Project layout

​```
​app.py                      Streamlit entrypoint
src/
+-- synthetic.py            Synthetic data generator with latent churn signal
+-- features.py             Schema profile, attribution, eligibility, features, labels
+-- training_data.py        Monthly-snapshot training matrix builder
+-- models.py               Model zoo, GroupKFold training, temporal split
+-- ensemble.py             Stacking meta-learner
+-- app/
    +-- aliases.py          Alias dictionary + auto-resolver
    +-- upload.py           3-file upload + mapping UI
    +-- train_page.py       Train page
    +-- predict_page.py     Predict page
    +-- explainability.py   SHAP per-customer explanations
docs/
+-- schema.md
+-- ARCHITECTURE.md
+-- SCALING.md
notebooks/
+-- exploration.ipynb
scripts/
+-- generate_synthetic_data.py
​```

---

## Design highlights

- **Strict feature/label window separation** — features see only
  `[..., as_of_date)`; labels see only `[as_of_date, as_of_date + N₂)`.
  Enforced in code, documented in the schema spec.
- **Cold-start exclusion** — subscriptions younger than the inactivity
  threshold are not labeled by inactivity, only by explicit cancellation.
  Without this rule, every brand-new subscription with no behavioral history
  looks like churn.
- **GroupKFold during cross-validation** — splits hold out entire
  subscriptions, not random rows. Prevents the model from memorizing
  subscription identity across snapshots.
- **Schema-profile-driven one-hot encoding** — feature column names are
  derived from the profile of the training data and stay stable at inference,
  even when a snapshot has zero examples of a category.
- **Stacker reported alongside best base model** — base models trained on the
  same engagement signal are highly correlated, so the meta-learner often
  doesn't help. When that happens, the user sees it and picks the better one.
  The project documents why rather than hiding it.
- **PII fenced at the data layer** — `email` and `name` columns, if present,
  are stripped before any dataframe enters feature engineering.

Full rationale for each decision in
[`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md).

---

## Status

Prototype. Validates the pipeline on synthetic data. Not multi-tenant; CSV
upload only — no warehouse, Stripe, or Segment connectors yet. Roadmap in
[`docs/SCALING.md`](./docs/SCALING.md).
