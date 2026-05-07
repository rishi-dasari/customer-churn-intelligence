# Architecture

A multi-table churn prediction pipeline that takes three CSVs (`customers`,
`subscriptions`, `events`) and produces per-subscription churn probabilities
with explanations.

This document covers how the system is organized and the decisions that shaped
it. The full schema spec is in [`schema.md`](./schema.md). The roadmap is in
[`SCALING.md`](./SCALING.md).

---

## Pipeline

​```mermaid
flowchart LR
    raw[Three CSVs]
    aliases[Alias resolver<br/>+ mapping UI]
    profile[Schema profile]
    attr[Event attribution]
    elig[Eligibility filter]
    static[Static features]
    event[Event features]
    label[Label computation]
    matrix[Training matrix<br/>monthly snapshots]
    models[7-model zoo<br/>GroupKFold + class weights]
    stack[Stacking meta-learner]
    pred[Predictions + SHAP]

    raw --> aliases --> profile
    profile --> attr --> elig
    elig --> static
    elig --> event
    elig --> label
    static --> matrix
    event --> matrix
    label --> matrix
    matrix --> models --> stack --> pred
​```

Each arrow is one function. No circular dependencies.

---

## Module Boundaries

​```
src/
├── synthetic.py          Generate realistic 3-table churn datasets with latent signal
├── features.py           SchemaProfile, attribution, eligibility, static + event features, labels
├── training_data.py      Monthly-snapshot loop → wide training matrix
├── models.py             Model zoo, train_all (GroupKFold + class weighting), temporal_split
├── ensemble.py           StackedEnsemble + fit_stacker
└── app/
    ├── aliases.py        Alias dictionary + auto-resolver
    ├── upload.py         3-file upload UI + mapping fallback
    ├── train_page.py     Train page rendering
    ├── predict_page.py   Predict page rendering
    └── explainability.py SHAP per-customer explanations
​```

`src/features.py` is the largest module and the most useful starting point —
every other module either feeds it (`synthetic`, `app/upload`) or consumes its
output (`training_data`, `models`).

---

## Key Design Decisions

### 1. Strict feature/label window separation

Features only see data before `as_of_date`. Labels only see data after
`as_of_date`. The two windows never overlap. This is enforced inside
`compute_features` and `compute_labels` separately and re-asserted by the
orchestrator.

Without it, the model trivially learns to predict its own input — looks great
in CV, fails in production.

### 2. Schema profile pattern

`SchemaProfile` is a frozen dataclass built once at the top of feature
engineering. It captures which optional columns exist and which categorical
values are present. All downstream conditional logic dispatches on the profile
instead of re-checking `if column in df.columns` everywhere.

Driving one-hot encoding from the profile (instead of `pd.get_dummies`)
guarantees stable column names across snapshots. A snapshot with zero
`enterprise` subs still emits the `plan_enterprise` column with all zeros, so
the trained model never sees a schema mismatch at inference.

### 3. Cold-start exclusion

Subscriptions younger than `N₁` days at `as_of_date` are not labeled via the
inactivity rule. A brand-new sub with no behavioral history is not the same
signal as a dormant one. If no cancellation falls in the prediction window, the
row is excluded from training entirely.

Naive churn models skip this and quietly pay for it. The cold-start boundary
is where a lot of false positives come from.

### 4. Event attribution

Events without an explicit `subscription_id` are attributed to all of the
customer's active subscriptions at the event's timestamp. The implementation
is a vectorized merge + boolean mask, not a per-event loop.

Most real event streams (logins, page views) are customer-level, not
subscription-level. Requiring `subscription_id` on every event would exclude
the typical SaaS operator uploading a messy export.

### 5. GroupKFold during cross-validation

CV splits hold out entire subscriptions, not random rows. Without this, the
same sub appears in 8 monthly snapshots — 6 in train, 2 in validation — and
the model is essentially memorizing subscription identity. That inflates AUC
by 5–15 points and looks great until production.

### 6. Temporal split for holdout evaluation

The last `test_months` of monthly snapshots become the holdout. This mirrors
the production scenario (train on history, predict the future) and is a
stronger evaluation than random k-fold.

**Known caveat:** the same subscription can appear in both train (early months)
and test (late months). The split is by time, not by subscription. This matches
the production setup but is a softer evaluation than a sub-disjoint holdout.
Stricter evaluation is on the SCALING.md roadmap.

### 7. Class-weight imbalance handling, not resampling

At ~3% churn, every base model that supports `class_weight="balanced"` uses
it. XGBoost uses `scale_pos_weight = (1 − pos_rate) / pos_rate`. SMOTE was
considered and rejected — it generates synthetic samples in feature space,
which produces nonsense rows when the input contains one-hot columns.

The threshold slider in the UI is the second half of imbalance handling: users
tune the decision threshold to match their precision/recall preference.

### 8. Alias resolution with mapping UI fallback

Required columns are auto-detected via an alias dictionary (`customer_id`
matches `cust_id`, `customerID`, `user_id`, `account_id`, etc.). If any
required column is unmatched after auto-detection, the upload UI falls back to
dropdown-based manual mapping.

This handles the realistic 80% of CSV variation. The full schema-mapping wizard
— field-level type coercion, custom synonym dictionaries, multi-sheet Excel
support — is scoped to SCALING.md.

### 9. Stacked ensemble with honest disclosure

A logistic-regression meta-learner is trained on out-of-fold base predictions.
The leaderboard reports both base-model holdout AUC and stacker holdout AUC;
the better of the two is what the user sees.

In testing, the stacker usually matches or comes in slightly below the best
individual base model — base models are highly correlated because they all
learn the same engagement signal. This is documented rather than papered over.

### 10. PII isolation at the data layer

`email` and `name` columns, if present, are stripped in the upload module
before any dataframe enters feature engineering. They are display-only and
never reach the model.

---

## Performance Characteristics

For a typical synthetic dataset (1,000 customers, 1,300 subscriptions, ~30K
events, 10 monthly snapshots):

| Stage | Wall time |
|---|---|
| Schema profile + attribution | ~1 s |
| Feature engineering (10 snapshots) | ~5–10 s |
| Train 7-model zoo with 5-fold GroupKFold | ~30–60 s |
| Stacker fit | < 1 s |
| Inference on 100 subs | < 1 s |

The largest known inefficiency: `compute_features_and_label` re-runs
`attribute_events` on every snapshot. With 10 snapshots, attribution runs 10×
when it only needs to run once. Hoisting this is a v2 optimization tracked in
SCALING.md.

---

## What This System Is Not

This is a single-tenant, batch, CSV-in / predictions-out tool. No auth,
no streaming inference, no feature store, no upstream connectors (Stripe,
Segment, warehouse). Each of those is a real project; none were necessary to
build and validate the core pipeline.