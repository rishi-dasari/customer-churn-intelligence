# Churn Prediction Spec

## Grain and Scope

Each row in the output represents one subscription as of a single `as_of_date`. Subscriptions starting after `as_of_date` are excluded — they don't exist yet from the model's perspective.

---

## What is `as_of_date`?

`as_of_date` is the cutoff date the model stands on. Features see only data strictly before this date; labels see only data strictly after. For inference, `as_of_date = today`. For training, see *Training Data Generation* below.

---

## Churn Label

A subscription is marked **churned = 1** if, during the prediction window `[as_of_date, as_of_date + N₂)`, either:

- Its cancellation date falls within that window, **or**
- Looking back N₁ days from the end of the window (`as_of_date + N₂ − N₁` to `as_of_date + N₂`), no events occurred.

N₁ defaults to 30 (configurable under Advanced). N₂ defaults to 30 (configurable in the sidebar).

**Why anchor to the end of the window?** This makes N₁ and N₂ independent knobs. "Look back N₁ days from the close of the prediction window" has a stable meaning regardless of how large or small N₂ is. When N₁ > N₂, the lookback extends past the start of the prediction window — that's an odd configuration but still well-defined. The UI should warn the user when N₁ ≥ N₂.

**Features and label never overlap.** Features use `[anything, as_of_date)`. The label uses `[as_of_date, as_of_date + N₂)`. The boundary is strict on both sides.

---

## Cold-Start Policy

Subscriptions younger than N₁ days at `as_of_date` (`as_of_date − start_date < N₁`) are **never churned via the inactivity rule**. A brand-new subscription with no behavioral history yet is not the same signal as a dormant one. For these subscriptions, the label is determined solely by the cancellation rule. If no cancellation date falls in the prediction window, the label is undefined and the row is excluded from training.

---

## Prediction Window

N₂ sets the length of the forward-looking window used to compute the label. Default is 30 days, adjustable in the sidebar.

---

## Training Data Generation

For each subscription, one row is generated per `(subscription_id, first-of-month)` where the subscription was active on that date and the full prediction window `[as_of_date, as_of_date + N₂)` falls within observed history.

This is **monthly snapshots**. It's predictable, reproducible, and matches how the model would run in production — once a month per subscription cohort. Random sampling is an alternative, but it introduces variance in row counts per subscription that makes training harder to audit.

Rows are excluded if:
- The subscription started after `as_of_date`
- The subscription was younger than N₁ days at `as_of_date` and no cancellation occurred in the prediction window (cold-start exclusion)
- The prediction window extends past the last observed date in the data (right-censoring)

---

## Required Tables

### `subscriptions.csv`

| Column | Required | Notes |
|---|---|---|
| `subscription_id` | ✓ | |
| `customer_id` | ✓ | |
| `start_date` | ✓ | |
| `end_date` | ✓ | Null = subscription still active |
| `plan` | optional | |
| `monthly_price` | optional | |
| `status` | optional | |

### `customers.csv`

| Column | Required | Notes |
|---|---|---|
| `customer_id` | ✓ | |
| `signup_date` | ✓ | |
| `country` | optional | |
| `acquisition_channel` | optional | |
| `email` / `name` | optional | Display-only. Stripped before any dataframe enters the feature engineering module. Never used as a feature. |

### `events.csv`

| Column | Required | Notes |
|---|---|---|
| `customer_id` | ✓ | |
| `timestamp` | ✓ | |
| `event_type` | ✓ | |
| `subscription_id` | optional | |
| `event_value` | optional | Enables monetary features |

---

## Column Matching

The tool tries alias auto-detection first. If any required column is still unmatched after that pass, a mapping UI lets the user resolve it manually.

---

## Event Attribution

If an event row includes a `subscription_id`, it belongs to that subscription.

If it doesn't, the event is attributed to all of the customer's subscriptions that were **active** at the event's timestamp. Active means:

```
start_date ≤ event_timestamp AND (end_date IS NULL OR event_timestamp < end_date)
```

---

## Features

All aggregations filter to `[anything, as_of_date)`. No post-cutoff data enters any feature.

| Feature group | Condition |
|---|---|
| **Tenure** | Always. Derived from `start_date`. |
| **Subscription metadata** | When `plan`, `monthly_price`, or `status` are present. |
| **Recency** | Days since last event before `as_of_date`. |
| **Frequency** | Event counts over 7, 30, and 90-day windows before `as_of_date`. |
| **Per-event-type frequency** | Frequency broken out by `event_type`. |
| **Trend ratios** | Recent window counts compared to earlier baseline windows. |
| **Monetary sums** | When `event_value` is present. |

---

## Leakage Prevention

Every feature aggregation filters source data to rows with timestamps strictly before `as_of_date`. The label is the only place post-cutoff information appears. Features and label windows never overlap.

---

## Worked Example

**Setup:** Two customers, three subscriptions, five events. `as_of_date = 2024-03-01`. N₁ = 30, N₂ = 30.

Prediction window: `[2024-03-01, 2024-03-31)`.
Inactivity lookback within the prediction window: `[2024-03-01, 2024-03-31)` (since N₁ = N₂ = 30, the lookback covers the full window).

### Subscriptions

| subscription_id | customer_id | start_date | end_date | Notes |
|---|---|---|---|---|
| sub_1 | A | 2024-01-01 | null | Active. Age at as_of_date = 60 days ≥ N₁. In scope. |
| sub_2 | B | 2023-06-01 | 2024-03-15 | Cancelled mid-window. In scope. |
| sub_3 | B | 2024-02-01 | null | Age at as_of_date = 29 days < N₁. **Cold-start: inactivity rule does not apply.** |

### Events

| timestamp | customer_id | subscription_id | event_type |
|---|---|---|---|
| 2024-01-15 | A | sub_1 | login |
| 2024-02-10 | A | sub_1 | login |
| 2024-02-20 | A | *(none)* | page_view |
| 2024-02-25 | B | sub_3 | login |
| 2024-03-10 | B | sub_2 | login |

### Feature row: `sub_1` at `as_of_date = 2024-03-01`

All aggregations filter to before 2024-03-01.

- **Tenure:** 60 days
- **Events in last 30d:** The 2024-02-10 login (1 event) + the 2024-02-20 page_view. The page_view has no `subscription_id` → attributed to sub_1, the only active subscription for Customer A at that timestamp. Total: **2 events**.
- **Events in last 7d:** 0
- **Recency:** 9 days (since 2024-02-20)
- **Monetary sum:** n/a (no `event_value`)

### Labels

**sub_1:** No cancellation date. Check inactivity: any events in `[2024-03-01, 2024-03-31)`? No events appear for sub_1 in this range. **Churned = 1.**

*(If a 2024-03-15 login existed for sub_1, the label would flip to 0.)*

**sub_2:** Cancellation date 2024-03-15 falls within `[2024-03-01, 2024-03-31)`. **Churned = 1.** The 2024-03-10 login doesn't change the label — cancellation takes precedence.

**sub_3:** Age at `as_of_date` = 29 days < N₁ = 30. Cold-start exclusion applies. No cancellation date in the prediction window. **Label = undefined. Row excluded from training.**

---

## Out of Scope

Intentionally excluded from this version:

- Schema mapping wizard for non-canonical fields
- Multi-currency and multi-region support
- Custom event metadata beyond `event_type`
- Drift monitoring
- Scheduled retraining

All documented in `SCALING.md`.