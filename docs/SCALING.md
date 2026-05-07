# Scaling Roadmap

The core pipeline is working: schema profile → feature engineering → ensemble
→ predictions + explanations. This document is the path from here to a
production product. Items are grouped by phase, each with a rough effort
estimate and a one-line rationale.

---

## Phase 1 — Production Realism (2–3 weeks)

### Schema mapping wizard
**Effort:** ~2 weeks

Today: alias dictionary + dropdown fallback for required columns. Next:
profile every uploaded column (cardinality, null %, dtype, sample values),
surface candidate roles, save mappings as named connection profiles users can
reuse, support nested / event-log attribute schemas (e.g., `properties` JSON
columns from Segment).

### Churn definition wizard
**Effort:** ~1 week

Today: cancellation OR inactivity. Next: explicit churn-event types ("when
`event_type = subscription.cancelled`"), grace periods, refund-as-churn,
multi-tier definitions ("downgraded counts as soft churn").

### Sub-disjoint holdout for evaluation
**Effort:** ~3 days

The current temporal split allows the same subscription to appear in train and
test across different snapshots. Add an option to hold out subscriptions
entirely. Report both metrics. Be explicit about which one answers which
question.

### Performance hoisting
**Effort:** ~2 days

`attribute_events` runs once per snapshot today; it should run once per
training matrix build. Extract attributed events at the top of
`build_training_matrix` and pass through.

---

## Phase 2 — Connectors (3–4 weeks)

### Stripe / payment processor sync
**Effort:** ~1 week

Pull customers, subscriptions, and invoices via the Stripe API. Handle
pagination, rate limits, and webhook updates. This is where most B2B SaaS
users will want to start.

### Segment / Mixpanel / Amplitude event ingestion
**Effort:** ~1 week per source

Map each provider's event schema to canonical. Streaming ingestion via
webhooks; batch ingestion via export APIs.

### Warehouse SQL connectors
**Effort:** ~1 week

Read directly from Snowflake / BigQuery / Postgres / Redshift via SQLAlchemy.
User specifies table names; the pipeline runs the canonical-mapped query.
Enterprise customers typically want this before anything else.

### CRM writeback (HubSpot, Salesforce)
**Effort:** ~1 week

Push at-risk subscriptions into the user's CRM as tasks or owner-flagged
contacts. This is what turns the tool from a dashboard into something that
changes behavior.

---

## Phase 3 — Production ML (3–4 weeks)

### Drift monitoring
**Effort:** ~2 weeks

Track distributions of input features and predicted probabilities over time.
Alert when a KS test on any feature crosses a threshold, or when the
prediction distribution shifts more than N standard deviations from baseline.

### Scheduled retraining
**Effort:** ~1 week

Cron-driven job that pulls the latest data, retrains the ensemble, evaluates
against the previous model, and promotes only if metrics don't regress.
Versioned model artifacts.

### A/B testing framework for model versions
**Effort:** ~1 week

Route a percentage of inference traffic to candidate models. Compare
downstream business outcomes (retention rate of subs flagged at-risk vs.
control), not just AUC.

### Calibration + uncertainty quantification
**Effort:** ~1 week

Isotonic / Platt scaling so predicted probabilities are well-calibrated.
Conformal prediction intervals so users see "probability of churn: 65% (±8%)"
instead of false precision.

---

## Phase 4 — Multi-tenancy (4–6 weeks)

### Auth + workspace model
**Effort:** ~2 weeks

SSO (Google / Microsoft), per-workspace data isolation enforced at the row
level, per-user role permissions.

### Per-tenant model artifacts
**Effort:** ~1 week

Each workspace gets its own trained model, stored in object storage (S3 / GCS),
versioned, and loaded on inference.

### Billing
**Effort:** ~2 weeks

Stripe-billed metered usage on inference volume. Free tier with monthly cap;
paid tiers by row count.

### Audit log + compliance
**Effort:** ~2 weeks

SOC 2 Type II prep: log every prediction, every model deployment, every data
access. A hard requirement for enterprise sales.

---

## Phase 5 — Product Surface Area (ongoing)

### Action layer
Retention email triggers, in-app interventions, automated offer generation.
The "what do I do about it" layer on top of predictions.

### Cohort comparison and segment analytics
"Customers in tier 2 from paid acquisition churn 3× more than organic basic"
— explainability across cohorts, not just per-customer.

### Custom feature engineering
Let advanced users add SQL-defined features ("days since last $500+
transaction") without writing Python.

### Prediction API
REST + webhook endpoints so customers can embed predictions in their own
products.

---

## What We Will Not Build (And Why)

### Mobile apps
Churn prediction is a back-office tool. Power users live in browsers and BI
tools.

### A general "ML for churn" framework
This is a product, not a library. Extracting a generic framework would dilute
the focus without adding customer value.

### Real-time streaming inference (sub-second latency)
Churn is a weekly/monthly cadence problem. Batch inference once per day is
enough. Streaming adds operational complexity without business value at this
cadence.

### Match Mixpanel / ChurnZero feature-for-feature
We do one thing — predict and explain churn from multi-table data. Competitors
layer in behavioral analytics, in-app messaging, NPS surveys, and revenue ops.
Narrow scope on a hard problem is a defensible position.

---

## Order of Operations

If a real customer (internal team at one company) shows up before a generic
SaaS opportunity, build Phase 2 connectors for that company's stack first and
defer Phase 1 schema generality. Validate on real data before generalizing.

If a generic SaaS opportunity shows up first, ship Phase 1 in full, then Phase
2 connectors for the highest-leverage starting set (Stripe + Segment covers
most of the realistic target market).

Phase 3 is a precondition for any paying customer. Phase 4 is a precondition
for SaaS sales. Phase 5 is the long tail.