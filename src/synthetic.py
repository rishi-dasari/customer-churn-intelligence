from __future__ import annotations

import pandas as pd
import numpy as np


def generate(
    n_customers: int = 1000,
    history_days: int = 365,
    seed: int = 42,
    history_end: pd.Timestamp | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate synthetic customer churn datasets.

    Returns:
        customers, subscriptions, events

    See docs/schema.md for dataset schema details.
    """

    rng = np.random.default_rng(seed)

    if history_end is None:
        history_end = pd.Timestamp.today().normalize()

    df_customers = generate_customers(
        n_customers=n_customers,
        history_days=history_days,
        history_end=history_end,
        rng=rng
    )

    df_subs = generate_subscriptions(
        df_customers=df_customers,
        rng=rng
    )

    df_subs = add_churn_risk(
        df_subs=df_subs,
        df_customers=df_customers,
        history_end=history_end,
        rng=rng
    )

    df_subs = apply_cancellations(
        df_subs=df_subs,
        history_end=history_end,
        rng=rng
    )

    df_events = generate_events(
        df_subs=df_subs,
        history_end=history_end,
        rng=rng
    )

    return (
        df_customers,
        df_subs,
        df_events
    )
    
def generate_customers(
    n_customers: int,
    history_days: int,
    history_end: pd.Timestamp,
    rng: np.random.Generator,
) -> pd.DataFrame:

    countries = ["US", "UK", "DE", "FR", "IN", "BR"]

    country_weights = [
        0.45,
        0.15,
        0.10,
        0.10,
        0.15,
        0.05,
    ]

    acquisition_channels = [
        "organic",
        "paid",
        "referral",
        "partner",
    ]

    acquisition_weights = [
        0.50,
        0.25,
        0.15,
        0.10,
    ]

    customer_ids = [
        f"cust_{i:05d}"
        for i in range(n_customers)
    ]

    signup_offsets = rng.integers(
        0,
        history_days,
        size=n_customers,
    )

    signup_dates = (
        history_end
        - pd.to_timedelta(signup_offsets, unit="D")
    )

    countries_sampled = rng.choice(
        countries,
        size=n_customers,
        p=country_weights,
    )

    acquisition_sampled = rng.choice(
        acquisition_channels,
        size=n_customers,
        p=acquisition_weights,
    )

    names = [
        f"User {i}"
        for i in range(n_customers)
    ]

    emails = [
        f"user{i}@example.com"
        for i in range(n_customers)
    ]

    df_customers = pd.DataFrame({
        "customer_id": customer_ids,
        "signup_date": signup_dates,
        "country": countries_sampled,
        "acquisition_channel": acquisition_sampled,
        "name": names,
        "email": emails,
    })

    return df_customers
    
def generate_subscriptions(
    df_customers: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:

    n_subs = rng.choice(
        [1, 2],
        size=len(df_customers),
        p=[0.7, 0.3],
    )

    total_subs = n_subs.sum()

    customer_ids = (
        df_customers["customer_id"]
        .repeat(n_subs)
        .reset_index(drop=True)
    )

    signup_dates = (
        df_customers["signup_date"]
        .repeat(n_subs)
        .reset_index(drop=True)
    )

    subscription_ids = [
        f"sub_{i:06d}"
        for i in range(total_subs)
    ]

    plans = rng.choice(
        ["basic", "pro", "enterprise"],
        size=total_subs,
        p=[0.6, 0.3, 0.1],
    )

    price_map = {
        "basic": 10,
        "pro": 30,
        "enterprise": 100,
    }

    base_prices = np.array([
        price_map[p]
        for p in plans
    ])

    monthly_prices = np.round(
        base_prices + rng.normal(0, 1, size=total_subs),
        2,
    )

    # Most subscriptions start immediately.
    # Some begin later due to upgrades/add-ons.
    delayed_offsets = np.clip(
        rng.exponential(scale=15, size=total_subs),
        0,
        90,
    ).astype(int)

    immediate_mask = (
        rng.random(total_subs) < 0.7
    )

    offset_days = np.where(
        immediate_mask,
        0,
        delayed_offsets,
    )

    start_dates = (
        signup_dates
        + pd.to_timedelta(offset_days, unit="D")
    )

    # NOTE:
    # If a customer has 2 subscriptions,
    # their start dates are independently generated.
    # This is a simplification for synthetic realism.

    df_subs = pd.DataFrame({
        "subscription_id": subscription_ids,
        "customer_id": customer_ids,
        "start_date": start_dates,
        "plan": plans,
        "monthly_price": monthly_prices,
        "status": "active",
        "end_date": pd.NaT,
    })

    return df_subs

def add_churn_risk(
    df_subs: pd.DataFrame,
    df_customers: pd.DataFrame,
    history_end: pd.Timestamp,
    rng: np.random.Generator,
) -> pd.DataFrame:

    subs = df_subs.merge(
        df_customers[
            [
                "customer_id",
                "acquisition_channel",
            ]
        ],
        on="customer_id",
        how="left",
    )

    tenure_days = (
        history_end
        - subs["start_date"]
    ).dt.days

    short_tenure = (
        tenure_days < 60
    ).astype(int)

    is_enterprise = (
        subs["plan"] == "enterprise"
    ).astype(int)

    is_paid = (
        subs["acquisition_channel"] == "paid"
    ).astype(int)

    noise = rng.random(len(subs))

    risk = (
        0.05
        + 0.20 * short_tenure
        + 0.10 * is_enterprise
        + 0.15 * is_paid
        + 0.10 * noise
    )

    risk = np.minimum(risk, 0.85)

    subs["risk"] = risk

    # Engagement intensity:
    # higher risk -> fewer events/month
    events_per_month = np.maximum(
        1,
        (
            20
            - 18 * risk
            + rng.normal(0, 3, len(subs))
        ).astype(int)
    )

    subs["events_per_month"] = events_per_month

    subs = subs.drop(
        columns=["acquisition_channel"]
    )

    return subs

def apply_cancellations(
    df_subs: pd.DataFrame,
    history_end: pd.Timestamp,
    rng: np.random.Generator,
    ) -> pd.DataFrame:

    df_subs = df_subs.copy()

    tenure_days = (
        history_end
        - df_subs["start_date"]
    ).dt.days

    will_cancel = (
        rng.random(len(df_subs))
        < df_subs["risk"].values
    )

    # Prevent impossible cancellations
    # for extremely young subscriptions.

    will_cancel = (
        will_cancel
        & (tenure_days > 14)
    )

    # =====================================================
    # Spread cancellations uniformly
    # across the subscription lifespan.
    # =====================================================

    days_active = tenure_days.clip(lower=14)

    random_factors = rng.uniform(
        0.05,
        0.95,
        size=len(df_subs),
    )

    cancel_offsets = (
        random_factors
        * days_active
    ).round()

    cancel_dates = (
        df_subs["start_date"]
        + pd.to_timedelta(
            cancel_offsets,
            unit="D",
        )
    ).dt.normalize()

    max_cancel = (
        history_end
        - pd.Timedelta(days=1)
    )

    cancel_dates = cancel_dates.clip(
        upper=max_cancel
    )

    df_subs["end_date"] = cancel_dates.where(
        will_cancel,
        pd.NaT,
    )

    df_subs["status"] = np.where(
        will_cancel,
        "cancelled",
        "active",
    )

    return df_subs

def generate_events(
    df_subs: pd.DataFrame,
    history_end: pd.Timestamp,
    rng: np.random.Generator,
) -> pd.DataFrame:

    rows = []

    for _, sub in df_subs.iterrows():

        active_until = (
            sub["end_date"]
            if pd.notna(sub["end_date"])
            else history_end
        )

        days_active = (
            active_until
            - sub["start_date"]
        ).days

        if days_active < 1:
            continue

        months_active = days_active / 30

        expected_events = (
            sub["events_per_month"]
            * months_active
        )

        n_events = rng.poisson(expected_events)

        if n_events == 0:
            continue

        offsets_days = rng.uniform(
            0,
            days_active,
            size=n_events,
        )

        timestamps = (
            sub["start_date"]
            + pd.to_timedelta(
                offsets_days,
                unit="D",
            )
        )

        # Higher-risk subscriptions
        # generate more support friction.
        if sub["risk"] >= 0.3:

            event_types = [
                "login",
                "page_view",
                "feature_used",
                "ticket_opened",
                "payment",
            ]

            event_probs = [
                0.35,
                0.25,
                0.15,
                0.15,
                0.10,
            ]

        else:

            event_types = [
                "login",
                "page_view",
                "feature_used",
                "ticket_opened",
                "payment",
            ]

            event_probs = [
                0.40,
                0.30,
                0.20,
                0.03,
                0.07,
            ]

        types = rng.choice(
            event_types,
            size=n_events,
            p=event_probs,
        )

        # Missing subscription attribution
        # in ~20% of events.
        sub_ids = np.where(
            rng.random(n_events) < 0.80,
            sub["subscription_id"],
            None,
        )

        has_value = (
            rng.random(n_events) < 0.30
        )

        values = np.where(
            has_value,
            rng.uniform(
                5,
                200,
                size=n_events,
            ).round(2),
            np.nan,
        )

        event_df = pd.DataFrame({
            "customer_id": sub["customer_id"],
            "subscription_id": sub_ids,
            "timestamp": timestamps,
            "event_type": types,
            "event_value": values,
        })

        rows.append(event_df)

    if not rows:

        return pd.DataFrame(columns=[
            "customer_id",
            "subscription_id",
            "timestamp",
            "event_type",
            "event_value",
        ])

    df_events = pd.concat(
        rows,
        ignore_index=True,
    )

    df_events = (
        df_events
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    return df_events

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    df_customers = generate_customers(n_customers=1000, history_days=365,
                                      history_end=pd.Timestamp("2025-01-01"), rng=rng)
    df_subs = generate_subscriptions(df_customers=df_customers, rng=rng)
    df_subs = add_churn_risk(df_subs=df_subs, df_customers=df_customers,
                             history_end=pd.Timestamp("2025-01-01"), rng=rng)
    df_subs = apply_cancellations(df_subs=df_subs,
                                  history_end=pd.Timestamp("2025-01-01"), rng=rng)
    df_events = generate_events(df_subs=df_subs,
                                history_end=pd.Timestamp("2025-01-01"), rng=rng)

    print(f"Customers:     {len(df_customers):,}")
    print(f"Subscriptions: {len(df_subs):,}")
    print(f"Events:        {len(df_events):,}")
    print(f"\nRisk distribution:")
    print(df_subs["risk"].describe().round(3))
    print(f"\nCancellation rate: {df_subs['end_date'].notna().mean():.1%}")
    print(f"\nEvent type distribution:")
    print(df_events["event_type"].value_counts(normalize=True).round(3))
    print(f"\nTicket rate, low-risk (<0.3) vs high-risk (>=0.3):")
    sub_risk = df_subs.set_index("subscription_id")["risk"]
    df_events["risk"] = df_events["subscription_id"].map(sub_risk)
    high_mask = df_events["risk"] >= 0.3
    print(f"  Low-risk:  {(df_events.loc[~high_mask, 'event_type'] == 'ticket_opened').mean():.3f}")
    print(f"  High-risk: {(df_events.loc[high_mask, 'event_type'] == 'ticket_opened').mean():.3f}")

