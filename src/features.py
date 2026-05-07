from dataclasses import dataclass

import numpy as np
import pandas as pd


# =========================================================
# Schema Profile
# =========================================================

@dataclass(frozen=True)
class SchemaProfile:

    # Customer-level optional columns
    has_country: bool
    has_acquisition_channel: bool

    # Subscription-level optional columns
    has_plan: bool
    has_monthly_price: bool

    # Event-level optional columns
    has_subscription_id_on_events: bool
    has_event_value: bool

    # Discovered values that drive feature names
    event_types: tuple[str, ...]
    plans: tuple[str, ...]
    channels: tuple[str, ...]
    countries: tuple[str, ...]


# =========================================================
# Schema Discovery
# =========================================================

def profile_schema(
    df_customers: pd.DataFrame,
    df_subs: pd.DataFrame,
    df_events: pd.DataFrame,
) -> SchemaProfile:

    return SchemaProfile(

        has_country=(
            "country" in df_customers.columns
        ),

        has_acquisition_channel=(
            "acquisition_channel"
            in df_customers.columns
        ),

        has_plan=(
            "plan" in df_subs.columns
        ),

        has_monthly_price=(
            "monthly_price"
            in df_subs.columns
        ),

        has_subscription_id_on_events=bool(
            "subscription_id"
            in df_events.columns
            and df_events["subscription_id"]
            .notna()
            .any()
        ),

        has_event_value=bool(
            "event_value"
            in df_events.columns
            and df_events["event_value"]
            .notna()
            .any()
        ),

        event_types=tuple(sorted(
            df_events["event_type"]
            .dropna()
            .unique()
        )),

        plans=tuple(sorted(
            df_subs["plan"]
            .dropna()
            .unique()
        ))
        if "plan" in df_subs.columns
        else (),

        channels=tuple(sorted(
            df_customers[
                "acquisition_channel"
            ]
            .dropna()
            .unique()
        ))
        if "acquisition_channel"
        in df_customers.columns
        else (),

        countries=tuple(sorted(
            df_customers["country"]
            .dropna()
            .unique()
        ))
        if "country" in df_customers.columns
        else (),
    )


# =========================================================
# Event Attribution
# =========================================================

def attribute_events(
    df_events: pd.DataFrame,
    df_subs: pd.DataFrame,
) -> pd.DataFrame:
    """
    Resolve implicit events
    (subscription_id is null)
    onto subscriptions active
    at event timestamp.
    """

    if df_events.empty:
        return df_events.copy()

    explicit = df_events[
        df_events["subscription_id"].notna()
    ].copy()

    implicit = (
        df_events[
            df_events["subscription_id"].isna()
        ]
        .drop(columns=["subscription_id"])
    )

    if implicit.empty:
        return explicit.reset_index(drop=True)

    sub_lookup = df_subs[
        [
            "subscription_id",
            "customer_id",
            "start_date",
            "end_date",
        ]
    ]

    candidates = implicit.merge(
        sub_lookup,
        on="customer_id",
        how="left",
    )

    active_mask = (
        (
            candidates["start_date"]
            <= candidates["timestamp"]
        )
        &
        (
            candidates["end_date"].isna()
            |
            (
                candidates["timestamp"]
                < candidates["end_date"]
            )
        )
    )

    attributed = (
        candidates[active_mask]
        .drop(
            columns=[
                "start_date",
                "end_date",
            ]
        )
    )

    out = pd.concat(
        [explicit, attributed],
        ignore_index=True,
    )

    return out


# =========================================================
# Eligibility Filter
# =========================================================

def eligible_subs(
    df_subs: pd.DataFrame,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:
    """
    Subscriptions that exist
    at as_of_date.
    """

    started = (
        df_subs["start_date"]
        < as_of_date
    )

    not_yet_ended = (
        df_subs["end_date"].isna()
        |
        (
            df_subs["end_date"]
            >= as_of_date
        )
    )

    return df_subs[
        started & not_yet_ended
    ].copy()


# =========================================================
# One-Hot Helper
# =========================================================

def one_hot(
    series: pd.Series,
    categories: tuple[str, ...],
    prefix: str,
) -> pd.DataFrame:

    return pd.DataFrame(
        {
            f"{prefix}_{cat}": (
                series == cat
            ).astype(int)
            for cat in categories
        },
        index=series.index,
    )


# =========================================================
# Static Features
# =========================================================

def static_features(
    eligible: pd.DataFrame,
    df_customers: pd.DataFrame,
    profile: SchemaProfile,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:
    """
    Features that do not
    require event aggregation.

    Indexed by subscription_id.
    """

    cust_cols = ["customer_id"]

    if profile.has_country:
        cust_cols.append("country")

    if profile.has_acquisition_channel:
        cust_cols.append(
            "acquisition_channel"
        )

    features = (
        eligible.merge(
            df_customers[cust_cols],
            on="customer_id",
            how="left",
        )
        .set_index("subscription_id")
    )

    out = pd.DataFrame(
        index=features.index
    )

    # =====================================================
    # Tenure
    # =====================================================

    out["tenure_days"] = (
        as_of_date
        - features["start_date"]
    ).dt.days

    # =====================================================
    # Plan Features
    # =====================================================

    if profile.has_plan:

        plan_oh = one_hot(
            features["plan"],
            profile.plans,
            "plan",
        )

        out = pd.concat(
            [out, plan_oh],
            axis=1,
        )

    # =====================================================
    # Monthly Price
    # =====================================================

    if profile.has_monthly_price:

        out["monthly_price"] = (
            features["monthly_price"]
        )

    # =====================================================
    # Country Features
    # =====================================================

    if profile.has_country:

        country_oh = one_hot(
            features["country"],
            profile.countries,
            "country",
        )

        out = pd.concat(
            [out, country_oh],
            axis=1,
        )

    # =====================================================
    # Acquisition Channel Features
    # =====================================================

    if profile.has_acquisition_channel:

        channel_oh = one_hot(
            features[
                "acquisition_channel"
            ],
            profile.channels,
            "channel",
        )

        out = pd.concat(
            [out, channel_oh],
            axis=1,
        )

    return out

# =========================================================
# Event-Derived Features
# =========================================================

def event_features(
    attributed: pd.DataFrame,
    eligible: pd.DataFrame,
    profile: SchemaProfile,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:
    """
    Per-subscription event aggregates.

    Indexed by subscription_id.

    Returns one row per eligible subscription,
    including subscriptions with zero events.
    """

    feat_window = attributed[
        (
            attributed["timestamp"]
            < as_of_date
        )
        &
        (
            attributed["subscription_id"]
            .isin(
                eligible["subscription_id"]
            )
        )
    ].copy()

    feat_window["days_before"] = (
        as_of_date
        - feat_window["timestamp"]
    ).dt.days

    # =====================================================
    # Base output frame
    # =====================================================

    out = pd.DataFrame(
        index=eligible[
            "subscription_id"
        ].rename("subscription_id")
    )

    # =====================================================
    # Recency
    # =====================================================

    recency = (
        feat_window
        .groupby("subscription_id")[
            "days_before"
        ]
        .min()
    )

    out["days_since_last_event"] = recency

    # =====================================================
    # Frequency Features
    # =====================================================

    for window in (7, 30, 90):

        counts = (
            feat_window[
                feat_window["days_before"]
                <= window
            ]
            .groupby("subscription_id")
            .size()
        )

        out[
            f"event_count_{window}d"
        ] = (
            counts
            .reindex(
                out.index,
                fill_value=0,
            )
            .astype(int)
        )

    # =====================================================
    # Per-Event-Type Features
    # =====================================================

    for event_type in profile.event_types:

        type_events = feat_window[
            feat_window["event_type"]
            == event_type
        ]

        for window in (7, 30, 90):

            counts = (
                type_events[
                    type_events["days_before"]
                    <= window
                ]
                .groupby("subscription_id")
                .size()
            )

            out[
                f"event_count_{event_type}_{window}d"
            ] = (
                counts
                .reindex(
                    out.index,
                    fill_value=0,
                )
                .astype(int)
            )

    # =====================================================
    # Trend Ratios
    # =====================================================

    out["trend_ratio_30_90"] = (
        out["event_count_30d"]
        / out["event_count_90d"]
    )

    out["trend_ratio_30_90"] = (
        out["trend_ratio_30_90"]
        .replace(
            [np.inf, -np.inf],
            0,
        )
        .fillna(0)
    )

    out["trend_ratio_7_30"] = (
        out["event_count_7d"]
        / out["event_count_30d"]
    )

    out["trend_ratio_7_30"] = (
        out["trend_ratio_7_30"]
        .replace(
            [np.inf, -np.inf],
            0,
        )
        .fillna(0)
    )

    # =====================================================
    # Monetary Features
    # =====================================================

    if profile.has_event_value:

        for window in (7, 30, 90):

            sums = (
                feat_window[
                    feat_window["days_before"]
                    <= window
                ]
                .groupby("subscription_id")[
                    "event_value"
                ]
                .sum()
            )

            out[
                f"monetary_sum_{window}d"
            ] = sums.reindex(
                out.index,
                fill_value=0,
            )

    return out

# =========================================================
# Label Computation
# =========================================================

def compute_labels(
    eligible: pd.DataFrame,
    attributed: pd.DataFrame,
    as_of_date: pd.Timestamp,
    n1: int,
    n2: int,
    history_end: pd.Timestamp,
) -> pd.DataFrame:
    """
    Returns:
        churned: 0/1
        label_valid: bool

    Indexed by subscription_id.
    """

    window_end = (
        as_of_date
        + pd.Timedelta(days=n2)
    )

    # =====================================================
    # Right-Censoring Check
    # =====================================================

    if window_end > history_end:

        return pd.DataFrame(
            {
                "churned": 0,
                "label_valid": False,
            },
            index=eligible[
                "subscription_id"
            ],
        )

    eligible_idx = (
        eligible
        .set_index("subscription_id")
    )

    out = pd.DataFrame(
        index=eligible_idx.index
    )

    # =====================================================
    # Cold-Start Mask
    # =====================================================

    tenure = (
        as_of_date
        - eligible_idx["start_date"]
    ).dt.days

    cold = tenure < n1

    # =====================================================
    # Cancellation Rule
    # =====================================================

    end_dates = eligible_idx["end_date"]

    cancelled_in_window = (
        end_dates.notna()
        &
        (
            end_dates
            >= as_of_date
        )
        &
        (
            end_dates
            < window_end
        )
    )

    # =====================================================
    # Inactivity Rule
    # =====================================================

    lookback_start = (
        window_end
        - pd.Timedelta(days=n1)
    )

    label_window_events = attributed[
        (
            attributed["timestamp"]
            >= lookback_start
        )
        &
        (
            attributed["timestamp"]
            < window_end
        )
        &
        (
            attributed["subscription_id"]
            .isin(out.index)
        )
    ]

    subs_with_events = set(
        label_window_events[
            "subscription_id"
        ].unique()
    )

    inactive = ~out.index.isin(
        subs_with_events
    )

    inactive = pd.Series(
        inactive,
        index=out.index,
    )

    # =====================================================
    # Combine Rules
    # =====================================================

    churned = (
        cancelled_in_window
        |
        (
            inactive
            & ~cold
        )
    )

    out["churned"] = (
        churned.astype(int)
    )

    # Cold-start subscriptions
    # with no cancellation
    # have undefined labels.

    out["label_valid"] = ~(
        cold
        & ~cancelled_in_window
    )

    return out


# =========================================================
# Full Orchestration
# =========================================================

def compute_features_and_label(
    df_customers: pd.DataFrame,
    df_subs: pd.DataFrame,
    df_events: pd.DataFrame,
    profile: SchemaProfile,
    as_of_date: pd.Timestamp,
    n1: int = 30,
    n2: int = 30,
    history_end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Returns one row per eligible
    subscription with valid label.

    Indexed by subscription_id.
    """

    if history_end is None:

        history_end = max(
            df_events["timestamp"].max(),
            df_subs["end_date"].max(),
        )

    # =====================================================
    # Eligibility
    # =====================================================

    elig = eligible_subs(
        df_subs,
        as_of_date,
    )

    if elig.empty:
        return pd.DataFrame()

    # =====================================================
    # Attribution
    # =====================================================

    attributed = attribute_events(
        df_events,
        df_subs,
    )

    # =====================================================
    # Features
    # =====================================================

    static = static_features(
        elig,
        df_customers,
        profile,
        as_of_date,
    )

    events = event_features(
        attributed,
        elig,
        profile,
        as_of_date,
    )

    # =====================================================
    # Labels
    # =====================================================

    labels = compute_labels(
        eligible=elig,
        attributed=attributed,
        as_of_date=as_of_date,
        n1=n1,
        n2=n2,
        history_end=history_end,
    )

    # =====================================================
    # Final Wide Table
    # =====================================================

    wide = (
        static
        .join(events, how="left")
        .join(labels, how="left")
    )

    wide = (
        wide[
            wide["label_valid"]
        ]
        .drop(columns=["label_valid"])
    )

    wide.insert(
        0,
        "as_of_date",
        as_of_date,
    )

    return wide

def compute_inference_features(
    df_customers,
    df_subs,
    df_events,
    profile,
    as_of_date,
):

    eligible = eligible_subs(
        df_subs,
        as_of_date,
    )

    attributed = attribute_events(
        df_events,
        df_subs,
    )

    static = static_features(
        eligible,
        df_customers,
        profile,
        as_of_date,
    )

    events = event_features(
        attributed,
        eligible,
        profile,
        as_of_date,
    )

    wide = static.join(
        events,
        how="left",
    )

    wide = wide.reset_index()

    wide.insert(
        1,
        "as_of_date",
        as_of_date,
    )

    return wide

# =========================================================
# Test Block
# =========================================================

if __name__ == "__main__":

    from src.synthetic import generate

    history_end = pd.Timestamp("2025-01-01")

    df_customers, df_subs, df_events = generate(
        n_customers=100,
        seed=42,
        history_end=history_end,
    )

    profile = profile_schema(
        df_customers,
        df_subs,
        df_events,
    )

    print("\nSCHEMA PROFILE\n")

    print(profile)

    print(
        f"\nEvents before attribution: "
        f"{len(df_events)}"
    )

    print(
        f"Implicit events: "
        f"{df_events['subscription_id'].isna().sum()}"
    )

    attributed = attribute_events(
        df_events,
        df_subs,
    )

    print(
        f"\nEvents after attribution: "
        f"{len(attributed)}"
    )

    print(
        f"Unresolved subscription_ids: "
        f"{attributed['subscription_id'].isna().sum()}"
    )

    as_of_date = pd.Timestamp("2024-12-01")

    elig = eligible_subs(
        df_subs,
        as_of_date,
    )

    print(
        f"\nEligible subscriptions: "
        f"{len(elig)}"
    )

    static = static_features(
        eligible=elig,
        df_customers=df_customers,
        profile=profile,
        as_of_date=as_of_date,
    )

    print("\nSTATIC FEATURES\n")

    print(static.head())

    print("\nFEATURE COLUMNS\n")

    print(list(static.columns))
    
    events = event_features(
    attributed=attributed,
    eligible=elig,
    profile=profile,
    as_of_date=as_of_date,
    )

    print("\nEVENT FEATURES\n")

    print(events.head())

    print(
        f"\nEvent feature columns: "
        f"{len(events.columns)}"
    )

    print(
        f"Subs with NaN recency "
        f"(no events): "
        f"{events['days_since_last_event'].isna().sum()}"
    )

    print("\nDistributions:\n")

    print(
        events[
            [
                "days_since_last_event",
                "event_count_30d",
                "trend_ratio_30_90",
            ]
        ].describe()
    )
    
    wide = compute_features_and_label(
    df_customers=df_customers,
    df_subs=df_subs,
    df_events=df_events,
    profile=profile,
    as_of_date=as_of_date,
    n1=30,
    n2=30,
    history_end=history_end,
    )

    print("\nFEATURES + LABEL\n")

    print(wide.head())

    print(
        f"\nFinal shape: "
        f"{wide.shape}"
    )

    print(
        f"Churn rate at this snapshot: "
        f"{wide['churned'].mean():.1%}"
    )