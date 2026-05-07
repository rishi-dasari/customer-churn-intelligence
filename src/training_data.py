import pandas as pd

from src.features import (
    SchemaProfile,
    compute_features_and_label,
)


# =========================================================
# Training Matrix Builder
# =========================================================

def build_training_matrix(
    df_customers: pd.DataFrame,
    df_subs: pd.DataFrame,
    df_events: pd.DataFrame,
    profile: SchemaProfile,
    n1: int = 30,
    n2: int = 30,
    history_end: pd.Timestamp | None = None,
    snapshot_freq: str = "MS",
) -> pd.DataFrame:
    """
    Concatenate feature + label
    snapshots across time.

    Returns one row per
    (subscription_id, as_of_date).
    """

    # =====================================================
    # History Bounds
    # =====================================================

    if history_end is None:

        history_end = max(
            df_events["timestamp"].max(),
            df_subs["end_date"].max(),
        )

    history_start = min(
        df_events["timestamp"].min(),
        df_subs["start_date"].min(),
    )

    # =====================================================
    # Snapshot Dates
    # =====================================================

    candidate_dates = pd.date_range(
        history_start,
        history_end,
        freq=snapshot_freq,
    )

    valid_dates = [
        d
        for d in candidate_dates
        if (
            d
            + pd.Timedelta(days=n2)
        )
        <= history_end
    ]

    snapshots = []

    # TODO(perf):
    # attribute_events(...) is recomputed
    # inside compute_features_and_label
    # for every snapshot. Fine for v1,
    # but should be hoisted out later.

    for as_of_date in valid_dates:

        snap = compute_features_and_label(
            df_customers=df_customers,
            df_subs=df_subs,
            df_events=df_events,
            profile=profile,
            as_of_date=as_of_date,
            n1=n1,
            n2=n2,
            history_end=history_end,
        )

        if not snap.empty:
            snapshots.append(snap)

    # =====================================================
    # Empty Case
    # =====================================================

    if not snapshots:
        return pd.DataFrame()

    # =====================================================
    # Final Matrix
    # =====================================================

    matrix = (
        pd.concat(snapshots)
        .reset_index()
    )

    return matrix


# =========================================================
# Test Block
# =========================================================

if __name__ == "__main__":

    from src.synthetic import generate
    from src.features import profile_schema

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

    matrix = build_training_matrix(
        df_customers=df_customers,
        df_subs=df_subs,
        df_events=df_events,
        profile=profile,
        n1=30,
        n2=30,
        history_end=history_end,
    )

    print("\nTRAINING MATRIX\n")

    print(matrix.head())

    print(
        f"\nShape: "
        f"{matrix.shape}"
    )

    print(
        f"Snapshots used: "
        f"{matrix['as_of_date'].nunique()}"
    )

    print(
        f"Unique subscriptions: "
        f"{matrix['subscription_id'].nunique()}"
    )

    print(
        f"Overall churn rate: "
        f"{matrix['churned'].mean():.1%}"
    )

    print("\nRows per snapshot:\n")

    print(
        matrix
        .groupby("as_of_date")
        .size()
    )