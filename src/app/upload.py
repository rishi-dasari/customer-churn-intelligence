import pandas as pd
import streamlit as st

from src.app.aliases import (
    resolve,
    REQUIRED_CUSTOMERS,
    REQUIRED_SUBS,
    REQUIRED_EVENTS,
)


# =========================================================
# Cached CSV Loader
# =========================================================

@st.cache_data
def load_csv(file):

    return pd.read_csv(file)


# =========================================================
# Canonical Renaming
# =========================================================

def canonicalize(
    df: pd.DataFrame,
    mapping: dict,
) -> pd.DataFrame:
    """
    Rename uploaded columns
    to canonical schema names.
    """

    reverse = {
        v: k
        for k, v in mapping.items()
        if v is not None
    }

    return df.rename(columns=reverse)


# =========================================================
# Mapping UI
# =========================================================

def render_mapping_ui(
    df: pd.DataFrame,
    required: list[str],
    label: str,
) -> pd.DataFrame:

    st.subheader(
        f"{label} Column Mapping"
    )

    mapping = {}

    for canonical in required:

        detected = resolve(
            df,
            canonical,
        )

        # =============================================
        # Auto-Detected
        # =============================================

        if detected:

            st.success(
                f"{canonical} → {detected}"
            )

            mapping[canonical] = detected

        # =============================================
        # Manual Mapping
        # =============================================

        else:

            st.warning(
                f"Could not auto-detect "
                f"{canonical}"
            )

            choice = st.selectbox(
                f"Select column for "
                f"{canonical}",
                options=df.columns.tolist(),
                key=f"{label}_{canonical}",
            )

            mapping[canonical] = choice

    return canonicalize(
        df,
        mapping,
    )


# =========================================================
# Datetime Parsing
# =========================================================

def parse_datetime_columns(
    df_customers: pd.DataFrame,
    df_subs: pd.DataFrame,
    df_events: pd.DataFrame,
):

    # =============================================
    # Customer Dates
    # =============================================

    for col in [
        "signup_date",
    ]:

        if col in df_customers.columns:

            df_customers[col] = (
                pd.to_datetime(
                    df_customers[col],
                    errors="coerce",
                )
            )

    # =============================================
    # Subscription Dates
    # =============================================

    for col in [
        "start_date",
        "end_date",
    ]:

        if col in df_subs.columns:

            df_subs[col] = (
                pd.to_datetime(
                    df_subs[col],
                    errors="coerce",
                )
            )

    # =============================================
    # Event Timestamps
    # =============================================

    df_events["timestamp"] = (
        pd.to_datetime(
            df_events["timestamp"],
            errors="coerce",
        )
    )

    return (
        df_customers,
        df_subs,
        df_events,
    )


# =========================================================
# Upload Section
# =========================================================

def render_upload_section():

    st.header("Upload Data")

    cust_file = st.file_uploader(
        "customers.csv",
        type="csv",
        key="custs",
    )

    sub_file = st.file_uploader(
        "subscriptions.csv",
        type="csv",
        key="subs",
    )

    event_file = st.file_uploader(
        "events.csv",
        type="csv",
        key="events",
    )

    if not all([
        cust_file,
        sub_file,
        event_file,
    ]):
        return None

    # =============================================
    # Read CSVs
    # =============================================

    df_customers = load_csv(
        cust_file
    )

    df_subs = load_csv(
        sub_file
    )

    df_events = load_csv(
        event_file
    )

    # =============================================
    # Mapping UI
    # =============================================

    df_customers = render_mapping_ui(
        df_customers,
        REQUIRED_CUSTOMERS,
        "Customers",
    )

    df_subs = render_mapping_ui(
        df_subs,
        REQUIRED_SUBS,
        "Subscriptions",
    )

    df_events = render_mapping_ui(
        df_events,
        REQUIRED_EVENTS,
        "Events",
    )

    # =============================================
    # Datetime Parsing
    # =============================================

    (
        df_customers,
        df_subs,
        df_events,
    ) = parse_datetime_columns(
        df_customers,
        df_subs,
        df_events,
    )

    # =============================================
    # Preview
    # =============================================

    with st.expander(
        "Preview Uploaded Data"
    ):

        st.write(
            "Customers",
            df_customers.head(),
        )

        st.write(
            "Subscriptions",
            df_subs.head(),
        )

        st.write(
            "Events",
            df_events.head(),
        )

    return (
        df_customers,
        df_subs,
        df_events,
    )