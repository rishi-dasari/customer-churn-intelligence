import pandas as pd
import plotly.express as px
import streamlit as st

from src.features import (
    compute_inference_features,
)

from src.app.upload import (
    render_upload_section,
)

from src.app.explainability import (
    render_shap,
)


# =========================================================
# Main Predict Page
# =========================================================

def render_predict_page():

    st.header(
        "Predict Churn"
    )

    # =====================================================
    # Ensure Model Exists
    # =====================================================

    if "stacker" not in st.session_state:

        st.warning(
            "Train a model first."
        )

        st.stop()

    stacker = st.session_state[
        "stacker"
    ]

    results = st.session_state[
        "results"
    ]

    profile = st.session_state[
        "profile"
    ]

    feature_columns = st.session_state[
        "feature_columns"
    ]

    params = st.session_state[
        "params"
    ]

    # =====================================================
    # Prediction Source
    # =====================================================

    mode = st.radio(
        "Prediction Source",
        [
            "Use Training Data",
            "Upload New CSVs",
        ],
    )

    # =====================================================
    # Training Data Mode
    # =====================================================

    if mode == "Use Training Data":

        (
            df_customers,
            df_subs,
            df_events,
        ) = st.session_state[
            "raw_data"
        ]

    # =====================================================
    # Upload Mode
    # =====================================================

    else:

        uploaded = (
            render_upload_section()
        )

        if uploaded is None:
            st.stop()

        (
            df_customers,
            df_subs,
            df_events,
        ) = uploaded

    # =====================================================
    # As Of Date
    # =====================================================

    as_of_date = st.date_input(
        "As Of Date",
        value=pd.Timestamp.today(),
    )

    as_of_date = pd.Timestamp(
        as_of_date
    )

    # =====================================================
    # Prevent Future Leakage
    # =====================================================

    df_events = df_events[
        df_events["timestamp"]
        < as_of_date
    ]

    # =====================================================
    # Build Inference Features
    # =====================================================

    with st.spinner(
        "Building inference features..."
    ):

        features = (
            compute_inference_features(
                df_customers=df_customers,
                df_subs=df_subs,
                df_events=df_events,
                profile=profile,
                as_of_date=as_of_date,
            )
        )

    if features.empty:

        st.warning(
            "No eligible subscriptions."
        )

        st.stop()

    # =====================================================
    # Schema Alignment
    # =====================================================

    features = features.reindex(
        columns=feature_columns,
        fill_value=0,
    )

    # =====================================================
    # Predict
    # =====================================================

    with st.spinner(
        "Generating predictions..."
    ):

        (
            final,
            consensus,
            per_model,
        ) = stacker.predict_proba(
            features
        )

    # =====================================================
    # Threshold
    # =====================================================

    threshold = st.slider(
        "Prediction Threshold",
        0.01,
        0.99,
        float(
            stacker
            .meta_best_threshold
        ),
    )

    # =====================================================
    # Output Table
    # =====================================================

    output = pd.DataFrame({

        "subscription_id":
            features[
                "subscription_id"
            ],

        "as_of_date":
            as_of_date,

        "churn_probability":
            final,

        "consensus":
            consensus,

        "predicted_class":
            (
                final >= threshold
            ).astype(int),
    })

    output = (
        output
        .sort_values(
            "churn_probability",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    # =====================================================
    # Summary Metrics
    # =====================================================

    st.subheader(
        "Prediction Summary"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Subscriptions",
        len(output),
    )

    c2.metric(
        "Predicted Churn",
        int(
            output[
                "predicted_class"
            ].sum()
        ),
    )

    c3.metric(
        "Average Risk",
        f"{output['churn_probability'].mean():.1%}",
    )

    c4.metric(
        "Max Risk",
        f"{output['churn_probability'].max():.1%}",
    )

    # =====================================================
    # Prediction Distribution
    # =====================================================

    hist = px.histogram(
        output,
        x="churn_probability",
        nbins=40,
        title="Prediction Distribution",
    )

    st.plotly_chart(
        hist,
        use_container_width=True,
    )

    # =====================================================
    # High Risk Customers
    # =====================================================

    st.subheader(
        "Predictions"
    )

    st.dataframe(
        output,
        use_container_width=True,
    )

    # =====================================================
    # Download
    # =====================================================

    csv = output.to_csv(
        index=False
    )

    st.download_button(
        "Download Predictions CSV",
        data=csv,
        file_name="predictions.csv",
        mime="text/csv",
    )

    # =====================================================
    # Model Consensus
    # =====================================================

    st.subheader(
        "Per-Model Probabilities"
    )

    model_probs = pd.DataFrame(
        per_model
    )

    model_probs.insert(
        0,
        "subscription_id",
        output[
            "subscription_id"
        ],
    )

    st.dataframe(
        model_probs,
        use_container_width=True,
    )

    # =====================================================
    # SHAP Explainability
    # =====================================================

    xgb_candidates = [
        r
        for r in results
        if r.name == "XGBoost"
    ]

    if xgb_candidates:

        st.subheader(
            "Explainability"
        )

        xgb_result = (
            xgb_candidates[0]
        )

        selected_sub = st.selectbox(
            "Select Subscription",
            output[
                "subscription_id"
            ],
        )

        selected_idx = (
            output.index[
                output[
                    "subscription_id"
                ]
                == selected_sub
            ][0]
        )

        shap_input = features.drop(
            columns=[
                c
                for c in [
                    "subscription_id",
                    "as_of_date",
                ]
                if c in features.columns
            ]
        )

        render_shap(
            xgb_result=xgb_result,
            X_inference=shap_input,
            selected_idx=selected_idx,
        )