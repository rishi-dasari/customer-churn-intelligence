import pandas as pd
import plotly.express as px
import shap
import streamlit as st


# =========================================================
# Cached SHAP Explainer
# =========================================================

@st.cache_resource
def build_explainer(_model):
    """
    Cache SHAP explainer.

    Leading underscore tells Streamlit
    not to hash the model object.
    """

    return shap.TreeExplainer(_model)


# =========================================================
# SHAP Contribution Extraction
# =========================================================

def compute_shap_importance(
    xgb_result,
    X_inference: pd.DataFrame,
    selected_idx: int,
):
    """
    Compute SHAP values
    for a selected subscription.
    """

    clf = xgb_result.pipeline.named_steps[
        "clf"
    ]

    pre = xgb_result.pipeline.named_steps[
        "pre"
    ]

    # =============================================
    # Transform Features
    # =============================================

    X_transformed = pre.transform(
        X_inference
    )

    feature_names = (
        pre.get_feature_names_out()
    )

    # =============================================
    # SHAP
    # =============================================

    explainer = build_explainer(
        clf
    )

    shap_values = explainer.shap_values(
        X_transformed
    )

    shap_row = pd.Series(
        shap_values[selected_idx],
        index=feature_names,
    )

    return shap_row


# =========================================================
# Top Feature Drivers
# =========================================================

def top_shap_features(
    shap_row: pd.Series,
    top_n: int = 5,
):
    """
    Return strongest positive
    and negative churn drivers.
    """

    positive = shap_row.nlargest(
        top_n
    )

    negative = shap_row.nsmallest(
        top_n
    )

    combined = pd.concat([
        positive,
        negative,
    ])

    combined = (
        combined
        .sort_values()
    )

    return combined


# =========================================================
# SHAP Plot Renderer
# =========================================================

def render_shap(
    xgb_result,
    X_inference: pd.DataFrame,
    selected_idx: int,
):
    """
    Render horizontal SHAP bar chart.
    """

    shap_row = compute_shap_importance(
        xgb_result=xgb_result,
        X_inference=X_inference,
        selected_idx=selected_idx,
    )

    top = top_shap_features(
        shap_row
    )

    fig = px.bar(
        top,
        orientation="h",
        title="Top Feature Drivers",
        labels={
            "value": "SHAP Contribution",
            "index": "Feature",
        },
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    # =============================================
    # Raw Feature Contributions
    # =============================================

    with st.expander(
        "Full SHAP Values"
    ):

        st.dataframe(
            shap_row
            .sort_values(
                ascending=False
            )
            .rename(
                "shap_value"
            )
            .reset_index()
        )