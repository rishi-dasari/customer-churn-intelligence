import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
)

from src.synthetic import generate

from src.features import (
    profile_schema,
)

from src.training_data import (
    build_training_matrix,
)

from src.models import (
    train_all,
    temporal_split,
    IDENTIFIER_COLS,
)

from src.ensemble import (
    fit_stacker,
)

from src.app.upload import (
    render_upload_section,
)


# =========================================================
# Cached Matrix Builder
# =========================================================

@st.cache_data
def cached_matrix(*args, **kwargs):

    return build_training_matrix(
        *args,
        **kwargs,
    )


# =========================================================
# Feature Importance Plot
# =========================================================

def render_feature_importance(
    best_tree_model,
    X_train,
):

    clf = (
        best_tree_model.pipeline
        .named_steps["clf"]
    )

    pre = (
        best_tree_model.pipeline
        .named_steps["pre"]
    )

    if not hasattr(
        clf,
        "feature_importances_",
    ):
        return

    feature_names = (
        pre.get_feature_names_out()
    )

    importance = pd.Series(
        clf.feature_importances_,
        index=feature_names,
    )

    importance = (
        importance
        .sort_values(
            ascending=False
        )
        .head(20)
    )

    fig = px.bar(
        importance.sort_values(),
        orientation="h",
        title="Top Features",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# =========================================================
# Main Train Page
# =========================================================

def render_train_page():

    st.header(
        "Train Churn Models"
    )

    # =====================================================
    # Synthetic Data Loader
    # =====================================================

    if st.button(
        "Load Synthetic Data"
    ):

        history_end = pd.Timestamp(
            "2025-01-01"
        )

        synthetic = generate(
            n_customers=1000,
            seed=42,
            history_end=history_end,
        )

        st.session_state[
            "synthetic"
        ] = synthetic

    uploaded = render_upload_section()

    # =====================================================
    # Data Source
    # =====================================================

    if "synthetic" in st.session_state:

        (
            df_customers,
            df_subs,
            df_events,
        ) = st.session_state[
            "synthetic"
        ]

    elif uploaded:

        (
            df_customers,
            df_subs,
            df_events,
        ) = uploaded

    else:

        st.info(
            "Upload CSVs or "
            "load synthetic data."
        )

        return

    # =====================================================
    # Sidebar Controls
    # =====================================================

    n2 = st.sidebar.slider(
        "Prediction Window (days)",
        7,
        90,
        30,
    )

    with st.sidebar.expander(
        "Advanced"
    ):

        n1 = st.slider(
            "Inactivity Threshold",
            7,
            90,
            30,
        )

        cv_folds = st.slider(
            "CV Folds",
            3,
            10,
            5,
        )

        test_months = st.slider(
            "Holdout Months",
            1,
            6,
            2,
        )

    # =====================================================
    # Train
    # =====================================================

    if st.button(
        "Train Ensemble"
    ):

        # =============================================
        # Schema
        # =============================================

        with st.spinner(
            "Profiling schema..."
        ):

            profile = profile_schema(
                df_customers,
                df_subs,
                df_events,
            )

        # =============================================
        # Matrix
        # =============================================

        with st.spinner(
            "Building training matrix..."
        ):

            matrix = cached_matrix(
                df_customers=df_customers,
                df_subs=df_subs,
                df_events=df_events,
                profile=profile,
                n1=n1,
                n2=n2,
            )

        st.success(
            f"Training matrix shape: "
            f"{matrix.shape}"
        )

        # =============================================
        # Temporal Split
        # =============================================

        train_df, test_df = (
            temporal_split(
                matrix,
                test_months=test_months,
            )
        )

        st.write(
            f"Train rows: "
            f"{len(train_df):,}"
        )

        st.write(
            f"Test rows: "
            f"{len(test_df):,}"
        )

        st.write(
            f"Train churn rate: "
            f"{train_df['churned'].mean():.1%}"
        )

        st.write(
            f"Test churn rate: "
            f"{test_df['churned'].mean():.1%}"
        )

        # =============================================
        # Training
        # =============================================

        progress = st.progress(0.0)

        def cb(
            i,
            total,
            name,
        ):

            progress.progress(
                i / total,
                text=f"[{i}/{total}] {name}",
            )

        with st.spinner(
            "Training models..."
        ):

            results = train_all(
                X=train_df.drop(
                    columns=["churned"]
                ),
                y=train_df[
                    "churned"
                ].values,
                n_splits=cv_folds,
                progress_cb=cb,
            )

        # =============================================
        # Ensemble
        # =============================================

        stacker = fit_stacker(
            results,
            train_df[
                "churned"
            ].values,
        )

        # =============================================
        # Save Session State
        # =============================================

        st.session_state[
            "stacker"
        ] = stacker

        st.session_state[
            "results"
        ] = results

        st.session_state[
            "test_df"
        ] = test_df

        st.session_state[
            "profile"
        ] = profile

        st.session_state[
            "raw_data"
        ] = (
            df_customers,
            df_subs,
            df_events,
        )

        st.session_state[
            "params"
        ] = {
            "n1": n1,
            "n2": n2,
        }

        st.session_state[
            "feature_columns"
        ] = (
            train_df
            .drop(columns=["churned"])
            .columns
            .tolist()
        )

        # =============================================
        # Holdout Evaluation
        # =============================================

        X_test = test_df.drop(
            columns=["churned"]
        )

        y_test = test_df[
            "churned"
        ].values

        drop_cols = [
            c
            for c in IDENTIFIER_COLS
            if c in X_test.columns
        ]

        X_test_model = X_test.drop(
            columns=drop_cols
        )

        leaderboard = []

        for r in results:

            probs = (
                r.pipeline
                .predict_proba(
                    X_test_model
                )
            )[:, 1]

            test_auc = roc_auc_score(
                y_test,
                probs,
            )

            leaderboard.append({

                "Model":
                    r.name,

                "CV AUC":
                    round(r.auc, 4),

                "Holdout AUC":
                    round(test_auc, 4),

                "Best F1":
                    round(
                        r.best_f1,
                        4,
                    ),

                "Threshold":
                    round(
                        r.best_threshold,
                        3,
                    ),
            })

        # =============================================
        # Stacker Holdout
        # =============================================

        final, _, _ = (
            stacker.predict_proba(
                X_test
            )
        )

        stack_auc = roc_auc_score(
            y_test,
            final,
        )

        leaderboard.append({

            "Model":
                "Stacked Ensemble",

            "CV AUC":
                round(
                    stacker.meta_auc,
                    4,
                ),

            "Holdout AUC":
                round(
                    stack_auc,
                    4,
                ),

            "Best F1":
                round(
                    stacker.meta_best_f1,
                    4,
                ),

            "Threshold":
                round(
                    stacker.meta_best_threshold,
                    3,
                ),
        })

        # =============================================
        # Leaderboard
        # =============================================

        st.subheader(
            "Leaderboard"
        )

        leaderboard_df = pd.DataFrame(
            leaderboard
        )

        st.dataframe(
            leaderboard_df,
            use_container_width=True,
        )

        # =============================================
        # Threshold Slider
        # =============================================

        threshold = st.slider(
            "Classification Threshold",
            0.01,
            0.99,
            float(
                stacker
                .meta_best_threshold
            ),
        )

        preds = (
            final >= threshold
        ).astype(int)

        # =============================================
        # Confusion Matrix
        # =============================================

        cm = confusion_matrix(
            y_test,
            preds,
        )

        fig = px.imshow(
            cm,
            text_auto=True,
            title="Confusion Matrix",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        # =============================================
        # Probability Distribution
        # =============================================

        hist = px.histogram(
            final,
            nbins=40,
            title="Predicted Probability Distribution",
        )

        st.plotly_chart(
            hist,
            use_container_width=True,
        )

        # =============================================
        # Best Tree Model
        # =============================================

        tree_candidates = [
            r
            for r in results
            if hasattr(
                r.pipeline
                .named_steps["clf"],
                "feature_importances_",
            )
        ]

        if tree_candidates:

            best_tree = max(
                tree_candidates,
                key=lambda r: r.auc,
            )

            render_feature_importance(
                best_tree,
                train_df.drop(
                    columns=["churned"]
                ),
            )

        # =============================================
        # Summary Banner
        # =============================================

        st.subheader(
            "Summary"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Subscriptions",
            f"{len(matrix):,}",
        )

        c2.metric(
            "High Risk Subs",
            int(
                (final >= threshold)
                .sum()
            ),
        )

        c3.metric(
            "Average Risk",
            f"{final.mean():.1%}",
        )

        c4.metric(
            "Best Holdout AUC",
            f"{leaderboard_df['Holdout AUC'].max():.4f}",
        )