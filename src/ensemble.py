from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
)

from src.models import (
    ModelResult,
    IDENTIFIER_COLS,
)


# =========================================================
# Stacked Ensemble
# =========================================================

@dataclass
class StackedEnsemble:

    base_models: list[ModelResult]
    meta_learner: LogisticRegression

    meta_auc: float
    meta_best_f1: float
    meta_best_threshold: float

    feature_names: list[str]

    # =====================================================
    # Predict
    # =====================================================

    def predict_proba(
        self,
        X: pd.DataFrame,
    ):

        X = X.drop(
            columns=[
                c
                for c in (
                    "subscription_id",
                    "as_of_date",
                )
                if c in X.columns
            ]
        )

        per_model = {}

        meta_features = []

        for result in self.base_models:

            probs = (
                result.pipeline
                .predict_proba(X)
            )[:, 1]

            per_model[
                result.name
            ] = probs

            meta_features.append(probs)

        meta_X = np.column_stack(
            meta_features
        )

        final = (
            self.meta_learner
            .predict_proba(meta_X)
        )[:, 1]

        consensus = meta_X.mean(axis=1)

        return (
            final,
            consensus,
            per_model,
        )


# =========================================================
# Fit Stacker
# =========================================================

def fit_stacker(
    results: list[ModelResult],
    y: np.ndarray,
) -> StackedEnsemble:

    # =====================================================
    # Build Meta Features
    # =====================================================

    meta_X = np.column_stack([
        r.oof_proba
        for r in results
    ])

    feature_names = [
        r.name
        for r in results
    ]

    # =====================================================
    # Meta Learner
    # =====================================================

    meta = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )

    meta.fit(meta_X, y)

    meta_proba = (
        meta.predict_proba(meta_X)
    )[:, 1]

    # =====================================================
    # Metrics
    # =====================================================

    meta_auc = roc_auc_score(
        y,
        meta_proba,
    )

    precisions, recalls, thresholds = (
        precision_recall_curve(
            y,
            meta_proba,
        )
    )

    f1_scores = (
        2
        * precisions
        * recalls
        / (precisions + recalls + 1e-9)
    )

    best_idx = f1_scores.argmax()

    meta_best_f1 = float(
        f1_scores[best_idx]
    )

    meta_best_threshold = (
        float(thresholds[best_idx])
        if best_idx < len(thresholds)
        else 0.5
    )

    # =====================================================
    # Return
    # =====================================================

    return StackedEnsemble(
        base_models=results,
        meta_learner=meta,
        meta_auc=float(meta_auc),
        meta_best_f1=meta_best_f1,
        meta_best_threshold=meta_best_threshold,
        feature_names=feature_names,
    )


# =========================================================
# Test Block
# =========================================================

if __name__ == "__main__":

    from src.synthetic import generate
    from src.features import profile_schema
    from src.training_data import (
        build_training_matrix,
    )
    from src.models import (
        temporal_split,
        train_all,
    )

    history_end = pd.Timestamp(
        "2025-01-01"
    )

    df_customers, df_subs, df_events = generate(
        n_customers=500,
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

    train, test = temporal_split(
        matrix,
        test_months=2,
    )

    X_train = train.drop(
        columns=["churned"]
    )

    y_train = train["churned"].values

    results = train_all(
        X=X_train,
        y=y_train,
        n_splits=5,
        progress_cb=lambda i, t, n:
            print(f"[{i}/{t}] {n}"),
    )

    stacker = fit_stacker(
        results,
        y_train,
    )

    print(
        f"\nStacker AUC: "
        f"{stacker.meta_auc:.4f}"
    )

    print(
        f"Stacker best F1: "
        f"{stacker.meta_best_f1:.4f} "
        f"@ threshold "
        f"{stacker.meta_best_threshold:.3f}"
    )

    X_test = test.drop(
        columns=["churned"]
    )

    y_test = test["churned"].values

    final, consensus, per_model = (
        stacker.predict_proba(
            X_test
        )
    )

    test_auc = roc_auc_score(
        y_test,
        final,
    )

    print(
        f"\nStacker holdout AUC: "
        f"{test_auc:.4f}"
    )

