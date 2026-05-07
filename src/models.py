from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from sklearn.model_selection import (
    cross_val_predict,
    StratifiedKFold,
    GroupKFold,
)

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    f1_score,
    precision_recall_curve,
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from xgboost import XGBClassifier


# =========================================================
# Constants
# =========================================================

IDENTIFIER_COLS = (
    "subscription_id",
    "as_of_date",
)


# =========================================================
# Result Container
# =========================================================

@dataclass
class ModelResult:
    name: str
    pipeline: Pipeline
    oof_proba: np.ndarray
    auc: float
    accuracy: float
    f1: float
    best_f1: float
    best_threshold: float


# =========================================================
# Preprocessor
# =========================================================

def build_preprocessor(
    X: pd.DataFrame,
) -> ColumnTransformer:

    numeric_cols = X.columns.tolist()

    numeric_pipe = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
    ])

    return ColumnTransformer([
        (
            "num",
            numeric_pipe,
            numeric_cols,
        ),
    ])


# =========================================================
# Model Zoo
# =========================================================

def model_zoo(
    random_state: int = 42,
    scale_pos_weight: float = 1.0,
) -> dict:

    return {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            n_jobs=-1,
            class_weight="balanced",
            random_state=random_state,
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            random_state=random_state,
        ),

        # No class_weight support.
        # Threshold tuning later if desired.

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.08,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=random_state,
            scale_pos_weight=scale_pos_weight,
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            class_weight="balanced",
            random_state=random_state,
        ),

        # No class_weight support.

        "KNN": KNeighborsClassifier(
            n_neighbors=15,
        ),

        # No class_weight support.

        "Naive Bayes": GaussianNB(),
    }


# =========================================================
# Train All Models
# =========================================================

def train_all(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: pd.Series | None = None,
    n_splits: int = 5,
    progress_cb=None,
) -> list[ModelResult]:
    """
    Train model zoo using
    cross-validated OOF predictions.

    If subscription_id exists in X,
    GroupKFold is automatically used.
    """

    present_ids = [
        c
        for c in IDENTIFIER_COLS
        if c in X.columns
    ]

    if (
        "subscription_id"
        in present_ids
        and groups is None
    ):
        groups = X["subscription_id"]

    if present_ids:

        X = X.drop(
            columns=present_ids
        )

    # =====================================================
    # Cross-Validation Strategy
    # =====================================================

    if groups is None:

        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42,
        )

        cv_kwargs = {}

    else:

        cv = GroupKFold(
            n_splits=n_splits
        )

        cv_kwargs = {
            "groups": groups
        }

    # =====================================================
    # Class Imbalance
    # =====================================================

    pos_rate = y.mean()

    scale_pos_weight = (
        (1 - pos_rate)
        / max(pos_rate, 1e-6)
    )

    zoo = model_zoo(
        scale_pos_weight=scale_pos_weight
    )

    results = []

    # =====================================================
    # Train Models
    # =====================================================

    for i, (name, est) in enumerate(
        zoo.items(),
        start=1,
    ):

        if progress_cb:
            progress_cb(
                i,
                len(zoo),
                name,
            )

        pre = build_preprocessor(X)

        pipe = Pipeline([
            ("pre", pre),
            ("clf", est),
        ])

        oof = cross_val_predict(
            pipe,
            X,
            y,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
            **cv_kwargs,
        )[:, 1]

        pipe.fit(X, y)

        auc = roc_auc_score(y, oof)

        preds = (oof >= 0.5).astype(int)

        precisions, recalls, thresholds = (
            precision_recall_curve(y, oof)
        )

        f1_scores = (
            2
            * precisions
            * recalls
            / (precisions + recalls + 1e-9)
        )

        best_idx = f1_scores.argmax()

        best_f1 = f1_scores[best_idx]

        best_threshold = (
            thresholds[best_idx]
            if best_idx < len(thresholds)
            else 0.5
        )

        results.append(
            ModelResult(
                name=name,
                pipeline=pipe,
                oof_proba=oof,
                auc=auc,
                accuracy=accuracy_score(
                    y,
                    preds,
                ),
                f1=f1_score(
                    y,
                    preds,
                ),
                best_f1=float(best_f1),
                best_threshold=float(best_threshold),
            )
        )

    return results


# =========================================================
# Temporal Split
# =========================================================

def temporal_split(
    matrix: pd.DataFrame,
    test_months: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Last `test_months`
    snapshots become holdout.
    """

    dates = sorted(
        matrix["as_of_date"]
        .unique()
    )

    if len(dates) <= test_months:

        raise ValueError(
            f"Need >{test_months} snapshots, "
            f"got {len(dates)}"
        )

    cutoff = dates[-test_months]

    train = matrix[
        matrix["as_of_date"]
        < cutoff
    ].copy()

    test = matrix[
        matrix["as_of_date"]
        >= cutoff
    ].copy()

    return train, test

# =========================================================
# Test Block
# =========================================================

if __name__ == "__main__":

    from src.synthetic import generate
    from src.features import profile_schema
    from src.training_data import (
        build_training_matrix,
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

    print(
        f"\nMatrix shape: "
        f"{matrix.shape}"
    )

    print(
        f"Churn rate: "
        f"{matrix['churned'].mean():.1%}"
    )

    train, test = temporal_split(
        matrix,
        test_months=2,
    )

    print(
        f"\nTrain: {train.shape}, "
        f"Test: {test.shape}"
    )

    print(
        f"Train churn rate: "
        f"{train['churned'].mean():.1%}"
    )

    print(
        f"Test churn rate: "
        f"{test['churned'].mean():.1%}"
    )

    X = train.drop(
        columns=["churned"]
    )

    y = train["churned"].values

    results = train_all(
        X=X,
        y=y,
        n_splits=5,
        progress_cb=lambda i, t, n:
            print(f"[{i}/{t}] {n}"),
    )

    print("\nLeaderboard:\n")

    for r in sorted(
        results,
        key=lambda r: -r.auc,
    ):

        print(
            f"{r.name:25s} "
            f"AUC={r.auc:.4f}  "
            f"F1@0.5={r.f1:.4f}  "
            f"BEST_F1={r.best_f1:.4f}  "
            f"THRESH={r.best_threshold:.3f}"
        )
    
    X_test = test.drop(
    columns=["churned"]
    )

    y_test = test["churned"].values

    drop_cols = [
        c
        for c in IDENTIFIER_COLS
        if c in X_test.columns
    ]

    X_test_model = X_test.drop(
        columns=drop_cols
    )

    print("\nHOLDOUT TEST AUC\n")

    for r in results:

        test_proba = (
            r.pipeline
            .predict_proba(X_test_model)
        )[:, 1]

        test_auc = roc_auc_score(
            y_test,
            test_proba,
        )

        print(
            f"{r.name:25s} "
            f"test_AUC={test_auc:.4f}"
        )