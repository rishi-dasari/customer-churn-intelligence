"""Preprocessing for the Telco Customer Churn dataset (and similar tabular churn data)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

TARGET_CANDIDATES = ["Churn", "churn", "Exited", "is_churn", "target"]
ID_CANDIDATES = ["customerID", "CustomerID", "customer_id", "id", "ID"]


def detect_target(df: pd.DataFrame) -> str | None:
    for c in TARGET_CANDIDATES:
        if c in df.columns:
            return c
    return None


def detect_id(df: pd.DataFrame) -> str | None:
    for c in ID_CANDIDATES:
        if c in df.columns:
            return c
    return None


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Telco quirk: TotalCharges is sometimes blank strings
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Strip whitespace in object cols
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip()
    return df


def split_features_target(df: pd.DataFrame):
    df = clean_dataframe(df)
    target = detect_target(df)
    id_col = detect_id(df)

    y = None
    if target is not None:
        raw = df[target]
        if raw.dtype == object:
            y = raw.map(lambda v: 1 if str(v).lower() in {"yes", "true", "1", "churn"} else 0)
        else:
            y = raw.astype(int)
        df = df.drop(columns=[target])

    ids = df[id_col] if id_col else pd.Series(np.arange(len(df)), name="row_id")
    if id_col:
        df = df.drop(columns=[id_col])

    return df, y, ids


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])
