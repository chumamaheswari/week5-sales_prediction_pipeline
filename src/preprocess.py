"""
Leakage-safe preprocessor with guaranteed dtype consistency for OneHotEncoder.
"""

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.preprocessing import FunctionTransformer


# Convert all categorical columns to string inside the transformer
def enforce_string(X):
    return X.astype(str)


def get_feature_lists(df: pd.DataFrame):
    feature_cols = [c for c in df.columns if c not in ("date", "sales")]

    categorical_cols = [
        c for c in feature_cols
        if c in ("day_of_week", "month", "week_of_year", "is_weekend")
    ]

    numeric_cols = [c for c in feature_cols if c not in categorical_cols]

    return numeric_cols, categorical_cols, feature_cols


def build_preprocessor(numeric_cols, categorical_cols):

    # Numeric pipeline
    numeric_transform = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Categorical pipeline
    categorical_transform = Pipeline(steps=[
        ("to_str", FunctionTransformer(enforce_string, validate=False)),  # <─ FIX
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    # ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transform, numeric_cols),
            ("cat", categorical_transform, categorical_cols),
        ]
    )

    return preprocessor
