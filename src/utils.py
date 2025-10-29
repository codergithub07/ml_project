"""Utility functions: dataset loading and preprocessing."""
import pandas as pd
from typing import Tuple


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def basic_preprocess(df: pd.DataFrame, drop_threshold=0.5) -> pd.DataFrame:
    """Simple preprocessing:
    - drop columns with > drop_threshold fraction missing
    - fill numeric NaNs with median, categorical with mode
    """
    df = df.copy()
    # drop columns with too many missing
    to_drop = [c for c in df.columns if df[c].isnull().mean() > drop_threshold]
    df = df.drop(columns=to_drop)

    for c in df.columns:
        if df[c].dtype.name in ('float64', 'int64'):
            df[c] = df[c].fillna(df[c].median())
        else:
            df[c] = df[c].fillna(df[c].mode().iloc[0] if not df[c].mode().empty else '')

    # Encode categorical columns lightly (pandas factorize) — Streamlit will warn if needed
    for c in df.select_dtypes(include=['object', 'category']).columns:
        df[c], _ = pd.factorize(df[c])

    return df


def split_X_y(df: pd.DataFrame, target_column: str):
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y
