import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def quick_overview(df: pd.DataFrame):
    """Return basic overview: head, shape, dtypes, missing, description."""
    return {
        "head": df.head(),
        "shape": df.shape,
        "dtypes": df.dtypes,
        "missing": df.isnull().sum(),
        "describe": df.describe(include='all')
    }


def plot_histograms(df: pd.DataFrame, max_cols=10, figsize=(12, 8)):
    numeric = df.select_dtypes(include=['number']).columns.tolist()[:max_cols]
    if not numeric:
        return None
    df[numeric].hist(bins=20, figsize=figsize)
    plt.tight_layout()
    return plt


def plot_correlation(df: pd.DataFrame, figsize=(8, 6)):
    numeric = df.select_dtypes(include=['number'])
    if numeric.shape[1] < 2:
        return None
    corr = numeric.corr()
    plt.figure(figsize=figsize)
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
    plt.tight_layout()
    return plt


def pairplot_sample(df: pd.DataFrame, hue=None, sample_frac=0.3):
    dfp = df.sample(frac=sample_frac) if 0 < sample_frac < 1 else df
    try:
        g = sns.pairplot(dfp, hue=hue)
        return g
    except Exception:
        return None
