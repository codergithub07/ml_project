"""
EDA Module - Exploratory Data Analysis
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer

def load_data():
    """Load the Breast Cancer Wisconsin dataset"""
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    return df, data.feature_names, data.target_names

def get_basic_info(df):
    """Get basic information about the dataset"""
    info = {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'missing_values': df.isnull().sum().sum(),
        'duplicates': df.duplicated().sum(),
        'target_distribution': df['target'].value_counts().to_dict()
    }
    return info

def plot_target_distribution(df):
    """Plot target variable distribution"""
    fig, ax = plt.subplots(figsize=(8, 5))
    target_counts = df['target'].value_counts()
    colors = ['#FF6B6B', '#4ECDC4']
    ax.bar(target_counts.index, target_counts.values, color=colors, alpha=0.8)
    ax.set_xlabel('Target Class', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Target Distribution (0=Malignant, 1=Benign)', fontsize=14, fontweight='bold')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Malignant', 'Benign'])
    plt.tight_layout()
    return fig

def plot_correlation_matrix(df):
    """Plot correlation matrix for top features"""
    # Select only numeric columns and top 10 features
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns[:10]
    corr = df[numeric_cols].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
                square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title('Correlation Matrix (Top 10 Features)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig

def get_statistics(df):
    """Get statistical summary"""
    return df.describe()
