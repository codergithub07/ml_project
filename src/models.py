"""Model training and evaluation helpers."""
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from joblib import dump


DEFAULT_PARAM_GRIDS = {
    'LogisticRegression': {'C': [0.01, 0.1, 1, 10], 'solver': ['liblinear']},
    'DecisionTree': {'max_depth': [None, 3, 5, 10]},
    'RandomForest': {'n_estimators': [50, 100], 'max_depth': [None, 5, 10]},
    'SVC': {'C': [0.1, 1, 10], 'kernel': ['rbf', 'linear']},
    'GradientBoosting': {'n_estimators': [50, 100], 'learning_rate': [0.01, 0.1]},
    'AdaBoost': {'n_estimators': [50, 100]},
    'KNN': {'n_neighbors': [3, 5, 7]},
    'GaussianNB': {}
}


def _get_estimators():
    return {
        'LogisticRegression': LogisticRegression(max_iter=1000),
        'DecisionTree': DecisionTreeClassifier(),
        'RandomForest': RandomForestClassifier(),
        'SVC': SVC(probability=True),
        'GradientBoosting': GradientBoostingClassifier(),
        'AdaBoost': AdaBoostClassifier(),
        'KNN': KNeighborsClassifier(),
        'GaussianNB': GaussianNB()
    }


def train_and_compare(X: pd.DataFrame, y: pd.Series, test_size=0.2, random_state=42, n_jobs=1) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train multiple classifiers with GridSearchCV, return results and best estimators.

    Returns:
        results: dict mapping model name -> metrics (accuracy, report)
        best_models: dict mapping model name -> trained estimator
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y if len(np.unique(y))>1 else None)

    estimators = _get_estimators()
    results = {}
    best_models = {}

    for name, estimator in estimators.items():
        grid = DEFAULT_PARAM_GRIDS.get(name, {})
        if grid:
            cv = GridSearchCV(estimator, grid, cv=3, n_jobs=n_jobs)
            cv.fit(X_train, y_train)
            best = cv.best_estimator_
        else:
            # no grid: fit default
            estimator.fit(X_train, y_train)
            best = estimator

        preds = best.predict(X_test)
        acc = accuracy_score(y_test, preds)
        report = classification_report(y_test, preds, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, preds)

        results[name] = {
            'accuracy': acc,
            'report': report,
            'confusion_matrix': cm,
            'best_params': getattr(best, 'get_params', lambda: {})()
        }
        best_models[name] = best

    return results, best_models


def pick_and_save_best(results: Dict[str, Any], best_models: Dict[str, Any], save_path='models/best_model.joblib') -> str:
    """Pick the best model by accuracy and save it using joblib. Returns the path."""
    best_name = max(results.items(), key=lambda x: x[1]['accuracy'])[0]
    best_model = best_models[best_name]
    dump({'model': best_model, 'name': best_name}, save_path)
    return save_path
