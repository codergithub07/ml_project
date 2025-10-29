"""Sample trainer script: trains on Iris dataset and saves best model."""
from sklearn.datasets import load_iris
import pandas as pd
from src.models import train_and_compare, pick_and_save_best
import os


def main():
    data = load_iris()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target

    X = df.drop(columns=['target'])
    y = df['target']

    results, best_models = train_and_compare(X, y, test_size=0.2, n_jobs=1)

    os.makedirs('models', exist_ok=True)
    path = pick_and_save_best(results, best_models, save_path='models/best_model.joblib')
    print('Saved best model to', path)
    # print brief comparison
    for name, res in results.items():
        print(f"{name}: accuracy={res['accuracy']:.4f}")


if __name__ == '__main__':
    main()
