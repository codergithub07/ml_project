# ML Mini Project

This repository contains a small, modular machine learning mini-project demonstrating:

- Problem analysis / EDA
- Model development and hyperparameter tuning across multiple classifiers
- Comparative model evaluation and export (joblib)
- A Streamlit GUI to upload data, run EDA, train models and download the best model

Files added:
- `src/eda.py` — EDA helpers (overview, histograms, correlation, pairplot)
- `src/utils.py` — data loaders and light preprocessing
- `src/models.py` — training multiple classifiers with simple GridSearchCV and helpers to save best model
- `train_and_save.py` — sample trainer using Iris dataset; saves best model to `models/best_model.joblib`
- `app.py` — Streamlit app to run everything from a web UI
- `requirements.txt` — required Python packages

Quick start (local):

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run the sample trainer (trains on Iris and saves best model):

```bash
python train_and_save.py
```

3. Run the Streamlit app:

```bash
streamlit run app.py
```

Notes:
- The Streamlit app allows CSV upload or using the Iris example dataset. Select the target column, run preprocessing/EDA and train models. The best model is saved under `models/best_model.joblib` and can be downloaded.
- The project can be extended: add more datasets, richer preprocessing, cross-validation strategies, and more exhaustive hyperparameter grids.
