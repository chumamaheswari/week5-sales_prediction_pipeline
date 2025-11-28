"""
Train and tune an MLPRegressor using TimeSeriesSplit. Saves final fitted model to models/mlp_pipeline.joblib
"""
import os
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV

MODEL_DIR = os.path.join("models")
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, "mlp_pipeline.joblib")

def build_and_tune(preprocessor, X_train, y_train, cv_splits=5, n_jobs=1):
    mlp = MLPRegressor(random_state=42, early_stopping=True, max_iter=500)
    pipe = Pipeline([("preproc", preprocessor), ("mlp", mlp)])
    param_grid = {
        "mlp__hidden_layer_sizes": [(32,), (64,), (64,32)],
        "mlp__alpha": [1e-4, 1e-3],
        "mlp__learning_rate_init": [1e-3, 1e-2]
    }
    tscv = TimeSeriesSplit(n_splits=cv_splits)
    gs = GridSearchCV(pipe, param_grid, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=n_jobs, verbose=1)
    gs.fit(X_train, y_train)
    print("Best params:", gs.best_params_)
    print("Best CV score (neg MAE):", gs.best_score_)
    return gs.best_estimator_, gs

def save_model(model, path: str = MODEL_PATH):
    joblib.dump(model, path)
    print(f"Saved trained pipeline to: {path}")
    return path
