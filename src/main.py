"""
Full pipeline:
- run EDA (auto)
- load & clean (saves cleaned_raw.csv)
- create features (saves features_dataset.csv)
- time-aware split (70/15/15)
- build preprocessor
- baseline (naive t-1, t-7)
- tune/train MLP with TimeSeriesSplit
- refit on train+val, evaluate on test, save model & plots & predictions
"""
import os
import numpy as np
import pandas as pd

from data_load import load_and_clean
from features import prepare_and_save_features
from preprocess import get_feature_lists, build_preprocessor
from model_mlp import build_and_tune, save_model
from evaluate import compute_metrics, plot_pred_vs_actual, plot_residuals_hist, plot_residuals_scatter

# Import EDA function
from eda import run_eda

PROCESSED_DIR = os.path.join("data", "processed")
PRED_PATH = os.path.join(PROCESSED_DIR, "test_predictions.csv")

def time_split(df: pd.DataFrame, train_frac=0.7, val_frac=0.15, test_frac=0.15):
    n = len(df)
    i_train = int(n * train_frac)
    i_val = i_train + int(n * val_frac)
    train = df.iloc[:i_train].reset_index(drop=True)
    val = df.iloc[i_train:i_val].reset_index(drop=True)
    test = df.iloc[i_val:].reset_index(drop=True)
    return train, val, test

def baseline_lookup(full_series, dates, lag):
    preds = []
    for d in dates:
        key = d - pd.Timedelta(days=lag)
        if key in full_series.index:
            preds.append(full_series.loc[key])
        else:
            preds.append(np.nan)
    return np.array(preds, dtype=float)

def run():
    # 0. Run EDA first
    print("Step 0: Running EDA before training...")
    run_eda()

    # 1. Load & clean
    clean_df = load_and_clean()  # saved to data/processed/cleaned_raw.csv

    # 2. Feature engineering (saves features_dataset.csv)
    feat_df = prepare_and_save_features(clean_df)

    # 3. Splits
    train_df, val_df, test_df = time_split(feat_df)
    print("Split sizes (train/val/test):", len(train_df), len(val_df), len(test_df))

    # 4. Preprocessor
    numeric_cols, categorical_cols, feature_cols = get_feature_lists(train_df)
    preproc = build_preprocessor(numeric_cols, categorical_cols)

    X_train = train_df[feature_cols].copy()
    y_train = train_df["sales"].values
    X_val = val_df[feature_cols].copy()
    y_val = val_df["sales"].values
    X_test = test_df[feature_cols].copy()
    y_test = test_df["sales"].values

    # 5. Baselines (naive)
    full_series = feat_df.set_index("date")["sales"]
    test_dates = test_df["date"]
    pred_naive_1 = baseline_lookup(full_series, test_dates, lag=1)
    pred_naive_7 = baseline_lookup(full_series, test_dates, lag=7)

    # baseline metrics
    mask1 = ~np.isnan(pred_naive_1)
    if mask1.sum() > 0:
        print("Naive-1 metrics:", compute_metrics(y_test[mask1], pred_naive_1[mask1]))
    if (~np.isnan(pred_naive_7)).sum() > 0:
        print("Naive-7 metrics:", compute_metrics(y_test[~np.isnan(pred_naive_7)], pred_naive_7[~np.isnan(pred_naive_7)]))

    # 6. Tune on training set (TimeSeriesSplit)
    best_pipe, gs = build_and_tune(preproc, X_train, y_train, cv_splits=5, n_jobs=-1)

    # 7. Refit final model on train+val using best params
    best_params = gs.best_params_
    from sklearn.pipeline import Pipeline
    from sklearn.neural_network import MLPRegressor
    final_pipe = Pipeline(steps=[("preproc", preproc), ("mlp", MLPRegressor(
        random_state=42,
        early_stopping=True,
        max_iter=500,
        hidden_layer_sizes=best_params["mlp__hidden_layer_sizes"],
        alpha=best_params["mlp__alpha"],
        learning_rate_init=best_params["mlp__learning_rate_init"]
    ))])

    X_trainval = pd.concat([X_train, X_val], ignore_index=True)
    y_trainval = np.concatenate([y_train, y_val])
    final_pipe.fit(X_trainval, y_trainval)

    # Save model
    save_model(final_pipe)

    # 8. Evaluate on test
    y_pred_test = final_pipe.predict(X_test)
    metrics = compute_metrics(y_test, y_pred_test)
    print("Final test metrics (MLP):", metrics)

    # Plots
    plot_pred_vs_actual(test_df["date"], y_test, y_pred_test, fname="mlp_pred_vs_actual.png")
    plot_residuals_hist(y_test, y_pred_test, fname="mlp_residuals_hist.png")
    plot_residuals_scatter(y_pred_test, y_test - y_pred_test, fname="mlp_residuals_scatter.png")

    # Save predictions CSV
    out = test_df[["date", "sales"]].copy()
    out["pred_mlp"] = y_pred_test
    out["pred_naive_1"] = pred_naive_1
    out["pred_naive_7"] = pred_naive_7
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    out.to_csv(PRED_PATH, index=False)
    print(f"Saved test predictions to: {PRED_PATH}")

if __name__ == "__main__":
    run()
