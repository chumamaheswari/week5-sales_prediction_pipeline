"""
Evaluation metrics and plotting utilities. Saves plots to figures/ and shows them.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FIG_DIR = os.path.join("figures", "model")
os.makedirs(FIG_DIR, exist_ok=True)

def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    # MAPE (guard zero)
    y_true_arr = np.array(y_true)
    mask = y_true_arr != 0
    mape = (np.abs((y_true_arr[mask] - np.array(y_pred)[mask]) / y_true_arr[mask]).mean() * 100) if mask.any() else np.nan
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE(%)": mape}

def plot_pred_vs_actual(dates, y_true, y_pred, fname="pred_vs_actual.png"):
    plt.figure(figsize=(12,5))
    plt.plot(dates, y_true, label="Actual")
    plt.plot(dates, y_pred, label="Predicted", alpha=0.8)
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.title("Predicted vs Actual Sales")
    plt.legend()
    path = os.path.join(FIG_DIR, fname)
    plt.tight_layout()
    plt.savefig(path)
    print(f"Saved plot: {path}")
    plt.show()
    plt.close()

def plot_residuals_hist(y_true, y_pred, fname="residuals_hist.png"):
    residuals = np.array(y_true) - np.array(y_pred)
    plt.figure(figsize=(8,4))
    plt.hist(residuals, bins=40, edgecolor="black")
    plt.xlabel("Residual (Actual - Predicted)")
    plt.title("Residuals Distribution")
    path = os.path.join(FIG_DIR, fname)
    plt.tight_layout()
    plt.savefig(path)
    print(f"Saved plot: {path}")
    plt.show()
    plt.close()

def plot_residuals_scatter(y_pred, residuals, fname="residuals_scatter.png"):
    plt.figure(figsize=(8,4))
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.xlabel("Predicted")
    plt.ylabel("Residual")
    plt.title("Residuals vs Predicted")
    path = os.path.join(FIG_DIR, fname)
    plt.tight_layout()
    plt.savefig(path)
    print(f"Saved plot: {path}")
    plt.show()
    plt.close()
