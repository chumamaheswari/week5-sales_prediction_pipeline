"""
EDA script that shows plots (plt.show()) and saves them in figures/eda/
Skips plots if they already exist to save time.
"""
import os
import matplotlib.pyplot as plt
import pandas as pd

from data_load import load_and_clean
from features import prepare_and_save_features

EDA_DIR = os.path.join("figures", "eda")
os.makedirs(EDA_DIR, exist_ok=True)

def save_show(name):
    path = os.path.join(EDA_DIR, name)
    if os.path.exists(path):
        print(f"Skipping (already exists): {path}")
        return
    plt.tight_layout()
    plt.savefig(path)
    print(f"Saved: {path}")
    plt.show()
    plt.close()

def run_eda():
    print("Running EDA...")
    df = load_and_clean()  # also saves cleaned_raw.csv
    print("Loaded cleaned data shape:", df.shape)
    print(df.describe())

    # time series
    plt.figure(figsize=(12,5))
    plt.plot(df["date"], df["sales"])
    plt.title("Daily Sales (raw)")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    save_show("daily_sales.png")

    # distribution
    plt.figure(figsize=(8,4))
    plt.hist(df["sales"], bins=40, edgecolor="black")
    plt.title("Sales Distribution")
    save_show("sales_hist.png")

    # rolling means
    df_idx = df.set_index("date")
    df_idx["roll_7"] = df_idx["sales"].rolling(7).mean()
    df_idx["roll_30"] = df_idx["sales"].rolling(30).mean()

    plt.figure(figsize=(12,5))
    plt.plot(df_idx.index, df_idx["sales"], alpha=0.4, label="Daily")
    plt.plot(df_idx.index, df_idx["roll_7"], label="7-day mean")
    plt.plot(df_idx.index, df_idx["roll_30"], label="30-day mean")
    plt.legend()
    plt.title("Rolling Means")
    save_show("rolling_means.png")

    # create and save features for correlation heatmap later
    feat_df = prepare_and_save_features(df)
    print("Feature dataset shape:", feat_df.shape)

    # day of week seasonality
    feat_df["day_of_week"] = feat_df["date"].dt.dayofweek
    dow = feat_df.groupby("day_of_week")["sales"].mean()
    plt.figure(figsize=(8,4))
    plt.plot(dow.index, dow.values, marker="o")
    plt.title("Average Sales by Day of Week")
    save_show("avg_by_dow.png")

    # month seasonality
    feat_df["month"] = feat_df["date"].dt.month
    mon = feat_df.groupby("month")["sales"].mean()
    plt.figure(figsize=(8,4))
    plt.plot(mon.index, mon.values, marker="o")
    plt.title("Average Sales by Month")
    save_show("avg_by_month.png")

    # correlation heatmap (simple)
    corr = feat_df.drop(columns=["date"]).corr()
    plt.figure(figsize=(10,8))
    plt.imshow(corr, cmap="coolwarm", interpolation="nearest")
    plt.colorbar()
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.title("Correlation Heatmap (features)")
    save_show("corr_heatmap.png")

    print("EDA done. Plots saved to figures/eda/ and features saved to data/processed/features_dataset.csv")

if __name__ == "__main__":
    run_eda()
