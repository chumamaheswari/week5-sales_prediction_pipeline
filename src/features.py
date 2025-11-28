"""
Create calendar, lag, and rolling features and save the features dataset to:
data/processed/features_dataset.csv
"""
import os
from typing import List
import pandas as pd
import numpy as np

PROCESSED_DIR = os.path.join("data", "processed")
FEATURES_PATH = os.path.join(PROCESSED_DIR, "features_dataset.csv")

def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["day_of_week"] = df["date"].dt.dayofweek  # 0 = Monday
    df["is_weekend"] = df["day_of_week"].isin([5,6]).astype(int)
    df["month"] = df["date"].dt.month
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    return df

def create_lag_rolling(df: pd.DataFrame, lags: List[int] = [1,7], rolling_windows: List[int] = [7,14,28]) -> pd.DataFrame:
    df = df.copy().set_index("date")
    for lag in lags:
        df[f"sales_lag_{lag}"] = df["sales"].shift(lag)
    for w in rolling_windows:
        # use .shift(1) so rolling features do not include current day's value (leakage-safe)
        df[f"sales_roll_mean_{w}"] = df["sales"].shift(1).rolling(window=w, min_periods=1).mean()
        df[f"sales_roll_std_{w}"] = df["sales"].shift(1).rolling(window=w, min_periods=1).std().fillna(0)
    df = df.reset_index()
    return df

def prepare_and_save_features(clean_df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    df = clean_df.copy()
    # ensure daily frequency: aggregate by day to avoid duplicates if transaction level
    df_daily = df.groupby(pd.Grouper(key="date", freq="D"))["sales"].sum().reset_index()
    # create time features
    df_daily = create_time_features(df_daily)
    # create lag & rolling
    df_daily = create_lag_rolling(df_daily)
    # drop rows with NaN in lag features (i.e., earliest rows)
    lag_cols = [c for c in df_daily.columns if c.startswith("sales_lag_")]
    df_daily = df_daily.dropna(subset=lag_cols).reset_index(drop=True)
    # save to processed
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    if save:
        df_daily.to_csv(FEATURES_PATH, index=False)
        print(f"Saved feature-engineered dataset to: {FEATURES_PATH}")
    return df_daily
