"""
Load raw CSV from data/raw/, detect date & sales columns, do light cleaning,
save cleaned CSV to data/processed/cleaned_raw.csv and return DataFrame.

Expectations:
- User places the Kaggle CSV file in data/raw/
- The script attempts to find date and sales columns automatically.
"""
import os
from typing import Optional
import pandas as pd

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
CLEANED_PATH = os.path.join(PROCESSED_DIR, "cleaned_raw.csv")

# Candidate column names (common)
DATE_CANDIDATES = ["Order Date", "OrderDate", "order_date", "order date", "date"]
SALES_CANDIDATES = ["Sales", "sales", "Amount", "amount", "Total", "total"]

def _find_file_in_raw() -> str:
    files = [f for f in os.listdir(RAW_DIR) if f.endswith(".csv")]
    if not files:
        raise FileNotFoundError(f"No CSV files found in {RAW_DIR}. Put the Kaggle CSV there.")
    # Use first CSV found
    return os.path.join(RAW_DIR, files[0])

def _detect_column(df: pd.DataFrame, candidates):
    # Match known candidates
    for c in candidates:
        if c in df.columns:
            return c
    # Try auto-detect date-like columns
    for c in df.columns:
        try:
            pd.to_datetime(df[c])
            return c
        except Exception:
            pass
    return None

def load_and_clean(save: bool = True, csv_path: Optional[str] = None) -> pd.DataFrame:
    path = csv_path or _find_file_in_raw()
    print(f"Loading raw CSV: {path}")

    # -----------------------------------------------------------------------
    # FIX FOR YOUR ERROR — robust CSV loading with encoding fallbacks
    # -----------------------------------------------------------------------
    try:
        df = pd.read_csv(path, encoding="latin1")
    except UnicodeDecodeError:
        print("⚠ Encoding error with latin1. Retrying with encoding_errors='ignore'...")
        df = pd.read_csv(path, encoding_errors="ignore")
    # -----------------------------------------------------------------------

    df_columns = df.columns.tolist()

    # ------------------------- DATE COLUMN ---------------------------------
    date_col = _detect_column(df, DATE_CANDIDATES)
    if date_col is None:
        raise ValueError(
            "Could not detect a date column. Ensure your CSV has a valid date column "
            "(e.g., 'Order Date')."
        )

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).copy()
    df = df.rename(columns={date_col: "date"})

    # ------------------------- SALES COLUMN --------------------------------
    sales_col = _detect_column(df, SALES_CANDIDATES)
    if sales_col is None:
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not numeric_cols:
            raise ValueError("No numeric columns found to use as 'sales'. Add a 'Sales' column.")

        sales_col = max(numeric_cols, key=lambda c: df[c].abs().mean())
        print(f"No 'Sales' column found. Using numeric column '{sales_col}' as sales.")

    df = df.rename(columns={sales_col: "sales"})
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")

    df = df.dropna(subset=["sales"]).copy()
    df = df.sort_values("date").reset_index(drop=True)

    # ------------------------- SAVE CLEANED CSV ----------------------------
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    if save:
        df.to_csv(CLEANED_PATH, index=False)
        print(f"Saved cleaned data to: {CLEANED_PATH}")

    return df
