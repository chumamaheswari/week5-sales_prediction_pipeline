# Sales Prediction Pipeline

Neural‑network based sales forecasting pipeline  
Dataset: Store Sales Forecasting (from Kaggle) — real retail sales data  
Link: https://www.kaggle.com/datasets/tanayatipre/store-sales-forecasting-dataset  

---

## 📦 Project Structure

sales_prediction_pipeline/
├── data/
│ ├── raw/
│ │ └── stores_sales_forecasting.csv ← original Kaggle CSV file (you supply)
│ └── processed/
│ ├── cleaned_raw.csv ← cleaned version of raw data
│ ├── features_dataset.csv ← feature‑engineered dataset (calendar, lag, rolling)
│ └── test_predictions.csv ← final test period predictions + baselines
├── figures/
│ ├── eda/ ← exploratory data analysis plots (time‑series, distribution, seasonality, etc.)
│ └── model/ ← model evaluation plots (predicted vs actual, residuals, etc.)
├── models/
│ └── mlp_pipeline.joblib ← trained MLP pipeline (preprocessor + model)
├── src/ ← all source scripts
│ ├── data_load.py
│ ├── features.py
│ ├── preprocess.py
│ ├── eda.py
│ ├── model_mlp.py
│ ├── evaluate.py
│ └── main.py
├── requirements.txt
└── README.md ← this file


---

## 🎯 Project Objective

- Build a time‑aware, leakage‑safe regression pipeline to forecast future retail sales using historical data.  
- Demonstrate: exploratory data analysis (EDA), feature engineering (calendar, lag, rolling), baseline models, a neural‑network model, and clear evaluation.  
- Provide reusable artifacts: cleaned data, features, trained model, predictions, and plots — suitable for business reporting.

---

## 📥 Dataset

- Name: *Store Sales Forecasting Dataset*  
- Source: Kaggle — [https://www.kaggle.com/datasets/tanayatipre/store-sales-forecasting-dataset](https://www.kaggle.com/datasets/tanayatipre/store-sales-forecasting-dataset)  
- Usage: Download the CSV and place it under `data/raw/`, e.g.:  


data/raw/stores_sales_forecasting.csv


- The pipeline automatically loads, cleans, and processes this file.

---

## 🔧 Setup

1. **Clone the repository**  
 ```bash
 git clone <your_repo_url>
 cd sales_prediction_pipeline


2. Create a virtual environment & activate

python3 -m venv .venv         # or `python -m venv .venv`
source .venv/bin/activate     # On Windows use `.venv\Scripts\activate`


3. Install dependencies

pip install -r requirements.txt


Place dataset CSV
Copy the downloaded Kaggle CSV to data/raw/ (rename to stores_sales_forecasting.csv if needed).

4. 🚀 Running the Pipeline

From the project root:

python src/main.py


This runs the full workflow:

EDA (exploratory data analysis — saves plots under figures/eda/)

Data cleaning (saves cleaned data)

Feature engineering (calendar, lag, rolling — saves features dataset)

Train / validation / test time-aware split

Baseline models (naïve lag‑1 and lag‑7 predictions)

Neural network training with hyperparameter tuning (via TimeSeriesSplit)

Final model fit on train + validation

Test set evaluation (MAE, RMSE, R², MAPE)

Save model pipeline, predictions, and evaluation plots

Output Files

data/processed/cleaned_raw.csv — cleaned raw data

data/processed/features_dataset.csv — feature‑engineered data

data/processed/test_predictions.csv — test set predictions + baselines

models/mlp_pipeline.joblib — serialized trained model pipeline

figures/eda/ — EDA plots (time series, distribution, seasonality, etc.)

figures/model/ — model evaluation plots

📊 What’s Included / What to Expect

EDA insights: time‑series trend, sales distribution, weekly/monthly seasonality, rolling stats, correlation heatmap.

Baselines: naïve lag‑1 and lag‑7 predictions for sanity check.

Neural‑network regressor: MLPRegressor (or similar) — configurable via hyperparameters.

Leakage-safe pipeline: preprocessing (imputation, scaling, encoding) + feature engineering + model inside a safe workflow.

Time-aware split & CV: ensures no future leakage in train/val/test split or hyperparameter tuning.

Outputs suitable for presentation & business analysis: cleaned data, features, predictions, plots, and model artifacts.

⚠️ Notes & Limitations

The dataset may include multiple rows per day (e.g. multiple orders): the pipeline aggregates sales by day.

Some naive baseline metrics (lag‑1, lag‑7) may yield poor results; they serve as a minimal sanity check.

The MLP may not converge fully (depending on model complexity / data variability); consider tuning or alternative models if performance is weak.

Sales data may be non-stationary; future improvements could include exogenous features (promotions, holidays, seasonality), advanced time-series models, or probabilistic forecasting.