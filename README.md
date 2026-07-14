# Energy Consumption Time Series Forecasting

## Project Overview

Forecast short-term household energy usage (hourly `global_active_power`) using historical time-based patterns. This project compares three modeling approaches: AR-style autoregression (as an ARIMA surrogate), a Prophet-style linear+Fourier model, and a tree-based regressor (XGBoost-style using `HistGradientBoostingRegressor`).

## Objective

Produce reliable short-term forecasts (up to 7 days ahead) and compare model performance using MAE and RMSE.

## Dataset

The repository includes `household_power_consumption - Copy.csv`, a minute-level household power dataset. The CSV contains only a `time` column (HH:MM:SS) and sensor readings; timestamps are reconstructed assuming the series starts at `2006-12-16`.

If the dataset is large, it is not uploaded to the remote repository. Instead, reference the UCI dataset: "Individual household electric power consumption".

## Technologies Used

- Python
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- statsmodels (optional)
- prophet (optional)
- xgboost (optional)

## Approach

- Reconstruct datetime index and resample minute-level data to hourly averages
- Clean missing data via time interpolation
- Create time-based features and lag/rolling statistics
- Train AR-style, Prophet-style, and tree-based regressors
- Evaluate models on final 7 days using MAE and RMSE

## Models Used

- AR-style: linear autoregression on lag features (proxy for ARIMA when `statsmodels` is unavailable)
- Prophet-style: linear trend + Fourier seasonal terms
- XGBoost-style: histogram-based gradient boosting using `HistGradientBoostingRegressor` (can be swapped for `xgboost.XGBRegressor`)

## Results

See `Energy_Consumption_Forecasting.ipynb` for the model comparison table and plots.

## How to run

1. Create a virtual environment and activate it (recommended).

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

2. Open the notebook `Energy_Consumption_Forecasting.ipynb` and run all cells.

## Next steps

- Swap in official libraries (`statsmodels`, `prophet`, `xgboost`) if available and re-run experiments
- Add exogenous variables (weather, temperature)
- Perform hyperparameter tuning and cross-validation for the tree model

