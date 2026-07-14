# Household Energy Consumption — Short-Term Forecasting

Forecasting short-term household energy usage (`global_active_power`, in kW)
from historical time-based patterns, comparing **ARIMA**, **Prophet**, and
**XGBoost**-style approaches.

## Contents

| File | Description |
|---|---|
| `01_data_prep.py` | Loads raw minute-level data, reconstructs a datetime index, cleans missing values, resamples to hourly |
| `02_feature_engineering.py` | Builds calendar features (hour, weekday/weekend, cyclical encodings) and lag/rolling features |
| `03_models.py` | Fits all three models, evaluates with MAE/RMSE, and generates comparison plots |
| `outputs/hourly_data.csv` | Cleaned, hourly-resampled series |
| `outputs/featured_data.csv` | Full feature matrix used for the tree-based model |
| `outputs/model_comparison_results.csv` | Final MAE/RMSE table |
| `plots/` | All generated charts (see below) |

## Data

The source file (`household_power_consumption_-_Copy.csv`) contains
**260,640 rows** of minute-level readings (`global_active_power`,
`global_reactive_power`, `voltage`, `global_intensity`, three sub-metering
channels) but **only a `time` column with no date** — 260,640 = 181 days ×
1,440 minutes/day. This matches the structure of the well-known UCI
"Individual Household Electric Power Consumption" dataset, whose recording
began **2006-12-16**. A continuous per-minute timeline starting on that date
was reconstructed to recover real timestamps. This is clearly an assumption
(stated in `01_data_prep.py`) and doesn't affect the validity of the time
features or the forecasting methodology — only the calendar labels.

**Cleaning:** ~3,771 minute-level rows (1.4%) had missing sensor readings.
These were filled with time-aware linear interpolation, then resampled to
**hourly means** — a reasonable resolution for short-term (multi-day) load
forecasting.

## Feature engineering

- **Calendar features:** hour of day, day of week, weekend flag, day, month,
  week of year
- **Cyclical encodings:** sine/cosine transforms of hour and day-of-week so
  models see hour 23 and hour 0 as adjacent, not far apart
- **Lag features:** previous hour, previous day (same hour), previous week
  (same hour)
- **Rolling statistics:** 24-hour and 168-hour (weekly) rolling mean/std,
  computed only from *past* values (shifted before rolling) to avoid leakage

Exploratory plots (`plots/eda_time_patterns.png`) confirm the expected
pattern: a clear morning bump and a much larger evening peak (≈7–9 PM), and
noticeably higher consumption on weekdays (Thu/Fri) than weekends in this
household's data.

## ⚠️ Important note on model implementations

This task runs in a **sandboxed environment with no internet access**, so
`statsmodels`, `prophet`, and `xgboost` could not be installed. To still
deliver a genuine three-model comparison, each model was reimplemented using
the same underlying statistical method the named library uses, with the
one-line swap noted for a networked environment:

| Requested | What's used here | Why it's equivalent |
|---|---|---|
| **ARIMA** | Custom `ARIMA(p,d,q)` via the **Hannan-Rissanen** method (long AR fit → OLS on lagged values + lagged residuals) | This is a classical, textbook ARIMA estimation approach — the same family of estimator `statsmodels` uses internally. Swap: `from statsmodels.tsa.arima.model import ARIMA` |
| **Prophet** | Linear trend + **Fourier-series** seasonality (daily + weekly), fit via OLS | Prophet's core model *is* exactly this — an additive GAM of piecewise trend + Fourier seasonal terms. Swap: `from prophet import Prophet` |
| **XGBoost** | scikit-learn's `HistGradientBoostingRegressor` | Uses the same histogram-based gradient-boosted-tree algorithm as XGBoost's `tree_method="hist"`. Swap: `from xgboost import XGBRegressor` |

All three models were evaluated as **true multi-step forecasters**: each
predicts the entire 7-day (168-hour) holdout period using only information
available at the forecast origin — including the gradient-boosted model,
which forecasts recursively (feeding its own predictions forward as lag
features) rather than being handed the real future values. This keeps the
comparison fair; an earlier version of this pipeline mistakenly fed true
future lag values to the tree model, making it look artificially perfect —
worth flagging since this is an easy mistake to make in real forecasting
pipelines.

## Evaluation setup

- **Train:** first ~174 days (Dec 16, 2006 – Jun 7, 2007), 4,176 hourly points
- **Test (holdout):** final 7 days (Jun 8 – Jun 14, 2007), 168 hourly points
- **Metrics:** MAE and RMSE, in kW

## Results

| Model | MAE (kW) | RMSE (kW) |
|---|---|---|
| **XGBoost (HistGB)** | **0.432** | **0.718** |
| Prophet-style | 0.534 | 0.724 |
| ARIMA | 0.564 | 0.960 |

**XGBoost (tree-based) performed best**, tracking sharp daily demand spikes
(e.g. the ~4.6 kW peak on Jun 11) far more closely than the other two models,
because it can exploit the recent-lag and rolling-window features directly.
**Prophet-style** captured the repeating daily/weekly rhythm well but
smooths out sudden spikes and occasionally dips below zero (a known
limitation of unconstrained Fourier terms). **ARIMA** converged quickly
toward the series' mean and struggled to reproduce the sharp day-to-day
peaks — differencing-based linear models are well known to underperform on
data with strong, spiky intraday cycles like this.

See `plots/`:
- `combined_comparison.png` — all three forecasts vs. actual, one chart
- `actual_vs_forecast_by_model.png` — separate panel per model
- `mae_rmse_comparison.png` — error bar chart
- `eda_time_patterns.png` — average usage by hour of day / day of week

## How to reproduce

```bash
python3 01_data_prep.py
python3 02_feature_engineering.py
python3 03_models.py
```

## Possible next steps

- Try true `statsmodels`/`prophet`/`xgboost` implementations if run with
  internet access — they may find slightly different optima but should
  follow similar relative rankings given the results here
- Grid-search ARIMA's (p, d, q) and add SARIMA seasonal terms (period=24) for
  a fairer classical-model comparison
- Add weather/temperature data as an exogenous regressor, since HVAC load is
  a major driver of household power spikes
- Extend the gradient-boosted model with quantile forecasts for
  uncertainty bounds, not just point forecasts
