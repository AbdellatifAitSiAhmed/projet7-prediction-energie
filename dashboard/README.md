# Energy Consumption Dashboard

Streamlit dashboard for the energy prediction project (projet 7). It explores the consumption data and compares three models that each predict the energy consumption of the next 10 minutes: XGBoost, LSTM V2 and MLP v2.

## What's in the app

- **Overview**: average, peak and minimum consumption, plus the hourly consumption curve.
- **Exploration**: averages by hour, day of week and month, weekday vs weekend, and share of consumption per system.
- **Prediction**: latest forecast of each model, then actual vs predicted for any day or hour.
- **Model performance**: MAE, RMSE, R2, MAPE and WAPE on the test rows shared by all models, plus the trainers' own metrics.

## Install and run

    cd dashboard
    pip install -r requirements.txt
    streamlit run app.py

## Required files

The app uses relative paths, so run it from the folder that contains these items. `data/` is in `.gitignore`, so place the dataset and model packages next to `app.py`:

- `data/cleaned_data.csv`
- `dashboard_package/` (XGBoost: predict_helper.py, test_predictions.csv, results.json)
- `LSTM_V2_Team_Handover/` (LSTM: lstm_v2_inference.py, test_predictions.csv, test_metrics.csv)
- `mlp_v2_pour_le_groupe/` (MLP: .keras model, scaler and features .pkl, test predictions and metrics CSVs)

## How it works

1. `cleaned_data.csv` is loaded and sorted by time.
2. The XGBoost input features (lags, rolling stats, day-of-month sin/cos) are rebuilt in `add_features`.
3. Each model predicts the next 10 minutes for every row with enough history.
4. Results are cached, so only the first load is slow.

The Model performance tab compares the models only on rows whose timestamps appear in all three test sets. Persistence is a baseline that predicts that the next 10 minutes equal the current value.
