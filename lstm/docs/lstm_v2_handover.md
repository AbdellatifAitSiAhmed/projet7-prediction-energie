# LSTM V2 (residual) — team handover

This file is the README for `LSTM_V2_Team_Handover.zip`. It lists the files, the model, and the steps for using and comparing it.

**Confidential.** The predictions and scalers are derived from the private dataset. Share them only with authorized teammates, and do not commit or publish them. The source CSV is not included in the package.

The measured results are in `test_metrics.csv` and `run_summary.txt`, both produced by `notebooks/lstm_v2_residual.ipynb`. This README contains no scores.

## Contents

| File | Purpose |
|---|---|
| `model.keras` | Keras model. Loads with `keras.models.load_model(..., compile=False)`; no custom objects needed |
| `x_scaler.joblib`, `y_scaler.joblib` | Input and target `StandardScaler`s, fitted on the fitting rows only (identical to V1's) |
| `metadata.json` | Feature order, lookback, split, scoring rule, selected configuration, provenance flags, checksums |
| `input_columns.txt` | The 68 input features, in order |
| `lstm_v2_inference.py` | `load_bundle()` and `predict_next()` |
| `test_predictions.csv` | Main prediction table: `target_time`, `origin_time`, `actual_Wh`, `persistence_Wh`, `v1_Wh`, `predicted_Wh`, `residual_Wh` |
| `test_predictions_two_columns.csv` | `actual_Wh`, `predicted_Wh` only. Do not use it for comparisons: it has no timestamps |
| `scoring_targets_test.csv` | The 13,951 test target and origin timestamps, shared by V1 and V2 |
| `test_metrics.csv` | Persistence, V1 and V2 metrics on the same 13,951 targets |
| `requirements-lock.txt` | Exact package versions used |

## What the model does

**Task.** At origin *t* it uses the last 12 rows of 10-minute data (*t* − 110 min … *t*). It predicts the recorded `total_all_channels_energy_wh` at *t* + 10 min, in Wh.

**Inputs.** 68 features per row:
- 60 sensor values;
- `is_weekend` and six cyclic calendar features;
- the historical total energy.

The four system channels are **not** inputs.

**Architecture.** The network has two LSTM layers, dropout, and a `Dense(1)` correction head. A built-in skip connection adds the last observed energy *z(t)* to that correction. The model's output is therefore the **standardized absolute** next energy.

> Do **not** add the last energy value again after prediction. The skip connection is inside `model.keras`.

**Inverse scaling.** Convert the output with `y_scaler.inverse_transform(output.reshape(-1, 1))`. Negative values are not clipped.

## Usage

```python
import sys
sys.path.insert(0, 'path/to/folder/with/lstm_v2_inference.py')
from lstm_v2_inference import load_bundle, predict_next

model, x_scaler, y_scaler, meta = load_bundle('path/to/final_model')   # trusted local files only
forecast = predict_next(history_df, model, x_scaler, y_scaler, meta)
# -> {'origin_time': ..., 'target_time': origin + 10 min, 'predicted_Wh': ...}
```

**Requirements for `history_df`:**
- a `time` column and all 68 feature columns, as cleaned (not raw sensor) values; column order does not matter;
- at least 12 rows;
- timestamps unique and sorted;
- the last 12 rows exactly 10 minutes apart;
- only finite values (no NaN or infinite) in those last 12 rows, which form the forecasting window. Older rows are not used as inputs and are not checked.

Anything else raises a `ValueError`. Missing history is never filled in.

## Comparing models fairly

1. Inner-join the prediction tables on `target_time` **and** `origin_time`.
2. Check:
   - the keys are unique;
   - `actual_Wh` is identical within tolerance;
   - the horizon is exactly 10 minutes;
   - `persistence_Wh` is identical.
3. Report each model's original sample count and the size of the intersection.
4. Recompute **every** metric, including persistence, on the intersection.
5. Document any differences in the information each model uses (features, history length).

Do not compare scores computed on different target sets.

## Known limitations

- **Reused test period.** The test period was used to evaluate V1 before V2 was designed, so it is a reused benchmark, not an independent holdout.
- **Imputation provenance unverified.** It is not known how the upstream median imputation was fitted. If it used test rows, the test results are compromised.
- **Interval-label convention unconfirmed.** It is not confirmed whether a timestamp marks the start or the end of its interval.
- **Single run.** One seed and one validation period: small differences between models may not be meaningful.
- **Point forecasts only.** No prediction intervals.
