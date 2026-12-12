"""Inference helpers for the LSTM V2 residual energy model.

The saved Keras model already contains the persistence skip connection: its output is the
*standardized absolute* next-interval energy. Never add the last observed energy again.

Load bundles only from trusted local folders (joblib files can execute code when loaded).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_bundle(directory):
    """Load model, input scaler, target scaler and metadata from a V2 final_model folder."""
    import joblib
    from tensorflow import keras

    d = Path(directory)
    model = keras.models.load_model(d / 'model.keras', compile=False)
    x_scaler = joblib.load(d / 'x_scaler.joblib')
    y_scaler = joblib.load(d / 'y_scaler.joblib')
    meta = json.loads((d / 'metadata.json').read_text())
    if list(getattr(x_scaler, 'feature_names_in_', [])) != meta['features']:
        raise ValueError('x_scaler feature names do not match metadata feature order.')
    expected = (None, meta['lookback'], meta['n_features'])
    if tuple(model.input_shape) != expected:
        raise ValueError(f'Model input shape {model.input_shape} != {expected}.')
    return model, x_scaler, y_scaler, meta


def predict_next(history_df, model, x_scaler, y_scaler, meta):
    """Forecast the recorded energy at origin + 10 min from the last `lookback` rows.

    `history_df` holds cleaned, unscaled values with the time column and every feature in
    meta['features'] (column order does not matter; extra columns are ignored). Histories
    with unsorted or duplicated timestamps, fewer than `lookback` rows, or a last-`lookback`-row
    window that is not continuous are rejected. The forecasting window (the last `lookback`
    rows) must contain only finite values; older rows are not model inputs and are not checked.
    """
    if not isinstance(history_df, pd.DataFrame):
        raise TypeError('history_df must be a pandas DataFrame.')
    time_col, feats, lookback = meta['time_col'], meta['features'], meta['lookback']
    step = pd.Timedelta(minutes=meta['step_minutes'])
    missing = [c for c in [time_col] + feats if c not in history_df.columns]
    if missing:
        raise ValueError(f'Missing required columns: {missing[:5]}' + (' ...' if len(missing) > 5 else ''))

    hist = history_df[[time_col] + feats].copy()
    hist[time_col] = pd.to_datetime(hist[time_col], errors='raise')
    times = hist[time_col]
    if times.isna().any() or times.duplicated().any():
        raise ValueError('Timestamps must be non-null and unique.')
    if not times.is_monotonic_increasing:
        raise ValueError('Timestamps must be sorted in increasing order.')
    if len(hist) < lookback:
        raise ValueError(f'Insufficient history: {len(hist)} rows, {lookback} required.')

    window = hist.iloc[-lookback:]
    if not window[time_col].diff().iloc[1:].eq(step).all():
        raise ValueError(f'The last {lookback} observations are not a continuous '
                         f'{meta["step_minutes"]}-minute sequence.')
    values = window[feats].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f'The forecasting window (last {lookback} rows) contains NaN or infinite values.')

    x = x_scaler.transform(window[feats]).astype(np.float32)[None, :, :]
    z = model.predict(x, verbose=0).reshape(-1, 1)          # standardized absolute energy
    wh = float(y_scaler.inverse_transform(z)[0, 0])
    if not np.isfinite(wh):
        raise ValueError('Non-finite forecast.')
    if meta.get('clip_negative_predictions', False):
        wh = max(wh, 0.0)
    origin = window[time_col].iloc[-1]
    return {'origin_time': origin,
            'target_time': origin + meta['horizon_steps'] * step,
            'predicted_Wh': wh}
