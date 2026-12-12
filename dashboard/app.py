import sys
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from numpy.lib.stride_tricks import sliding_window_view
import joblib
import tensorflow as tf

XGB_DIR = "dashboard_package"
LSTM_DIR = "LSTM_V2_Team_Handover"
MLP_DIR = "mlp_v2_pour_le_groupe"
sys.path.append(XGB_DIR)   # so Python finds each package's helper script
sys.path.append(LSTM_DIR)
from predict_helper import predict
from lstm_v2_inference import load_bundle

st.set_page_config(page_title="Energy Dashboard", page_icon="⚡", layout="wide")

DATE_COL = "time"
E = "total_all_channels_energy_wh"
NEXT = "target_next_10min_total_all_channels_energy_wh"
SYSTEMS = ["system_1_energy_wh", "system_2_energy_wh", "system_3_energy_wh", "system_4_energy_wh"]
MODELS = {
    "XGBoost": "pred_xgb",
    "LSTM V2": "pred_lstm",
    "MLP v2": "pred_mlp",
}  # model name -> prediction column


def add_features(df):
    """Rebuilds the XGBoost inputs that are not in the CSV (validated against the trainer's predictions)."""
    e = df[E]
    s = e.shift(1)  # rolling windows use past values only
    for k in (1, 2, 3, 6):
        df[f"energy_lag_{k}"] = e.shift(k)
    for w in (3, 6, 12):
        df[f"energy_rolling_mean_{w}"] = s.rolling(w).mean()
    df["energy_rolling_std_6"] = s.rolling(6).std(ddof=1)
    df["energy_rolling_max_6"] = s.rolling(6).max()
    x = (df[DATE_COL].dt.day - 1) / df[DATE_COL].dt.days_in_month
    df["day_of_month_sin"] = np.sin(2 * np.pi * x)
    df["day_of_month_cos"] = np.cos(2 * np.pi * x)
    return df


def lstm_predictions(df):
    """Runs the LSTM on every valid 12-row window (10 min apart, no NaN). Returns one value per origin row."""
    model, x_scaler, y_scaler, meta = load_bundle(LSTM_DIR)
    feats, L = meta["features"], meta["lookback"]
    step = pd.Timedelta(minutes=meta["step_minutes"])
    X = x_scaler.transform(df[feats]).astype(np.float32)
    n = len(df)
    row_ok = pd.Series(np.isfinite(X).all(axis=1)).astype(float).rolling(L).sum().to_numpy() == L
    step_ok = pd.Series(df[DATE_COL].diff().eq(step)).astype(float).rolling(L - 1).sum().to_numpy() == L - 1
    ends = np.arange(L - 1, n)
    idx = np.flatnonzero((row_ok & step_ok)[ends])
    W = sliding_window_view(X, (L, X.shape[1]))[:, 0]
    out = [model.predict(W[idx[i:i + 4096]], verbose=0) for i in range(0, len(idx), 4096)]
    wh = y_scaler.inverse_transform(np.concatenate(out).reshape(-1, 1)).ravel()
    s = pd.Series(np.nan, index=df.index)
    s.iloc[ends[idx]] = wh
    return s


@st.cache_resource
def load_mlp_bundle():
    model = tf.keras.models.load_model(f"{MLP_DIR}/mlp_best_v2_10min.keras")
    scaler = joblib.load(f"{MLP_DIR}/mlp_scaler_v2_10min.pkl")
    features = joblib.load(f"{MLP_DIR}/mlp_features_v2_10min.pkl")
    return model, scaler, features


def mlp_predictions(df):
    """Runs MLP v2 using the exact-history features specified by the model package."""
    model, scaler, features = load_mlp_bundle()
    e = df[E]
    current = dict(zip(df[DATE_COL], e))

    lag = {}
    for lag_minutes, lag_name in ((10, "lag_10"), (20, "lag_20"),
                                  (30, "lag_30"), (60, "lag_60")):
        lag[lag_name] = pd.Series(
            [current.get(t - pd.Timedelta(minutes=lag_minutes), value)
             for t, value in zip(df[DATE_COL], e)],
            index=df.index,
        )

    df["lag_10"] = lag["lag_10"]
    df["lag_20"] = lag["lag_20"]
    df["lag_30"] = lag["lag_30"]
    df["lag_60"] = lag["lag_60"]
    df["diff_10"] = e - df["lag_10"]
    df["mean_30"] = (e + df["lag_10"] + df["lag_20"]) / 3

    missing = [column for column in features if column not in df.columns]
    if missing:
        raise ValueError(f"Missing MLP v2 columns: {missing}")

    valid = df.dropna(subset=features)
    if valid.empty:
        return pd.Series(np.nan, index=df.index)

    scaled = scaler.transform(valid[features]).astype(np.float32)
    variation = model.predict(scaled, batch_size=4096, verbose=0).ravel()
    pred = pd.Series(np.nan, index=df.index)
    pred.loc[valid.index] = valid[E].to_numpy() + variation
    return pred


@st.cache_data(show_spinner="Loading data and running all models (first load only)...")
def load_data():
    df = pd.read_csv("data/cleaned_data.csv", parse_dates=[DATE_COL])
    df = df.sort_values(DATE_COL).reset_index(drop=True)
    df = add_features(df)
    df["pred_xgb"] = predict(df)
    df["pred_lstm"] = lstm_predictions(df)
    df["pred_mlp"] = mlp_predictions(df)
    return df


@st.cache_data
def load_test_tables():
    xgb = pd.read_csv(f"{XGB_DIR}/test_predictions.csv", parse_dates=["time"])
    lstm = pd.read_csv(f"{LSTM_DIR}/test_predictions.csv", parse_dates=["target_time", "origin_time"])
    return xgb, lstm


def scores(y, p):
    e = p - y
    nz = y != 0
    return {
        "MAE (Wh)": e.abs().mean(),
        "RMSE (Wh)": np.sqrt((e ** 2).mean()),
        "R²": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        "MAPE (%)": (e[nz].abs() / y[nz].abs()).mean() * 100,
        "WAPE (%)": e.abs().sum() / y.abs().sum() * 100,
    }


df = load_data()

st.title("Energy Consumption Dashboard")

# sidebar filter (used by Overview and Exploration)
start, end = st.sidebar.date_input(
    "Date range",
    value=(df[DATE_COL].min().date(), df[DATE_COL].max().date()),
)
d = df[(df[DATE_COL].dt.date >= start) & (df[DATE_COL].dt.date <= end)]

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Exploration", "Prediction", "Model performance"])

# ---------------- Overview ----------------
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Average (Wh / 10 min)", f"{d[E].mean():,.0f}")
    c2.metric("Peak", f"{d[E].max():,.0f}")
    c3.metric("Minimum", f"{d[E].min():,.0f}")

    hourly = d.set_index(DATE_COL)[E].resample("1h").mean().reset_index()
    st.plotly_chart(
        px.line(hourly, x=DATE_COL, y=E, title="Consumption over time (hourly average)"),
        use_container_width=True,
    )

# ---------------- Exploration ----------------
with tab2:
    left, right = st.columns(2)

    by_hour = d.groupby("hour")[E].mean().reset_index()
    left.plotly_chart(px.bar(by_hour, x="hour", y=E, title="Average by hour of day"),
                      use_container_width=True)

    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]  # assumes 0 = Monday
    by_day = d.groupby("day_of_week")[E].mean().reset_index()
    by_day["day"] = by_day["day_of_week"].map(lambda i: days[int(i)])
    right.plotly_chart(px.bar(by_day, x="day", y=E, title="Average by day of week"),
                       use_container_width=True)

    by_month = d.groupby("month")[E].mean().reset_index()
    left.plotly_chart(px.bar(by_month, x="month", y=E, title="Average by month"),
                      use_container_width=True)

    wk = d.groupby("is_weekend")[E].mean().reset_index()
    wk["type"] = wk["is_weekend"].map({0: "Weekday", 1: "Weekend"})
    right.plotly_chart(px.bar(wk, x="type", y=E, title="Weekday vs weekend"),
                       use_container_width=True)

    sys_total = d[SYSTEMS].sum().reset_index()
    sys_total.columns = ["system", "energy_wh"]
    st.plotly_chart(px.pie(sys_total, names="system", values="energy_wh",
                           title="Share of consumption per system"),
                    use_container_width=True)

# ---------------- Prediction ----------------
with tab3:
    st.write("Each model predicts the consumption of the **next 10 minutes** from the current values "
             "and the recent history. Pick a day (and an hour) to compare predictions with reality.")

    # latest forecast of each model (no actual value exists yet for these)
    cols = st.columns(len(MODELS))
    for c, (name, col) in zip(cols, MODELS.items()):
        last = df.dropna(subset=[col]).iloc[-1]
        f_time = last[DATE_COL] + pd.Timedelta(minutes=10)
        c.metric(f"{name}: latest forecast for {f_time:%d/%m/%Y %H:%M}", f"{last[col]:.0f} Wh")

    chosen = st.multiselect("Models to compare", list(MODELS), default=list(MODELS))
    if not chosen:
        st.info("Select at least one model.")
    else:
        pcols = [MODELS[m] for m in chosen]
        p = df.dropna(subset=[NEXT] + pcols).copy()  # rows where every chosen model has a prediction
        p["forecast_time"] = p[DATE_COL] + pd.Timedelta(minutes=10)  # the moment being predicted

        c_day, c_hour = st.columns(2)
        day = c_day.date_input(
            "Day",
            value=p["forecast_time"].dt.date.max(),
            min_value=p["forecast_time"].dt.date.min(),
            max_value=p["forecast_time"].dt.date.max(),
        )
        hour_choice = c_hour.selectbox("Hour", ["Whole day"] + [f"{h:02d}:00" for h in range(24)])

        pday = p[p["forecast_time"].dt.date == day]
        if hour_choice != "Whole day":
            pday = pday[pday["forecast_time"].dt.hour == int(hour_choice[:2])]

        if pday.empty:
            st.warning("No data for this selection. Pick another day or hour.")
        else:
            k1, k2 = st.columns(2)
            k1.metric("Points compared", f"{len(pday)}")
            k2.metric("Actual total (Wh)", f"{pday[NEXT].sum():,.0f}")

            rows = []
            for m in chosen:
                err = pday[MODELS[m]] - pday[NEXT]
                rows.append({"Model": m, "MAE (Wh)": err.abs().mean(), "Max error (Wh)": err.abs().max(),
                             "Predicted total (Wh)": pday[MODELS[m]].sum()})
            st.dataframe(pd.DataFrame(rows).round(1), hide_index=True)

            fig = go.Figure()
            fig.add_scatter(x=pday["forecast_time"], y=pday[NEXT], name="Actual", mode="lines+markers")
            for m in chosen:
                fig.add_scatter(x=pday["forecast_time"], y=pday[MODELS[m]], name=m, mode="lines+markers")
            fig.update_layout(title="Actual vs predicted (10 min ahead)", yaxis_title="Wh per 10 min")
            st.plotly_chart(fig, use_container_width=True)

            table = pday[["forecast_time", NEXT] + pcols].rename(
                columns={"forecast_time": "time", NEXT: "actual", "pred_xgb": "XGBoost",
                         "pred_lstm": "LSTM V2", "pred_mlp": "MLP v2"})
            st.dataframe(table.round(1), hide_index=True)

# ---------------- Model performance ----------------
with tab4:
    xgb_ref, lstm_ref = load_test_tables()
    mlp_ref = pd.read_csv(f"{MLP_DIR}/mlp_v2_test_predictions_simple.csv")
    mlp_rows = (
        df.loc[df["data_split"].eq("test")]
        .dropna(subset=[NEXT])
        .sort_values(DATE_COL)
        .reset_index(drop=True)
    )
    if len(mlp_rows) != len(mlp_ref) or not np.allclose(
        mlp_rows[NEXT].to_numpy(), mlp_ref["y_true"].to_numpy(), atol=1e-4
    ):
        raise ValueError("MLP v2 test predictions do not align with the cleaned dataset's test rows.")
    mlp_aligned = pd.DataFrame({
        "origin_time": mlp_rows[DATE_COL],
        "mlp_actual": mlp_ref["y_true"],
        "MLP v2": mlp_ref["y_pred"],
    })

    # Compare all models on the rows whose origin timestamps are present in every test set.
    inter = (
        xgb_ref.rename(columns={"time": "origin_time", "y_true": "xgb_true", "y_pred": "XGBoost"})
        .merge(lstm_ref.rename(columns={"predicted_Wh": "LSTM V2", "persistence_Wh": "Persistence"}),
               on="origin_time")
        .merge(mlp_aligned, on="origin_time")
    )
    if inter.empty:
        st.warning("The model test tables share no timestamps, so they cannot be compared.")
    else:
        gap = max(
            (inter["xgb_true"] - inter["actual_Wh"]).abs().max(),
            (inter["mlp_actual"] - inter["actual_Wh"]).abs().max(),
        )
        st.caption(f"Fair comparison on the **{len(inter):,}** test rows all three models share "
                   f"(XGBoost test set: {len(xgb_ref):,} rows, LSTM test set: {len(lstm_ref):,} rows, "
                   f"MLP v2 test set: {len(mlp_ref):,} rows). "
                   f"Max gap among the models' 'actual' columns: {gap:.4f} Wh. "
                   "Persistence = predict that the next 10 min equals the current value.")

        names = ["Persistence", "XGBoost", "LSTM V2", "MLP v2"]
        table = pd.DataFrame({n: scores(inter["actual_Wh"], inter[n]) for n in names}).T
        st.dataframe(table.round(3))

        melt = table.reset_index().rename(columns={"index": "Model"}).melt(
            "Model", value_vars=["MAE (Wh)", "RMSE (Wh)"], var_name="metric", value_name="Wh")
        st.plotly_chart(px.bar(melt, x="metric", y="Wh", color="Model", barmode="group",
                               title="MAE and RMSE on the shared test rows (lower is better)"),
                        use_container_width=True)

        t0, t1 = inter["origin_time"].min().date(), inter["origin_time"].max().date()
        rng = st.date_input("Test period to display", value=(t0, min(t1, t0 + pd.Timedelta(days=3))),
                            min_value=t0, max_value=t1)
        if len(rng) == 2:
            win = inter[(inter["origin_time"].dt.date >= rng[0]) & (inter["origin_time"].dt.date <= rng[1])]
            x = win["origin_time"] + pd.Timedelta(minutes=10)  # the moment being predicted
            fig = go.Figure()
            fig.add_scatter(x=x, y=win["actual_Wh"], name="Actual")
            fig.add_scatter(x=x, y=win["XGBoost"], name="XGBoost")
            fig.add_scatter(x=x, y=win["LSTM V2"], name="LSTM V2")
            fig.add_scatter(x=x, y=win["MLP v2"], name="MLP v2")
            fig.update_layout(title="Test set: actual vs predicted", yaxis_title="Wh per 10 min")
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Trainer-reported test metrics")
    st.caption("These scores use each trainer's own test set, so compare them with caution; "
               "the timestamp-matched comparison above is the fair head-to-head view.")
    res = json.load(open(f"{XGB_DIR}/results.json", encoding="utf-8"))
    tm = pd.read_csv(f"{LSTM_DIR}/test_metrics.csv").set_index("model").loc["LSTM V2"]
    mm = pd.read_csv(f"{MLP_DIR}/mlp_test_metrics.csv", encoding="utf-8-sig")
    mm.columns = ["Model", "MAE (Wh)", "MSE (Wh²)", "RMSE (Wh)", "R²"]
    mlp = mm.set_index("Model").loc["MLP v2"]
    trainer_metrics = pd.DataFrame([
        {"Model": "XGBoost", "MAE (Wh)": res["MAE"], "RMSE (Wh)": res["RMSE"],
         "R²": res["R2"], "Test rows": res["n_test"]},
        {"Model": "LSTM V2", "MAE (Wh)": tm["MAE_Wh"], "RMSE (Wh)": tm["RMSE_Wh"],
         "R²": tm["R2"], "Test rows": int(tm["n"])},
        {"Model": "MLP v2", "MAE (Wh)": mlp["MAE (Wh)"], "RMSE (Wh)": mlp["RMSE (Wh)"],
         "R²": mlp["R²"], "Test rows": len(pd.read_csv(
             f"{MLP_DIR}/mlp_v2_test_predictions_simple.csv"))},
    ]).set_index("Model")
    st.dataframe(trainer_metrics.round(3))

# ---------------- Debug preview ----------------
with st.expander("Preview engineered columns"):
    new_cols = [DATE_COL, E, "energy_lag_1", "energy_lag_2", "energy_lag_3", "energy_lag_6",
                "energy_rolling_mean_3", "energy_rolling_mean_6", "energy_rolling_mean_12",
                "energy_rolling_std_6", "energy_rolling_max_6",
                "day_of_month_sin", "day_of_month_cos", NEXT, "pred_xgb", "pred_lstm", "pred_mlp"]
    st.dataframe(df[new_cols].dropna().tail(30))