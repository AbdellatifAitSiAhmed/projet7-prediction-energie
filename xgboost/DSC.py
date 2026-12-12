
import pandas as pd
import numpy as np

# ==========================================
# 1. Load Dataset
# ==========================================

INPUT_FILE = "DATASET.csv"
OUTPUT_FILE = "NEDS.csv"

df = pd.read_csv(INPUT_FILE)

df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)

# ==========================================
# 2. Remove Unnecessary Columns
# ==========================================

columns_to_drop = [
    "year", "month", "day", "day_of_week", "day_of_year",
    "hour", "minute",
    "minutes_since_previous",
    "is_10min_interval",
    "system_1_energy_wh",
    "system_2_energy_wh",
    "system_3_energy_wh",
    "system_4_energy_wh",
    "data_split"
]

df = df.drop(columns=columns_to_drop, errors="ignore")

# ==========================================
# 3. Day of Month Cyclical Encoding
# ==========================================

day = df["time"].dt.day
days_in_month = df["time"].dt.days_in_month

df["day_of_month_sin"] = np.sin(
    2 * np.pi * (day - 1) / days_in_month
)

df["day_of_month_cos"] = np.cos(
    2 * np.pi * (day - 1) / days_in_month
)

# ==========================================
# 4. Historical Energy Features (Lag)
# ==========================================

ENERGY_COLUMN = "total_all_channels_energy_wh"

for lag in [1, 2, 3, 6]:
    df[f"energy_lag_{lag}"] = df[ENERGY_COLUMN].shift(lag)

# ==========================================
# 5. Rolling Features
# ==========================================

past_energy = df[ENERGY_COLUMN].shift(1)

df["energy_rolling_mean_3"] = (
    past_energy.rolling(window=3).mean()
)

df["energy_rolling_mean_6"] = (
    past_energy.rolling(window=6).mean()
)

df["energy_rolling_mean_12"] = (
    past_energy.rolling(window=12).mean()
)

df["energy_rolling_std_6"] = (
    past_energy.rolling(window=6).std()
)

df["energy_rolling_max_6"] = (
    past_energy.rolling(window=6).max()
)

# ==========================================
# 6. Target (t+10 minutes)
# ==========================================

df["Target"] = df[ENERGY_COLUMN].shift(-1)

# ==========================================
# 7. Remove Missing Values
# ==========================================

df = df.dropna().reset_index(drop=True)

# ==========================================
# 8. Final Column Order
# ==========================================

final_columns = [
    "time",
    "time_of_day_sin",
    "time_of_day_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "day_of_month_sin",
    "day_of_month_cos",
    "month_sin",
    "month_cos",
    "is_weekend",

    "s93_temperature", "s93_co2", "s93_humidity",
    "s93_illumination", "s93_pressure", "s93_voc",

    "s98_temperature", "s98_co2", "s98_humidity",
    "s98_illumination", "s98_pressure", "s98_voc",

    "s99_temperature", "s99_co2", "s99_humidity",
    "s99_illumination", "s99_pressure", "s99_voc",

    "s100_temperature", "s100_co2", "s100_humidity",
    "s100_illumination", "s100_pressure", "s100_voc",

    "s101_temperature", "s101_co2", "s101_humidity",
    "s101_illumination", "s101_pressure", "s101_voc",

    "s102_temperature", "s102_co2", "s102_humidity",
    "s102_illumination", "s102_pressure", "s102_voc",

    "s104_temperature", "s104_co2", "s104_humidity",
    "s104_illumination", "s104_pressure", "s104_voc",

    "s105_temperature", "s105_co2", "s105_humidity",
    "s105_illumination", "s105_pressure", "s105_voc",

    "s106_temperature", "s106_co2", "s106_humidity",
    "s106_illumination", "s106_pressure", "s106_voc",

    "s109_temperature", "s109_co2", "s109_humidity",
    "s109_illumination", "s109_pressure", "s109_voc",

    "energy_lag_1",
    "energy_lag_2",
    "energy_lag_3",
    "energy_lag_6",

    "energy_rolling_mean_3",
    "energy_rolling_mean_6",
    "energy_rolling_mean_12",
    "energy_rolling_std_6",
    "energy_rolling_max_6",

    "total_all_channels_energy_wh",
    "Target"
]

# Check for missing columns
missing_columns = [
    col for col in final_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df = df[final_columns]

# ==========================================
# 9. Save Dataset
# ==========================================

df.to_csv(OUTPUT_FILE, index=False)

# ==========================================
# 10. Display Results
# ==========================================

print("Preprocessing completed successfully!")

print(f"Processed dataset shape: {df.shape}")

print("\nFinal column order:")
print(",".join(df.columns))

print(f"\nSaved to: {OUTPUT_FILE}")
