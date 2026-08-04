"""
Builds the demo dataset for the load forecasting app.

Writes selected_final_features.xlsx (the hourly feature table) and refits the
MinMaxScaler pickles in saved_models/ so they match the demo series rather
than carrying a real system's load range.

The demand series is made up. It comes out of an annual cycle, a growth term,
a weekday/weekend pattern, a twin-peak daily profile, a temperature term and
autocorrelated noise. It behaves like a metropolitan load but measures no real
system.

Lags and rolling means use the same definitions the app's inference path
assumes: lag_k is demand.shift(k), and roll_mean_w is
demand.rolling(w, min_periods=1).mean(), which includes the current hour.

Usage: python generate_demo_data.py
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

SEED = 20250804
OUTPUT_FILE = "selected_final_features.xlsx"
MODEL_DIR = "saved_models"
SCALERS = [
    "best_cnn_lstm_model_scaler.pkl",
    "at_bilstm_model_scaler.pkl",
    "best_bilstm_model_scaler.pkl",
]

START = "2021-09-08 01:00:00"
END = "2025-06-30 22:00:00"

# MW limits. These only clamp the tails; the amplitudes below do the shaping.
# Keep the spread fairly tight, with the low end coming from outage events
# rather than normal variation. The models were trained on min-max scaled
# input, so a much wider series just pushes them into saturation.
DEMAND_FLOOR = 400.0
DEMAND_CEILING = 2400.0

TARGET_COLUMN = "demand"
KNOWN_EXOGENOUS_FEATURES = [
    "hour_sin", "hour_cos", "month_sin", "month_cos", "day_of_week", "holiday",
]
EXTERNAL_EXOGENOUS_FEATURES = ["heat_index_sq"]
LAGGED_DEMAND_FEATURES = [
    "short_lag1", "short_lag2", "short_lag3", "short_lag4", "short_lag5",
    "daily_lag23", "daily_lag24", "daily_lag25",
    "weekly_lag167", "weekly_lag168", "weekly_lag169",
    "roll_mean_3", "roll_mean_6",
]
ALL_FEATURES = (
    KNOWN_EXOGENOUS_FEATURES + EXTERNAL_EXOGENOUS_FEATURES
    + LAGGED_DEMAND_FEATURES + [TARGET_COLUMN]
)

# Monthly climate normals used to drive the temperature-sensitivity term.
BASE_TEMP = {1: 20, 2: 24, 3: 28, 4: 30, 5: 31, 6: 30,
             7: 30, 8: 30, 9: 29, 10: 28, 11: 23, 12: 21}
BASE_HUMIDITY = {1: 70, 2: 65, 3: 60, 4: 65, 5: 75, 6: 85,
                 7: 85, 8: 85, 9: 80, 10: 80, 11: 75, 12: 75}
TEMP_AMPLITUDE = {1: 6.5, 2: 6.5, 3: 5.5, 4: 5.0, 5: 4.5, 6: 4.0,
                  7: 4.0, 8: 4.0, 9: 4.5, 10: 5.0, 11: 6.0, 12: 6.5}

# Fixed public-holiday dates (month, day) on top of the weekly rest days.
PUBLIC_HOLIDAYS = [
    (1, 1), (2, 21), (3, 17), (3, 26), (4, 14), (5, 1), (8, 15),
    (11, 7), (12, 16), (12, 25), (12, 31),
]
WEEKEND_DAYS = {4, 5}  # day_of_week codes treated as rest days


def heat_index_celsius(temp_c: np.ndarray, humidity: np.ndarray) -> np.ndarray:
    """Rothfusz heat index, returned in degrees Celsius."""
    temp_f = temp_c * 9 / 5 + 32
    c1, c2, c3 = -42.379, 2.04901523, 10.14333127
    c4, c5, c6 = -0.22475541, -6.83783e-3, -5.481717e-2
    c7, c8, c9 = 1.22874e-3, 8.5282e-4, -1.99e-6
    hi_f = (c1 + c2 * temp_f + c3 * humidity + c4 * temp_f * humidity
            + c5 * temp_f ** 2 + c6 * humidity ** 2 + c7 * temp_f ** 2 * humidity
            + c8 * temp_f * humidity ** 2 + c9 * temp_f ** 2 * humidity ** 2)
    return (hi_f - 32) * 5 / 9


def synthesise_weather(index: pd.DatetimeIndex, rng: np.random.Generator):
    """Hourly temperature and humidity following monthly normals."""
    month = index.month.to_numpy()
    hour = index.hour.to_numpy()
    doy = index.dayofyear.to_numpy()

    base_t = np.array([BASE_TEMP[m] for m in month], dtype=float)
    base_h = np.array([BASE_HUMIDITY[m] for m in month], dtype=float)
    amp_t = np.array([TEMP_AMPLITUDE[m] for m in month], dtype=float)

    base_t = base_t + np.sin(2 * np.pi * (doy - 80) / 365) * 2.0
    hour_shape = -np.cos(2 * np.pi * (hour - 14) / 24)

    temp = base_t + hour_shape * amp_t + rng.normal(0, 0.8, size=len(index))

    amp_h = np.where(np.isin(month, [11, 12, 1, 2]), 25.0, 15.0)
    humidity = base_h - hour_shape * amp_h + rng.normal(0, 3, size=len(index))
    humidity = np.clip(humidity, 30, 98)

    return temp, humidity


def synthesise_demand(index: pd.DatetimeIndex, heat_index: np.ndarray,
                      holiday: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Assemble the load curve from its components."""
    n = len(index)
    hour = index.hour.to_numpy()
    dow = index.dayofweek.to_numpy()
    doy = index.dayofyear.to_numpy()
    years = (index - index[0]).days.to_numpy() / 365.25

    # Late-morning commercial peak, bigger evening residential one, overnight trough.
    daily = (
        1.00
        + 0.11 * np.exp(-0.5 * ((hour - 11) / 2.4) ** 2)
        + 0.19 * np.exp(-0.5 * ((hour - 20) / 2.1) ** 2)
        - 0.14 * np.exp(-0.5 * ((hour - 4) / 2.8) ** 2)
    )

    annual = 1 + 0.11 * np.sin(2 * np.pi * (doy - 100) / 365)
    growth = (1 + 0.030) ** years
    weekly = np.where(np.isin(dow, list(WEEKEND_DAYS)), 0.95, 1.0)
    holiday_effect = np.where(holiday == 1, 0.96, 1.0)

    # Cooling load kicks in above a comfort threshold.
    cooling = 1 + 0.008 * np.clip(heat_index - 26.0, 0, None)

    level = 1300.0 * daily * annual * growth * weekly * holiday_effect * cooling

    # AR(1) noise so the series isn't unnaturally smooth.
    innovations = rng.normal(0, 0.022, size=n)
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.82 * noise[i - 1] + innovations[i]

    demand = level * (1 + noise)

    # Outage and load shedding events. A few severe ones set the bottom of
    # the range, plus a longer tail of minor dips.
    for _ in range(12):
        start = int(rng.integers(0, n - 12))
        length = int(rng.integers(2, 8))
        demand[start:start + length] *= rng.uniform(0.30, 0.50)
    for _ in range(60):
        start = int(rng.integers(0, n - 12))
        length = int(rng.integers(2, 10))
        demand[start:start + length] *= rng.uniform(0.72, 0.90)

    demand = np.clip(demand, DEMAND_FLOOR, DEMAND_CEILING)
    return np.round(demand, 0)


def build_frame() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    index = pd.date_range(START, END, freq="h")

    temp, humidity = synthesise_weather(index, rng)
    heat_index = heat_index_celsius(temp, humidity)

    dow = index.dayofweek.to_numpy()
    md = list(zip(index.month.to_numpy(), index.day.to_numpy()))
    holiday = (
        np.isin(dow, list(WEEKEND_DAYS))
        | np.array([pair in PUBLIC_HOLIDAYS for pair in md])
    ).astype(int)

    demand = synthesise_demand(index, heat_index, holiday, rng)

    df = pd.DataFrame(index=index)
    df.index.name = "datetime"
    df["hour_sin"] = np.sin(2 * np.pi * index.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * index.hour / 24)
    df["month_sin"] = np.sin(2 * np.pi * (index.month - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (index.month - 1) / 12)
    df["day_of_week"] = dow
    df["holiday"] = holiday
    df["heat_index_sq"] = heat_index ** 2
    df[TARGET_COLUMN] = demand

    series = df[TARGET_COLUMN]
    for lag in (1, 2, 3, 4, 5):
        df[f"short_lag{lag}"] = series.shift(lag)
    for lag in (23, 24, 25):
        df[f"daily_lag{lag}"] = series.shift(lag)
    for lag in (167, 168, 169):
        df[f"weekly_lag{lag}"] = series.shift(lag)
    df["roll_mean_3"] = series.rolling(3, min_periods=1).mean()
    df["roll_mean_6"] = series.rolling(6, min_periods=1).mean()

    # Backfill the lag warm-up window so no NaNs reach the scaler.
    df = df.bfill()

    return df[ALL_FEATURES]


def refit_scalers(df: pd.DataFrame) -> None:
    """Refit each model's scaler on the demo series."""
    for name in SCALERS:
        path = os.path.join(MODEL_DIR, name)
        scaler = MinMaxScaler()
        scaler.fit(df[ALL_FEATURES].values)
        with open(path, "wb") as f:
            pickle.dump(scaler, f)
        print(f"  refit {path}: demand range "
              f"{scaler.data_min_[-1]:.0f} - {scaler.data_max_[-1]:.0f}")


def main() -> None:
    df = build_frame()
    df.to_excel(OUTPUT_FILE, index=True)
    print(f"Wrote {OUTPUT_FILE}: {len(df):,} hourly rows x {len(df.columns)} columns")
    print(f"Span: {df.index[0]} -> {df.index[-1]}")
    d = df[TARGET_COLUMN]
    print(f"Demand MW  min={d.min():.0f}  mean={d.mean():.0f}  max={d.max():.0f}")
    print(f"Holiday/rest-day share: {df['holiday'].mean():.3f}")
    print("Refitting scalers:")
    refit_scalers(df)


if __name__ == "__main__":
    main()
