"""Chronological split, scaling and sliding windows (no data leakage).

Task: at the end of a day (23:00 Madrid time) look at the last `window` hours
and predict the mean load of each of the next 7 days (7 outputs).
"""
import numpy as np
import pandas as pd

from src.data import RAW_DIR, load_clean_dataset

TZ = "Europe/Madrid"
HORIZON_DAYS = 7
HORIZON_HOURS = 24 * HORIZON_DAYS  # 168
PERIODS = {
    "train": ("2015-01-01", "2016-12-31"),
    "val": ("2017-01-01", "2017-12-31"),
    "test": ("2018-01-01", "2018-12-31"),
}
CALENDAR_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos",
                 "doy_sin", "doy_cos", "is_weekend"]


def add_calendar_features(df):
    """Cyclic calendar features (local time): 23h and 0h are close, so use sin/cos."""
    out = df.copy()
    out.index = out.index.tz_convert(TZ)
    idx = out.index
    out["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7)
    out["dow_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7)
    out["doy_sin"] = np.sin(2 * np.pi * idx.dayofyear / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * idx.dayofyear / 365.25)
    out["is_weekend"] = (idx.dayofweek >= 5).astype(float)
    return out


def get_feature_columns(df, use_weather=True):
    """Model inputs. The TSO forecast is NOT an input: it is only a benchmark."""
    weather = [c for c in df.columns
               if c not in ("load", "tso_forecast") and c not in CALENDAR_COLS]
    return ["load"] + (weather if use_weather else []) + CALENDAR_COLS


def origin_positions(index, period, window, stride):
    """Row positions of forecast origins whose 7 target days are fully inside `period`.

    The INPUT window may reach back into earlier periods (it is the past);
    the TARGETS never leave the period, so train targets never touch 2017+.
    """
    n = len(index)
    start = pd.Timestamp(period[0], tz=TZ)
    end_excl = pd.Timestamp(period[1], tz=TZ) + pd.Timedelta(days=1)
    pos = np.arange(window - 1, n - HORIZON_HOURS)           # need history and 168 future hours
    first_target = index[pos + 1]
    last_target = index[pos + HORIZON_HOURS]
    pos = pos[(first_target >= start) & (last_target < end_excl)]
    if stride == 24:                                          # one origin per day, at 23:00
        pos = pos[index[pos].hour == 23]
    else:
        pos = pos[::stride]
    return pos


def make_windows(values, load, tso, pos, window):
    """Build X (inputs), y (7 daily means), naive and TSO baselines (in MW)."""
    X = values[pos[:, None] + np.arange(-window + 1, 1)]                  # (n, window, F)
    y = load[pos[:, None] + 1 + np.arange(HORIZON_HOURS)].reshape(len(pos), 7, 24).mean(2)
    # naive: the same hours one week earlier = the last 168 hours, averaged per 24h block
    naive = load[pos[:, None] - HORIZON_HOURS + 1 + np.arange(HORIZON_HOURS)].reshape(len(pos), 7, 24).mean(2)
    tso_day1 = tso[pos[:, None] + 1 + np.arange(24)].mean(1)              # TSO forecast, day 1 only
    return X.astype(np.float32), y, naive, tso_day1


def prepare_data(window=168, use_weather=True, stride_train=3, stride_eval=24, raw_dir=RAW_DIR):
    """Return a dict with scaled X/y for train/val/test + MW baselines + scaler stats."""
    df = add_calendar_features(load_clean_dataset(raw_dir))
    cols = get_feature_columns(df, use_weather)

    # Scaler fitted on the TRAIN period only (2015-2016) -> no leakage.
    train_rows = df.loc[PERIODS["train"][0]:PERIODS["train"][1], cols]
    mean, std = train_rows.mean(), train_rows.std().replace(0, 1.0)
    scaled = ((df[cols] - mean) / std).values
    load_mw, tso_mw = df["load"].values, df["tso_forecast"].values
    load_mean, load_std = float(mean["load"]), float(std["load"])

    out = {"features": cols, "load_mean": load_mean, "load_std": load_std, "window": window}
    for name, period in PERIODS.items():
        stride = stride_train if name == "train" else stride_eval
        pos = origin_positions(df.index, period, window, stride)
        X, y, naive, tso1 = make_windows(scaled, load_mw, tso_mw, pos, window)
        out[f"X_{name}"] = X
        out[f"y_{name}"] = ((y - load_mean) / load_std).astype(np.float32)   # scaled target
        out[f"y_{name}_mw"] = y                                              # target in MW
        out[f"naive_{name}_mw"] = naive
        out[f"tso1_{name}_mw"] = tso1
        out[f"origins_{name}"] = df.index[pos]
    return out