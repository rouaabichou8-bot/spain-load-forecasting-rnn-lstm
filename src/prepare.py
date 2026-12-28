"""Chronological split, scaling and sliding windows (no data leakage).

Task: at the end of a day (23:00 Madrid time) look at the last `window` hours
and predict the mean load of each of the next 7 days (7 outputs).

Inputs of the models:
  * X: the last `window` hours (load, weather, calendar)           -> (n, window, n_features)
  * F: calendar of the 7 FUTURE days (is_holiday, is_weekend).     -> (n, 7, 2)
       Calendars are known in advance, so this is not leakage.
       Future weather and future load are NEVER given to the model.
"""
import numpy as np
import pandas as pd
from dateutil.easter import easter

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
                 "doy_sin", "doy_cos", "is_weekend", "is_holiday"]
FUTURE_COLS = ["is_holiday", "is_weekend"]


def spain_holidays(years):
    """Main Spanish holidays: fixed national dates + Holy Thursday and Good Friday."""
    days = set()
    for y in years:
        for month, day in [(1, 1), (1, 6), (5, 1), (8, 15), (10, 12), (11, 1), (12, 6), (12, 8), (12, 25)]:
            days.add(pd.Timestamp(year=y, month=month, day=day))
        e = pd.Timestamp(easter(y))
        days.add(e - pd.Timedelta(days=3))   # Holy Thursday (most regions)
        days.add(e - pd.Timedelta(days=2))   # Good Friday
    return days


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
    holidays = spain_holidays(range(idx.year.min(), idx.year.max() + 1))
    out["is_holiday"] = idx.normalize().tz_localize(None).isin(holidays).astype(float)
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


def make_windows(values, load, tso, future_cal, pos, window):
    """Build X (inputs), F (future calendar), y (7 daily means), baselines (in MW)."""
    X = values[pos[:, None] + np.arange(-window + 1, 1)]                  # (n, window, F)
    block = lambda arr: arr[pos[:, None] + 1 + np.arange(HORIZON_HOURS)]
    y = block(load).reshape(len(pos), 7, 24).mean(2)
    F = block(future_cal).reshape(len(pos), 7, 24, -1).mean(2)            # (n, 7, 2)
    # naive: the same hours one week earlier = the last 168 hours, averaged per 24h block
    naive = load[pos[:, None] - HORIZON_HOURS + 1 + np.arange(HORIZON_HOURS)].reshape(len(pos), 7, 24).mean(2)
    tso_day1 = tso[pos[:, None] + 1 + np.arange(24)].mean(1)              # TSO forecast, day 1 only
    return X.astype(np.float32), F.astype(np.float32), y, naive, tso_day1


def prepare_data(window=168, use_weather=True, stride_train=3, stride_eval=24, raw_dir=RAW_DIR):
    """Return a dict with scaled X/F/y for train/val/test + MW baselines + scaler stats."""
    df = add_calendar_features(load_clean_dataset(raw_dir))
    cols = get_feature_columns(df, use_weather)

    # Scaler fitted on the TRAIN period only (2015-2016) -> no leakage.
    train_rows = df.loc[PERIODS["train"][0]:PERIODS["train"][1], cols]
    mean, std = train_rows.mean(), train_rows.std().replace(0, 1.0)
    scaled = ((df[cols] - mean) / std).values
    load_mw, tso_mw = df["load"].values, df["tso_forecast"].values
    future_cal = df[FUTURE_COLS].values                      # raw 0/1 flags, not scaled
    load_mean, load_std = float(mean["load"]), float(std["load"])

    out = {"features": cols, "load_mean": load_mean, "load_std": load_std, "window": window}
    for name, period in PERIODS.items():
        stride = stride_train if name == "train" else stride_eval
        pos = origin_positions(df.index, period, window, stride)
        X, F, y, naive, tso1 = make_windows(scaled, load_mw, tso_mw, future_cal, pos, window)
        out[f"X_{name}"] = X
        out[f"F_{name}"] = F
        out[f"y_{name}"] = ((y - load_mean) / load_std).astype(np.float32)   # scaled target
        out[f"y_{name}_mw"] = y                                              # target in MW
        out[f"naive_{name}_mw"] = naive
        out[f"tso1_{name}_mw"] = tso1
        out[f"origins_{name}"] = df.index[pos]
    return out