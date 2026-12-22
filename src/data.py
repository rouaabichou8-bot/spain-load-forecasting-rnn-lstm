"""Data loading and cleaning for the Spain electricity load project."""
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
WEATHER_VARS = ["temp", "humidity", "wind_speed", "pressure", "clouds_all"]


def load_energy(raw_dir=RAW_DIR):
    """Load the energy file, keep the load columns, fix missing values."""
    df = pd.read_csv(raw_dir / "energy_dataset.csv")
    # Offsets change between winter (+01:00) and summer (+02:00): parse in UTC.
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time").sort_index()
    df = df[["total load actual", "total load forecast"]]
    df = df.rename(columns={"total load actual": "load",
                            "total load forecast": "tso_forecast"})
    # Short gaps only: interpolate linearly in time.
    df = df.interpolate(method="time", limit=6, limit_direction="both")
    return df


def load_weather(raw_dir=RAW_DIR):
    """Load the weather file and return one row per hour, one column per city/variable."""
    w = pd.read_csv(raw_dir / "weather_features.csv")
    w["city_name"] = w["city_name"].str.strip()          # ' Barcelona' -> 'Barcelona'
    w["time"] = pd.to_datetime(w["dt_iso"], utc=True)
    w = w.drop_duplicates(subset=["time", "city_name"], keep="first")
    w["temp"] = w["temp"] - 273.15                        # Kelvin -> Celsius
    # Physically impossible values -> missing, then interpolate
    w.loc[w["pressure"] > 1100, "pressure"] = np.nan
    w.loc[w["pressure"] < 900, "pressure"] = np.nan
    w.loc[w["wind_speed"] > 50, "wind_speed"] = np.nan
    w.loc[w["humidity"] <= 0, "humidity"] = np.nan
    w = w[["time", "city_name"] + WEATHER_VARS]
    wide = w.pivot(index="time", columns="city_name", values=WEATHER_VARS)
    wide.columns = [f"{city}_{var}" for var, city in wide.columns]
    wide = wide.sort_index().interpolate(method="time", limit=6, limit_direction="both")
    wide = wide.ffill().bfill()  # last resort for any longer gap
    return wide


def load_clean_dataset(raw_dir=RAW_DIR):
    """Return one hourly DataFrame: load, TSO forecast, weather of 5 cities."""
    energy = load_energy(raw_dir)
    weather = load_weather(raw_dir)
    df = energy.join(weather, how="left")
    return df