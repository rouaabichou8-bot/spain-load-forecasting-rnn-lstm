"""Reference forecasts that the neural networks must beat."""
import numpy as np
import pandas as pd


def calendar_baseline(df, origins, train_period=("2015", "2016")):
    """Mean load by (weekday, month) learned on the TRAIN period; holidays use the mean of train holidays.

    df: output of add_calendar_features(load_clean_dataset()). Returns (n, 7) in MW.
    """
    daily = df.resample("D").agg({"load": "mean", "is_holiday": "max"})
    train = daily.loc[train_period[0]:train_period[1]]
    normal = train[train["is_holiday"] == 0]
    table = normal.groupby([normal.index.dayofweek, normal.index.month])["load"].mean()
    holiday_mean = train.loc[train["is_holiday"] == 1, "load"].mean()
    preds = np.zeros((len(origins), 7))
    for i, origin in enumerate(origins):
        day0 = origin.tz_localize(None).normalize()
        for k in range(1, 8):
            day = day0 + pd.Timedelta(days=k)
            hol = daily["is_holiday"].get(day.tz_localize(df.index.tz), 0.0)
            preds[i, k - 1] = holiday_mean if hol == 1 else table[(day.dayofweek, day.month)]
    return preds