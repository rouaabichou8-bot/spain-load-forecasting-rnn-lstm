"""Metrics, result tables and plots."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def to_mw(pred_scaled, data):
    """Convert scaled model outputs back to MW."""
    return pred_scaled * data["load_std"] + data["load_mean"]


def compute_metrics(y_true, y_pred):
    """MAE and RMSE in MW, MAPE in %, over all days and all samples."""
    err = np.asarray(y_pred) - np.asarray(y_true)
    return {
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "MAPE": float((np.abs(err) / np.asarray(y_true)).mean() * 100),
    }


def mae_per_day(y_true, y_pred):
    """MAE for each of the 7 forecast days (array of length 7)."""
    return np.abs(np.asarray(y_pred) - np.asarray(y_true)).mean(axis=0)


def append_result(row, path="../reports/results.csv"):
    """Add (or replace) one line in the results table, identified by model+window+split."""
    path = Path(path)
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        keys = ["model", "window", "split"]
        mask = np.ones(len(old), dtype=bool)
        for k in keys:
            mask &= old[k].astype(str) == str(row[k])
        old = old[~mask]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def plot_history(history, title="Learning curves"):
    """Training vs validation loss (the main tool to diagnose over/underfitting)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history.history["loss"], label="train")
    ax.plot(history.history["val_loss"], label="validation")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss (MSE, scaled)"); ax.set_title(title); ax.legend()
    return fig