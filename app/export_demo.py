"""Build the small files needed by the online demo. Run once from the project root."""
import shutil
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.append(str(ROOT))
from src.prepare import prepare_data

# Seed 42 is the first seed of the project: it was not picked using test results
MODEL = ROOT / "models" / "lstm_tuned_no_weather_w168_seed42.keras"

d = prepare_data(window=168, use_weather=False, raw_dir=ROOT / "data" / "raw")
saved = np.load(ROOT / "reports" / "test_predictions.npz")
load_col = list(d["features"]).index("load")

# Check 1: the model reproduces the predictions saved during the test evaluation
model = keras.models.load_model(MODEL, compile=False)
pred = model.predict([d["X_test"], d["F_test"]], verbose=0) * d["load_std"] + d["load_mean"]
gap = np.abs(pred - saved["lstm_tuned_no_weather|168|42"]).max()
print(f"check 1, largest gap with saved predictions: {gap:.2f} MW")
assert gap < 5, "the demo would not match the reported model"

# Check 2: the last day of window i+1 is the first target day of sample i
past = d["X_test"][:, :, load_col] * d["load_std"] + d["load_mean"]
diff = np.median(np.abs(past[1:, -24:].mean(axis=1) - d["y_test_mw"][:-1, 0]))
print(f"check 2, past load consistency: {diff:.1f} MW")
assert diff < 200, "past load is not rebuilt correctly"

np.savez_compressed(APP / "demo_data.npz",
                    X=d["X_test"].astype("float32"), F=d["F_test"].astype("float32"),
                    y=d["y_test_mw"], past_load=past.astype("float32"),
                    calendar=saved["calendar_mean|168|0"],
                    load_mean=d["load_mean"], load_std=d["load_std"])
shutil.copy(MODEL, APP / "model.keras")

# Same versions online as on this computer
names = ["keras", "numpy", "pandas", "streamlit"]
lines = [f"tensorflow-cpu=={tf.__version__}"] + [f"{n}=={version(n)}" for n in names]
(APP / "requirements.txt").write_text("\n".join(lines) + "\n")
print("created: app/demo_data.npz, app/model.keras, app/requirements.txt")