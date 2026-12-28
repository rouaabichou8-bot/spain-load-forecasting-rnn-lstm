"""Model definitions. Every model has two inputs: the past window and the future calendar."""
from tensorflow import keras
from tensorflow.keras import layers


def build_mlp(window, n_features, units=128, dropout=0.2):
    """ANN baseline: flatten the whole window, then dense layers."""
    seq = keras.Input(shape=(window, n_features), name="window")
    fut = keras.Input(shape=(7, 2), name="future_calendar")
    x = layers.Concatenate()([layers.Flatten()(seq), layers.Flatten()(fut)])
    x = layers.Dense(units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(units // 2, activation="relu")(x)
    out = layers.Dense(7, name="daily_means")(x)
    return keras.Model([seq, fut], out, name="mlp")