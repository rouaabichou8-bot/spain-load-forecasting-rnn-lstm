"""Recurrent models (SimpleRNN and LSTM) sharing exactly the same structure."""
from tensorflow import keras
from tensorflow.keras import layers


def build_recurrent(cell, window, n_features, units=64, dropout=0.2):
    """Build a one-layer recurrent forecaster.

    cell: "rnn" or "lstm". Everything else is identical for both, so that
    the recurrent cell is the only architectural difference.
    """
    cells = {"rnn": layers.SimpleRNN, "lstm": layers.LSTM}

    x_in = keras.Input(shape=(window, n_features), name="window")
    f_in = keras.Input(shape=(7, 2), name="future_calendar")

    # Read the window hour by hour and keep only the last hidden state
    h = cells[cell](units, name=cell)(x_in)
    h = layers.Dropout(dropout)(h)

    # Add the calendar of the 7 target days (known in advance)
    f = layers.Flatten()(f_in)
    z = layers.Concatenate()([h, f])
    out = layers.Dense(7, name="daily_means")(z)

    return keras.Model([x_in, f_in], out, name=f"{cell}_w{window}")