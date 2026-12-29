"""LSTM with additive (Bahdanau-style) attention over all time steps."""
from tensorflow import keras
from tensorflow.keras import layers


def build_lstm_attention(window, n_features, units=128, dropout=0.4):
    """Same LSTM forecaster as before, plus an attention context vector."""
    x_in = keras.Input(shape=(window, n_features), name="window")
    f_in = keras.Input(shape=(7, 2), name="future_calendar")

    # All hidden states (one per hour) and the last one
    h_all, h_last, _ = layers.LSTM(units, return_sequences=True,
                                   return_state=True, name="lstm")(x_in)

    # score_t = v . tanh(W1 h_t + W2 h_last)
    keys = layers.Dense(units, name="att_keys")(h_all)
    query = layers.RepeatVector(window)(layers.Dense(units, name="att_query")(h_last))
    energy = layers.Activation("tanh")(layers.Add()([keys, query]))
    scores = layers.Dense(1, name="att_score")(energy)

    # One weight per hour; the weights sum to 1 over the window
    weights = layers.Softmax(axis=1, name="attention_weights")(scores)
    context = layers.Flatten()(layers.Dot(axes=1)([weights, h_all]))

    z = layers.Concatenate()([h_last, context])
    z = layers.Dropout(dropout)(z)
    f = layers.Flatten()(f_in)
    z = layers.Concatenate()([z, f])
    out = layers.Dense(7, name="daily_means")(z)

    return keras.Model([x_in, f_in], out, name=f"lstm_attention_w{window}")