"""Small CNN that reads the past week as a 7 x 24 image."""
from tensorflow import keras
from tensorflow.keras import layers


def build_cnn(n_features, dropout=0.3):
    """Rows are days, columns are hours, channels are the input features."""
    x_in = keras.Input(shape=(168, n_features), name="window")
    f_in = keras.Input(shape=(7, 2), name="future_calendar")

    z = layers.Reshape((7, 24, n_features), name="week_image")(x_in)
    z = layers.Conv2D(32, 3, padding="same", activation="relu")(z)
    z = layers.MaxPooling2D((2, 2))(z)
    z = layers.Conv2D(64, 3, padding="same", activation="relu")(z)
    z = layers.MaxPooling2D((1, 2))(z)
    z = layers.Flatten()(z)
    z = layers.Dropout(dropout)(z)

    f = layers.Flatten()(f_in)
    z = layers.Concatenate()([z, f])
    z = layers.Dense(64, activation="relu")(z)
    out = layers.Dense(7, name="daily_means")(z)

    return keras.Model([x_in, f_in], out, name="cnn_week_image")