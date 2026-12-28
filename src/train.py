"""Training helpers: fixed seeds, early stopping."""
import os
import random

import numpy as np


def set_seed(seed=42):
    """Fix every random generator so results can be reproduced."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)


def train_model(model, data, epochs=100, batch_size=64, lr=1e-3, patience=10, verbose=0):
    """Compile with Adam + MSE, train with early stopping on the validation loss."""
    from tensorflow import keras
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                         restore_best_weights=True)
    return model.fit([data["X_train"], data["F_train"]], data["y_train"],
                     validation_data=([data["X_val"], data["F_val"]], data["y_val"]),
                     epochs=epochs, batch_size=batch_size, callbacks=[stop], verbose=verbose)


def predict_mw(model, data, split):
    """Predictions for 'val' or 'test', converted to MW."""
    pred = model.predict([data[f"X_{split}"], data[f"F_{split}"]], verbose=0)
    return pred * data["load_std"] + data["load_mean"]