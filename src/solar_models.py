"""CNNs for solar cell defect detection: from scratch and with transfer learning."""
from tensorflow import keras
from tensorflow.keras import layers

SIZE = 160


def _inputs():
    """Grayscale image, random flips (training only), pixels scaled to [-1, 1], 3 channels."""
    x_in = keras.Input(shape=(SIZE, SIZE, 1), name="cell_image")
    z = layers.RandomFlip("horizontal_and_vertical")(x_in)
    z = layers.Rescaling(1 / 127.5, offset=-1)(z)
    z = layers.Concatenate()([z, z, z])
    return x_in, z


def build_scratch():
    x_in, z = _inputs()
    for filters in (16, 32, 64, 128):
        z = layers.Conv2D(filters, 3, padding="same", activation="relu")(z)
        z = layers.MaxPooling2D()(z)
    z = layers.GlobalAveragePooling2D()(z)
    z = layers.Dropout(0.3)(z)
    out = layers.Dense(1, activation="sigmoid")(z)
    return keras.Model(x_in, out, name="scratch_cnn")


def build_transfer(weights="imagenet"):
    """MobileNetV2 pretrained on ImageNet, frozen, with a new output layer."""
    base = keras.applications.MobileNetV2(input_shape=(SIZE, SIZE, 3), include_top=False,
                                          weights=weights)
    base.trainable = False
    x_in, z = _inputs()
    z = base(z, training=False)  # batch normalization stays in inference mode
    z = layers.GlobalAveragePooling2D()(z)
    z = layers.Dropout(0.3)(z)
    out = layers.Dense(1, activation="sigmoid")(z)
    return keras.Model(x_in, out, name="transfer_cnn"), base


def unfreeze_top(base, n_layers=30):
    """Fine-tuning: only the last layers of the pretrained network are trained."""
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False