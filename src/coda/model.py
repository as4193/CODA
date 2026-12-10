"""Autoencoders (1D-conv by default; dense and recurrent for comparison); score = reconstruction MSE."""
import numpy as np
import tensorflow as tf

MODELS = ("conv", "dense", "lstm", "gru")
# Score modes: the channels (features) the reconstruction error is averaged over.
# "telemetry" is for NASA SMAP/MSL, where column 0 is the telemetry value and the other
# columns are one-hot commands (see coda.data). The model still reconstructs every channel.
SCORE_CHANNELS = {"all": None, "telemetry": (0,)}


def build_autoencoder(length: int, n_features: int, width: int = 32) -> tf.keras.Model:
    """Three conv layers down, three up. Uses only ops that TFLite Micro supports in INT8."""
    L = tf.keras.layers
    x_in = L.Input((length, n_features))
    h = L.Conv1D(width, 5, strides=2, padding="same", activation="relu")(x_in)
    h = L.Conv1D(width // 2, 5, strides=2, padding="same", activation="relu")(h)
    h = L.Conv1D(width // 4, 3, strides=1, padding="same", activation="relu")(h)  # bottleneck
    h = L.Conv1DTranspose(width // 2, 5, strides=2, padding="same", activation="relu")(h)
    h = L.Conv1DTranspose(width, 5, strides=2, padding="same", activation="relu")(h)
    x_out = L.Conv1D(n_features, 3, padding="same")(h)
    return tf.keras.Model(x_in, x_out)


def build_dense_autoencoder(length: int, n_features: int, width: int = 32) -> tf.keras.Model:
    """MLP on the flattened window: L*F -> 2w -> w/2 -> 2w -> L*F.

    SMD with the default width 32: 2432 -> 64 -> 16 -> 64 -> 2432 (315,920 parameters).
    TFLite: FULLY_CONNECTED and RESHAPE only.
    """
    L = tf.keras.layers
    x_in = L.Input((length, n_features))
    h = L.Flatten()(x_in)
    h = L.Dense(2 * width, activation="relu")(h)
    h = L.Dense(width // 2, activation="relu")(h)  # bottleneck
    h = L.Dense(2 * width, activation="relu")(h)
    h = L.Dense(length * n_features)(h)
    return tf.keras.Model(x_in, L.Reshape((length, n_features))(h))


def build_recurrent_autoencoder(length: int, n_features: int, width: int = 32,
                                cell: str = "gru") -> tf.keras.Model:
    """Encoder-decoder recurrent autoencoder (EncDec-AD style) with `width` units per layer.

    The encoder reads the window; its last state is the decoder input at every step; a
    per-step Dense layer maps the decoder states back to the channels.
    Both layers are unrolled (unroll=True), so the graph holds only FULLY_CONNECTED, ADD, SUB,
    MUL, LOGISTIC, TANH and shape ops, and TFLite converts it to full INT8. A non-unrolled
    Keras 3 LSTM/GRU does not convert (TensorList ops), and RepeatVector becomes an INT8 TILE
    that the TFLite reference resolver lacks, hence the Concatenate.
    """
    L = tf.keras.layers
    rnn = {"lstm": L.LSTM, "gru": L.GRU}[cell]
    x_in = L.Input((length, n_features))
    h = rnn(width, unroll=True)(x_in)
    h = L.Concatenate(axis=1)([L.Reshape((1, width))(h)] * length)
    h = rnn(width, return_sequences=True, unroll=True)(h)
    return tf.keras.Model(x_in, L.Dense(n_features)(h))


def build_model(kind: str, length: int, n_features: int, width: int = 32) -> tf.keras.Model:
    """kind in MODELS; "conv" is build_autoencoder (the default detector)."""
    if kind == "conv":
        return build_autoencoder(length, n_features, width)
    if kind == "dense":
        return build_dense_autoencoder(length, n_features, width)
    if kind in ("lstm", "gru"):
        return build_recurrent_autoencoder(length, n_features, width, cell=kind)
    raise ValueError(kind)


def train(model: tf.keras.Model, x: np.ndarray, seed: int, epochs: int = 20,
          batch: int = 256) -> tf.keras.Model:
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    # Re-create the layers so initial weights also come from `seed`
    # (the caller usually builds the model before the seed is set).
    model = tf.keras.models.clone_model(model)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    model.fit(x, x, epochs=epochs, batch_size=batch, validation_split=0.1, shuffle=True,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
              verbose=0)
    return model


def score_from_recon(x: np.ndarray, x_hat: np.ndarray, channels=None) -> np.ndarray:
    """Per-window reconstruction MSE. The firmware computes the same quantity.

    channels=None (default): mean over all channels. Otherwise a sequence of channel indices,
    and the mean runs over those channels only (see SCORE_CHANNELS).
    """
    if channels is None:
        return ((x - x_hat) ** 2).mean(axis=(1, 2))
    c = list(channels)
    return ((x[..., c] - x_hat[..., c]) ** 2).mean(axis=(1, 2))


def score_fp32(model: tf.keras.Model, x: np.ndarray, batch: int = 1024, channels=None) -> np.ndarray:
    return score_from_recon(x, model.predict(x, batch_size=batch, verbose=0), channels)
