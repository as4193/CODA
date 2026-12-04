"""Post-training quantization variants and host-side integer inference.

Each variant stands for one deployment target in a heterogeneous fleet:
  int8-pc  TFLite default: INT8 weights per output channel, INT8 activations.
  int8-pt  INT8 weights per tensor (one scale per layer), as some vendor runtimes use.
  w4a8     4-bit weights per output channel, INT8 activations. Weights are rounded to a
           16-level grid before conversion, so the INT8 model holds only 4-bit values
           (CMSIS-NN and TFLM can store these packed as int4). Naive: max-abs scale per
           channel, round to nearest, no fine-tuning.
Stronger 4-bit variants (W4_VARIANTS; not in the default cache, see cache_scores.py
--extra-variants). Same grid (16 levels, symmetric, per output channel) and the same INT8
activations / TFLite export path as w4a8; only how the 4-bit weights are chosen differs:
  w4a8-mse  post-training: per output channel, the clipping range (scale) is searched to
            minimize the weight MSE of the 4-bit grid (round to nearest).
  w4a8-qat  quantization-aware fine-tuning of a COPY of the trained FP32 model: 10 epochs
            on the fit data with 4-bit per-channel fake-quantized kernels in the forward pass
            (straight-through estimator: the gradient at the rounded kernel updates the float
            kernel), then exported exactly like w4a8 (max-abs grid of the fine-tuned kernels).
            Activations are not fake-quantized (INT8 activations alone are harmless here).
  The host threshold tau and all host (fp32) scores still come from the ORIGINAL FP32 model;
  the fine-tuned copy only produces the device model.
The same three variants apply to the dense and recurrent models of coda.model (Dense and
LSTM/GRU kernels are rounded per output unit for w4a8).
TFLite's reference and optimized INT8 kernels are bit-identical on the host, so kernel
choice is not a variant here; real boards are measured separately.
"""
import numpy as np
import tensorflow as tf

from .model import score_from_recon

VARIANTS = ("int8-pc", "int8-pt", "w4a8")
W4_VARIANTS = ("w4a8-mse", "w4a8-qat")
ALL_VARIANTS = VARIANTS + W4_VARIANTS
MSE_CLIPS = np.linspace(0.3, 1.0, 71)  # candidate clipping ratios (x max-abs) for w4a8-mse
QAT_EPOCHS, QAT_LR, QAT_BATCH = 10, 1e-4, 256  # fine-tuning: half the training epochs, lr / 10


def _round_columns(k: np.ndarray, levels: int) -> np.ndarray:
    """Round a (in, out) matrix to a symmetric grid with one scale per output unit (column)."""
    scale = np.abs(k).max(axis=0, keepdims=True) / levels
    scale[scale == 0] = 1.0
    return np.clip(np.round(k / scale), -levels - 1, levels) * scale


def _round_weights(model: tf.keras.Model, bits: int) -> tf.keras.Model:
    """Copy of `model` with kernels rounded to a symmetric per-output-channel grid.

    Conv kernels per output channel; Dense kernels and LSTM/GRU kernels and recurrent kernels
    per output unit (TFLite quantizes FULLY_CONNECTED weights per output unit as well).
    Biases are left alone.
    """
    q = tf.keras.models.clone_model(model)
    q.set_weights(model.get_weights())
    levels = 2 ** (bits - 1) - 1
    for layer in q.layers:
        if isinstance(layer, tf.keras.layers.Dense):
            k, *rest = layer.get_weights()
            layer.set_weights([_round_columns(k, levels), *rest])
            continue
        if isinstance(layer, (tf.keras.layers.LSTM, tf.keras.layers.GRU)):
            k, r, *rest = layer.get_weights()
            layer.set_weights([_round_columns(k, levels), _round_columns(r, levels), *rest])
            continue
        if not isinstance(layer, (tf.keras.layers.Conv1D, tf.keras.layers.Conv1DTranspose)):
            continue
        k, b = layer.get_weights()
        # Conv1D kernel: (k, in, out); Conv1DTranspose kernel: (k, out, in).
        axis = 1 if isinstance(layer, tf.keras.layers.Conv1DTranspose) else 2
        red = tuple(i for i in range(3) if i != axis)
        scale = np.abs(k).max(axis=red, keepdims=True) / levels
        scale[scale == 0] = 1.0
        layer.set_weights([np.clip(np.round(k / scale), -levels - 1, levels) * scale, b])
    return q


def _mse_columns(k: np.ndarray, levels: int) -> np.ndarray:
    """Round a (in, out) matrix to the symmetric grid of _round_columns, with the scale of each
    column chosen from MSE_CLIPS x max-abs to minimize the squared rounding error of that column."""
    k = k.astype(np.float64)
    amax = np.abs(k).max(axis=0)
    best, best_err = None, None
    for c in MSE_CLIPS:
        scale = c * amax / levels
        scale[scale == 0] = 1.0
        q = np.clip(np.round(k / scale), -levels - 1, levels) * scale
        err = ((q - k) ** 2).sum(axis=0)
        if best is None:
            best, best_err = q, err
        else:
            better = err < best_err
            best[:, better], best_err[better] = q[:, better], err[better]
    return best.astype(np.float32)


def _kernel_slots(layer):
    """(index in get_weights(), output axis) of every kernel that is quantized per output channel."""
    if isinstance(layer, tf.keras.layers.Dense):
        return ((0, 1),)
    if isinstance(layer, (tf.keras.layers.LSTM, tf.keras.layers.GRU)):
        return ((0, 1), (1, 1))
    if isinstance(layer, tf.keras.layers.Conv1DTranspose):
        return ((0, 1),)  # kernel (k, out, in)
    if isinstance(layer, tf.keras.layers.Conv1D):
        return ((0, 2),)  # kernel (k, in, out)
    return ()


def _map_kernels(model: tf.keras.Model, fn) -> tf.keras.Model:
    """Copy of `model` with fn((in, out) matrix) applied to every kernel, per output channel."""
    q = tf.keras.models.clone_model(model)
    q.set_weights(model.get_weights())
    for layer in q.layers:
        slots = _kernel_slots(layer)
        if not slots:
            continue
        w = layer.get_weights()
        for i, axis in slots:
            k = np.moveaxis(w[i], axis, -1)
            shp = k.shape
            w[i] = np.moveaxis(fn(k.reshape(-1, shp[-1])).reshape(shp), -1, axis).astype(w[i].dtype)
        layer.set_weights(w)
    return q


def _round_weights_mse(model: tf.keras.Model, bits: int) -> tf.keras.Model:
    """As _round_weights, but with the per-channel scale searched for minimum weight MSE."""
    levels = 2 ** (bits - 1) - 1
    return _map_kernels(model, lambda k: _mse_columns(k, levels))


def _fake_quant(v: tf.Tensor, axis: int, levels: int) -> tf.Tensor:
    """TF version of the max-abs per-channel grid of _round_weights (forward value only)."""
    red = [i for i in range(len(v.shape)) if i != axis]
    scale = tf.reduce_max(tf.abs(v), axis=red, keepdims=True) / levels
    scale = tf.where(scale == 0, tf.ones_like(scale), scale)
    return tf.clip_by_value(tf.round(v / scale), -levels - 1, levels) * scale


def qat_finetune(model: tf.keras.Model, fit: np.ndarray, seed: int = 0, bits: int = 4,
                 epochs: int = QAT_EPOCHS, lr: float = QAT_LR, batch: int = QAT_BATCH) -> tf.keras.Model:
    """Quantization-aware fine-tuning of a copy of `model` (the original is not touched).

    Each step: the float kernels are saved, replaced by their fake-quantized values, the
    reconstruction loss and gradients are computed at the quantized kernels, the float kernels
    are restored and updated with those gradients (straight-through estimator). Biases stay
    float. Deterministic for a fixed seed and TensorFlow thread count.
    """
    tf.keras.utils.set_random_seed(seed)
    q = tf.keras.models.clone_model(model)
    q.set_weights(model.get_weights())
    levels = 2 ** (bits - 1) - 1
    kern = []  # (variable, output axis)
    for layer in q.layers:
        slots = _kernel_slots(layer)
        if slots:
            ws = layer.weights
            # layer.weights lists the kernels first, in get_weights() order.
            kern += [(ws[i], axis) for i, axis in slots]
    opt = tf.keras.optimizers.Adam(lr)
    params = q.trainable_variables

    @tf.function
    def step(x):
        saved = [tf.identity(v) for v, _ in kern]
        for v, axis in kern:
            v.assign(_fake_quant(v, axis, levels))
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(q(x, training=True) - x))
        grads = tape.gradient(loss, params)
        for (v, _), s in zip(kern, saved):
            v.assign(s)
        opt.apply_gradients(zip(grads, params))
        return loss

    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(fit))
        for i in range(0, len(order) - batch + 1, batch):  # full batches only: one trace
            step(tf.constant(fit[np.sort(order[i:i + batch])]))
    return q


def convert(model: tf.keras.Model, representative: np.ndarray, variant: str = "int8-pc",
            fit: np.ndarray = None, seed: int = 0) -> bytes:
    """TFLite full-INT8 model of `variant` (ALL_VARIANTS). w4a8-qat needs the fit data `fit`."""
    if variant not in ALL_VARIANTS:
        raise ValueError(variant)
    if variant == "w4a8":
        model = _round_weights(model, 4)
    elif variant == "w4a8-mse":
        model = _round_weights_mse(model, 4)
    elif variant == "w4a8-qat":
        if fit is None:
            raise ValueError("w4a8-qat needs the fit data")
        model = _round_weights(qat_finetune(model, fit, seed), 4)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([w[None]] for w in representative)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    if variant == "int8-pt":
        conv._experimental_disable_per_channel = True
    return conv.convert()


def score_int8(tflite_model: bytes, x: np.ndarray, channels=None) -> np.ndarray:
    """Quantize input, run the integer model, dequantize output, return reconstruction MSE.

    channels: as in coda.model.score_from_recon (None = all channels).
    """
    interp = tf.lite.Interpreter(
        model_content=tflite_model,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    s_in, z_in = inp["quantization"]
    s_out, z_out = out["quantization"]
    interp.resize_tensor_input(inp["index"], (len(x),) + x.shape[1:])
    interp.allocate_tensors()
    xq = np.clip(np.round(x / s_in) + z_in, -128, 127).astype(np.int8)
    interp.set_tensor(inp["index"], xq)
    interp.invoke()
    x_hat = (interp.get_tensor(out["index"]).astype(np.float32) - z_out) * s_out
    return score_from_recon(x, x_hat, channels)
