"""Host stand-ins for heterogeneous deployment toolchains (one Keras model, different quantizers).

TFLite / TFLM / CMSIS-NN / ESP-NN are (designed to be) bit-identical, so they count as one
"device". Real fleet heterogeneity comes from different toolchains, each with its own quantizer:
  ort-int8-pc   ONNX Runtime static PTQ, QDQ, INT8 weights per channel, INT8 activations,
                MinMax calibration; CPU EP runs fused integer kernels (QLinearConv).
  ort-int8-pt   same, one weight scale per tensor.
  espdl-s3      ESP-DL toolchain (esp-ppq) for ESP32-S3: power-of-two scales, symmetric INT8,
                KL calibration, 20-bit bias, round-half-up; ConvTranspose -> InsertZeros + Conv.
                Scores come from esp-ppq's simulator (TorchExecutor), not from the chip.
  espdl-p4      same for ESP32-P4: 32-bit bias, round-half-even.
Every scorer returns reconstruction MSE of the dequantized output vs the float input,
exactly like coda.model.score_from_recon (same `channels` option).

Model coverage (runtimes_for): conv and dense autoencoders run on all four. The unrolled
recurrent autoencoders (lstm, gru) are cached on none of them:
  ONNX Runtime  static quantization keeps Tanh (and Sub for GRU) in float32, because the CPU
                provider has no integer kernel for them: a mixed model, not full integer.
  ESP-DL        export needs batch 1 and onnxsim folds the batch-1 transposes into Reshapes,
                so the simulator runs one window at a time: more than an hour per cached
                run and target.
Numbers: experiments/probe_recurrent_backends.py, docs/results_ablations.md.
"""
import contextlib
import io
import logging
import os
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf

from .model import score_from_recon

RUNTIMES = ("ort-int8-pc", "ort-int8-pt", "espdl-s3", "espdl-p4")
THREADS = 3


def runtimes_for(model_kind: str) -> tuple:
    """Runtimes that run `model_kind` (coda.model.MODELS) as a full-integer model."""
    return RUNTIMES if model_kind in ("conv", "dense") else ()


class Scorer:
    """Callable windows (N, L, F) float32 -> scores (N,); `model_bytes` = deployed model size.

    channels: as in coda.model.score_from_recon (None = all channels).
    """

    def __init__(self, predict, model_bytes: int, batch: int = 1024, channels=None):
        self._predict, self.model_bytes, self.batch = predict, model_bytes, batch
        self.channels = channels

    def recon(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        return np.concatenate([self._predict(x[i:i + self.batch]) for i in range(0, len(x), self.batch)])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return score_from_recon(x, self.recon(x), self.channels)


def to_onnx(model: tf.keras.Model, batch=None, opset: int = 17):
    """Keras -> ONNX (tf2onnx) -> onnxsim. batch=None keeps a dynamic batch dimension."""
    import onnxsim
    import tf2onnx
    spec = (tf.TensorSpec((batch,) + tuple(model.input_shape[1:]), tf.float32, name="x"),)
    fn = tf.function(lambda x: model(x, training=False))
    with contextlib.redirect_stdout(io.StringIO()):
        proto, _ = tf2onnx.convert.from_function(fn, input_signature=spec, opset=opset)
    simp, ok = onnxsim.simplify(proto)
    return simp if ok else proto


# ---------------------------------------------------------------- ONNX Runtime static INT8
def ort_int8(model: tf.keras.Model, representative: np.ndarray, per_channel: bool = True,
             calibrate: str = "MinMax") -> Scorer:
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"x": representative[i:i + 1].astype(np.float32)}
                            for i in range(len(representative))])

        def get_next(self):
            return next(self.it, None)

    logging.getLogger("onnxruntime").setLevel(logging.ERROR)
    with tempfile.TemporaryDirectory() as d:
        f32, q8 = Path(d) / "fp32.onnx", Path(d) / "int8.onnx"
        onnx.save(to_onnx(model), f32)
        quantize_static(str(f32), str(q8), Reader(), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        per_channel=per_channel, calibrate_method=getattr(CalibrationMethod, calibrate))
        blob = q8.read_bytes()
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = THREADS, 1
    so.log_severity_level = 3
    sess = ort.InferenceSession(blob, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return Scorer(lambda x: sess.run(None, {name: x})[0], len(blob))


# ---------------------------------------------------------------- ESP-DL (esp-ppq)
def espdl(model: tf.keras.Model, representative: np.ndarray, target: str = "esp32s3",
          quant_type: str = "w8a8", export_dir: str | None = None) -> Scorer:
    """Quantize with esp-ppq for `target`, export .espdl, simulate integer inference on the host."""
    import onnx
    import torch
    torch.set_num_threads(THREADS)
    from esp_ppq.api import espdl_quantize_onnx
    from esp_ppq.executor import TorchExecutor

    with tempfile.TemporaryDirectory() as d:
        out = Path(export_dir or d)
        out.mkdir(parents=True, exist_ok=True)
        f32, f_espdl = Path(d) / "fp32.onnx", out / f"model_{target}.espdl"
        onnx.save(to_onnx(model, batch=1), f32)  # ESP-DL export requires batch 1
        calib = [torch.from_numpy(r[None].astype(np.float32)) for r in representative]
        with contextlib.redirect_stdout(io.StringIO()), open(os.devnull, "w") as null, \
                contextlib.redirect_stderr(null):
            graph = espdl_quantize_onnx(
                str(f32), str(f_espdl), calib_dataloader=calib, calib_steps=len(calib),
                input_shape=[1] + list(representative.shape[1:]), target=target,
                quant_type=quant_type, error_report=False, verbose=0)
        nbytes = f_espdl.stat().st_size
    # The exported graph has batch 1. Reshape targets that start with 1 (Flatten / Reshape of
    # the dense model) would reject a batch in the simulator, so their batch dimension is set
    # to -1 here, after export. The conv model has no Reshape, so nothing changes for it.
    patched = 0
    for op in graph.operations.values():
        if op.type == "Reshape" and op.inputs[1].is_parameter and int(op.inputs[1].value[0]) == 1:
            shape = op.inputs[1].value.clone()
            shape[0] = -1
            op.inputs[1].value = shape
            patched += 1
    ex = TorchExecutor(graph, device="cpu")

    def predict(x):
        with torch.no_grad():
            return ex.forward(torch.from_numpy(x))[0].numpy()

    batch = 512
    if patched:  # the batched simulator must agree with one window at a time; else go one by one
        x = np.ascontiguousarray(representative[:4], dtype=np.float32)
        try:
            ok = np.array_equal(predict(x), np.concatenate([predict(x[i:i + 1]) for i in range(len(x))]))
        except Exception:  # noqa: BLE001  (e.g. unrolled recurrent graphs: batch-1 transposes)
            ok = False
        batch = 512 if ok else 1
    return Scorer(predict, nbytes, batch=batch)


def build(name: str, model: tf.keras.Model, representative: np.ndarray, channels=None) -> Scorer:
    if name == "ort-int8-pc":
        scorer = ort_int8(model, representative, per_channel=True)
    elif name == "ort-int8-pt":
        scorer = ort_int8(model, representative, per_channel=False)
    elif name == "espdl-s3":
        scorer = espdl(model, representative, target="esp32s3")
    elif name == "espdl-p4":
        scorer = espdl(model, representative, target="esp32p4")
    else:
        raise ValueError(name)
    scorer.channels = channels
    return scorer
