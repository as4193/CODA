"""Why the recurrent autoencoders are cached on TFLite only (evidence for coda.runtimes.runtimes_for).

For one SMD machine and seed, per cell type (gru, lstm), records:
  keras_rnn   a non-unrolled Keras LSTM/GRU autoencoder: does TFLite full-integer conversion work?
  tflite      the unrolled model: op counts, tensor types, size, score shift vs FP32
  ort         ONNX Runtime static INT8: which ops the CPU provider runs as integer kernels and
              which stay in float32 (from the graph ORT actually executes)
  espdl       esp-ppq for ESP32-S3: quantization time, .espdl size, seconds per window in the
              simulator (batch 1 only), score shift vs FP32 on N_WIN calibration windows
Writes <results>/probe_recurrent_backends.json ($CODA_RESULTS or results/).
Usage: python experiments/probe_recurrent_backends.py [--machine machine-3-11] [--seed 0]
"""
import argparse
import collections
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RESULTS = Path(os.environ.get("CODA_RESULTS") or ROOT / "results")
N_WIN = 200


def shift_stats(dev: np.ndarray, fp: np.ndarray) -> dict:
    return {"mean_abs_shift_over_mean_score": float(np.abs(dev - fp).mean() / fp.mean()),
            "pearson_with_fp32": float(np.corrcoef(dev, fp)[0, 1])}


def keras_rnn_conversion(cell: str, s, rep) -> dict:
    import tensorflow as tf
    from coda.quantize import convert
    L = tf.keras.layers
    rnn = {"lstm": L.LSTM, "gru": L.GRU}[cell]
    x_in = L.Input(s.fit.shape[1:])
    h = L.RepeatVector(s.fit.shape[1])(rnn(32)(x_in))
    model = tf.keras.Model(x_in, L.Dense(s.fit.shape[2])(rnn(32, return_sequences=True)(h)))
    try:
        return {"converts": True, "bytes": len(convert(model, rep, "int8-pc"))}
    except Exception as e:  # noqa: BLE001
        lines = [ln for ln in str(e).splitlines() if "error:" in ln]
        return {"converts": False, "error": (lines[0] if lines else str(e))[-300:]}


def tflite_info(model, s, rep, fp) -> dict:
    import tensorflow as tf
    from coda.quantize import convert, score_int8
    tfl = convert(model, rep, "int8-pc")
    it = tf.lite.Interpreter(model_content=tfl)
    return {"bytes": len(tfl),
            "ops": dict(collections.Counter(o["op_name"] for o in it._get_ops_details())),
            "tensor_dtypes": dict(collections.Counter(np.dtype(d["dtype"]).name for d in it.get_tensor_details())),
            **shift_stats(score_int8(tfl, s.cal[:N_WIN]), fp)}


def ort_info(model, s, rep, fp) -> dict:
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from coda.model import score_from_recon
    from coda.runtimes import to_onnx

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"x": rep[i:i + 1]} for i in range(len(rep))])

        def get_next(self):
            return next(self.it, None)

    with tempfile.TemporaryDirectory() as d:
        f32, q8, opt = Path(d) / "fp32.onnx", Path(d) / "int8.onnx", Path(d) / "opt.onnx"
        onnx.save(to_onnx(model), f32)
        t0 = time.time()
        quantize_static(str(f32), str(q8), Reader(), quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8,
                        weight_type=QuantType.QInt8, per_channel=True, calibrate_method=CalibrationMethod.MinMax)
        t_quant = time.time() - t0
        so = ort.SessionOptions()
        so.optimized_model_filepath = str(opt)  # the graph the CPU provider executes
        so.intra_op_num_threads, so.log_severity_level = 3, 3
        sess = ort.InferenceSession(str(q8), so, providers=["CPUExecutionProvider"])
        ops = collections.Counter(n.op_type for n in onnx.load(opt).graph.node)
        nbytes = q8.stat().st_size
    x = s.cal[:N_WIN]
    dev = score_from_recon(x, sess.run(None, {sess.get_inputs()[0].name: x})[0])
    arith = ("MatMul", "Add", "Sub", "Mul", "Sigmoid", "Tanh", "Gemm")
    return {"bytes": nbytes, "quantize_seconds": round(t_quant, 1), "executed_ops": dict(ops),
            "integer_kernels": {k: v for k, v in ops.items() if k.startswith("QLinear")},
            "float32_arithmetic": {k: v for k, v in ops.items() if k in arith},
            **shift_stats(dev, fp)}


def espdl_info(model, s, rep, fp) -> dict:
    from coda.runtimes import espdl
    try:
        t0 = time.time()
        scorer = espdl(model, rep, target="esp32s3")
        t_build = time.time() - t0
        batch = scorer.batch  # 1: the exported graph has batch-1 transposes folded into Reshapes
        scorer.batch = 1
        t0 = time.time()
        dev = scorer(s.cal[:N_WIN])
        return {"bytes": scorer.model_bytes, "quantize_seconds": round(t_build, 1), "simulator_batch": batch,
                "seconds_per_window": round((time.time() - t0) / N_WIN, 4), **shift_stats(dev, fp)}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[-300:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="machine-3-11")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(3)
    from coda.data import make_splits
    from coda.model import build_model, score_fp32, train
    s = make_splits(args.machine, seed=args.seed)
    rep = s.fit[np.random.default_rng(args.seed).choice(len(s.fit), 500, replace=False)]
    out = {"machine": args.machine, "seed": args.seed, "n_windows": N_WIN,
           "windows_per_cached_run": int(sum(map(len, (s.cal, s.test_normal, s.test_all))) + 4000)}
    for cell in ("gru", "lstm"):
        model = train(build_model(cell, s.fit.shape[1], s.fit.shape[2]), s.fit, args.seed)
        fp = score_fp32(model, s.cal[:N_WIN])
        out[cell] = {"keras_rnn": keras_rnn_conversion(cell, s, rep), "tflite": tflite_info(model, s, rep, fp),
                     "ort": ort_info(model, s, rep, fp), "espdl": espdl_info(model, s, rep, fp)}
        print(cell, json.dumps(out[cell], indent=1), flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "probe_recurrent_backends.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"saved {RESULTS / 'probe_recurrent_backends.json'}")


if __name__ == "__main__":
    main()
