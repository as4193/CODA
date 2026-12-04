"""Stronger 4-bit variants (coda.quantize.W4_VARIANTS): w4a8-mse and w4a8-qat.

The default variants must not change (their cached scores are checked byte for byte by
tests/test_ablation_options.py::test_default_smd_scores_identical); here: grid, MSE, QAT
determinism, the original model left untouched, and the --extra-variants folder name.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))


def _toy(seed=0, n=300):
    import tensorflow as tf
    from coda import model as M
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    t = np.arange(16)[None, :, None]
    x = (0.5 + 0.4 * np.sin(t / 3 + rng.uniform(0, 6, size=(n, 1, 4)))).astype(np.float32)
    m = M.train(M.build_model("conv", 16, 4, 16), x, seed, epochs=3, batch=64)
    return m, x


def _kernels(model):
    from coda.quantize import _kernel_slots
    out = []
    for layer in model.layers:
        w = layer.get_weights()
        out += [np.moveaxis(w[i], axis, -1).reshape(-1, w[i].shape[axis]) for i, axis in _kernel_slots(layer)]
    return out


def test_registry_and_folder():
    import cache_scores as cs
    from coda import quantize as Q
    assert Q.VARIANTS == ("int8-pc", "int8-pt", "w4a8")  # default cache unchanged
    assert Q.ALL_VARIANTS == Q.VARIANTS + ("w4a8-mse", "w4a8-qat")
    assert cs.folder("smd", "blocks", extra=True) == "scores_blocks_w4better"
    assert cs.folder("smd", "blocks") == "scores_blocks"


def test_mse_grid_and_error():
    from coda.quantize import _mse_columns, _round_columns
    rng = np.random.default_rng(1)
    k = rng.standard_t(3, size=(80, 12)).astype(np.float32)  # heavy tails: clipping helps
    q, naive = _mse_columns(k, 7), _round_columns(k, 7)
    for j in range(k.shape[1]):
        assert len(np.unique(q[:, j])) <= 16
        assert ((q[:, j] - k[:, j]) ** 2).sum() <= ((naive[:, j] - k[:, j]) ** 2).sum() * (1 + 1e-5)
    assert ((q - k) ** 2).sum() < ((naive - k) ** 2).sum()
    assert np.array_equal(_mse_columns(np.zeros((5, 2), np.float32), 7), np.zeros((5, 2)))


def test_mse_model_all_layer_types():
    from coda import model as M
    from coda.quantize import _kernel_slots, _round_weights_mse
    for kind in ("conv", "dense", "gru"):
        m = M.build_model(kind, 8, 5, 16)
        q = _round_weights_mse(m, 4)
        for a, b in zip(_kernels(m), _kernels(q)):
            assert max(len(np.unique(c)) for c in b.T) <= 16
            assert not np.array_equal(a, b)
        for la, lb in zip(m.layers, q.layers):
            kernels = {i for i, _ in _kernel_slots(la)}
            for i, (a, b) in enumerate(zip(la.get_weights(), lb.get_weights())):
                if i not in kernels:
                    assert np.array_equal(a, b)  # biases untouched


def test_qat_deterministic_and_leaves_original():
    from coda import quantize as Q
    m, x = _toy()
    before = [w.copy() for w in m.get_weights()]
    q1 = Q.qat_finetune(m, x, seed=3, epochs=2, batch=64)
    q2 = Q.qat_finetune(m, x, seed=3, epochs=2, batch=64)
    for a, b in zip(m.get_weights(), before):
        assert np.array_equal(a, b)  # host model untouched
    for a, b in zip(q1.get_weights(), q2.get_weights()):
        assert np.array_equal(a, b)
    assert any(not np.array_equal(a, b) for a, b in zip(q1.get_weights(), before))


def test_qat_reduces_quantized_error_and_converts():
    from coda import quantize as Q
    from coda.model import score_fp32
    m, x = _toy()
    naive = Q._round_weights(m, 4)
    qat = Q._round_weights(Q.qat_finetune(m, x, seed=0, epochs=5, batch=64), 4)
    assert score_fp32(qat, x).mean() < score_fp32(naive, x).mean()
    for k in _kernels(qat):
        assert max(len(np.unique(c)) for c in k.T) <= 16
    tfl = Q.convert(m, x[:50], "w4a8-qat", fit=x, seed=0)
    assert np.isfinite(Q.score_int8(tfl, x[:20])).all()
    with pytest.raises(ValueError):
        Q.convert(m, x[:50], "w4a8-qat")
    with pytest.raises(ValueError):
        Q.convert(m, x[:50], "w2a8")
    # fit / seed are ignored by the default variants
    assert Q.convert(m, x[:50], "w4a8") == Q.convert(m, x[:50], "w4a8", fit=x, seed=7)
