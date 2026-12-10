"""Ablation options (score channels, model type, window, width) must not change the default path.

test_default_smd_scores_identical retrains machine-3-11 seed 0 with the default options and
compares every cached array with the file written before these options existed
(results/scores_blocks/machine-3-11_seed0.npz, or under $CODA_RESULTS). About 1 minute.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from coda import data  # noqa: E402

RESULTS = Path(os.environ.get("CODA_RESULTS") or ROOT / "results")
REF = RESULTS / "scores_blocks" / "machine-3-11_seed0.npz"
if not REF.exists():  # written by scripts/demo.sh
    REF = RESULTS / "demo" / "scores_blocks" / "machine-3-11_seed0.npz"
HAVE_SMD = (data.SMD_DIR / "train" / "machine-3-11.txt").exists()


def test_score_from_recon_channels():
    from coda.model import SCORE_CHANNELS, score_from_recon
    rng = np.random.default_rng(0)
    x = rng.normal(size=(7, 64, 25)).astype(np.float32)
    y = rng.normal(size=(7, 64, 25)).astype(np.float32)
    legacy = ((x - y) ** 2).mean(axis=(1, 2))  # the formula before the option existed
    assert score_from_recon(x, y).tobytes() == legacy.tobytes()
    assert score_from_recon(x, y, SCORE_CHANNELS["all"]).tobytes() == legacy.tobytes()
    tel = score_from_recon(x, y, SCORE_CHANNELS["telemetry"])
    assert tel.dtype == np.float32
    np.testing.assert_allclose(tel, ((x[:, :, 0] - y[:, :, 0]) ** 2).mean(axis=1), rtol=1e-6)
    two = score_from_recon(x, y, (0, 3))
    np.testing.assert_allclose(two, ((x[:, :, [0, 3]] - y[:, :, [0, 3]]) ** 2).mean(axis=(1, 2)), rtol=1e-6)
    np.testing.assert_allclose(score_from_recon(x, y, range(25)), legacy, rtol=1e-6)


def test_output_folder_names():
    import cache_scores as cs
    assert cs.folder("smd", "blocks") == "scores_blocks"            # unchanged default paths
    assert cs.folder("smd", "time") == "scores_time"
    assert cs.folder("smap", "blocks") == "scores_smap_blocks"
    assert cs.folder("msl", "blocks", score="telemetry") == "scores_msl_blocks_tel"
    assert cs.folder("smd", "blocks", model="dense") == "scores_blocks_dense"
    assert cs.folder("smd", "blocks", window=128) == "scores_blocks_w128"
    assert cs.folder("smd", "blocks", width=16) == "scores_blocks_width16"
    assert cs.folder("smap", "blocks", "telemetry", "gru", 32, 64) == "scores_smap_blocks_tel_gru_w32_width64"
    assert cs.block_for(32) == 128 and cs.block_for(64) == 128 and cs.block_for(128) == 256


def test_model_builders():
    from coda import model as M
    conv = M.build_model("conv", 64, 38)
    ref = M.build_autoencoder(64, 38)
    assert [w.shape for w in conv.weights] == [w.shape for w in ref.weights]
    dense = M.build_model("dense", 64, 38)
    assert dense.count_params() == 315920  # 2432 -> 64 -> 16 -> 64 -> 2432
    for kind in M.MODELS:
        for length, nf, width in ((64, 38, 32), (32, 25, 16), (128, 38, 64)):
            if kind in ("lstm", "gru") and length != 32:
                continue  # unrolled graphs are slow to build; one size is enough here
            m = M.build_model(kind, length, nf, width)
            assert m.output_shape == (None, length, nf), (kind, length)
    with pytest.raises(ValueError):
        M.build_model("transformer", 64, 38)


def test_w4_rounding_dense_and_recurrent():
    """w4a8: every output unit of a Dense / GRU kernel holds at most 16 distinct values."""
    from coda import model as M
    from coda.quantize import _round_weights
    for kind in ("dense", "gru"):
        m = M.build_model(kind, 8, 5, 16)
        q = _round_weights(m, 4)
        for a, b in zip(m.layers, q.layers):
            if not a.weights:
                continue
            n_kernels = 2 if kind == "gru" and a.name.startswith("gru") else 1
            for i, (wa, wb) in enumerate(zip(a.get_weights(), b.get_weights())):
                if i < n_kernels:
                    assert max(len(np.unique(col)) for col in wb.T) <= 16
                    assert np.abs(wa - wb).max() <= np.abs(wa).max() / 7  # within one grid step
                else:
                    assert np.array_equal(wa, wb)  # biases untouched


def test_int8_and_runtime_scorers_use_channels():
    """Telemetry score of the integer back ends = error on column 0 of the same reconstruction."""
    import tensorflow as tf
    from coda import model as M
    from coda.quantize import convert, score_int8
    from coda.runtimes import Scorer, runtimes_for
    tf.keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, size=(40, 64, 25)).astype(np.float32)
    m = M.build_model("conv", 64, 25, 16)
    tfl = convert(m, x[:20], "int8-pc")
    full, tel = score_int8(tfl, x), score_int8(tfl, x, channels=(0,))
    assert full.tobytes() == score_int8(tfl, x, channels=None).tobytes()
    assert tel.shape == full.shape and not np.allclose(tel, full)
    # all channels one by one average back to the full score
    per = np.stack([score_int8(tfl, x, channels=(c,)) for c in range(25)])
    np.testing.assert_allclose(per.mean(0), full, rtol=1e-5)
    fp, fp_tel = M.score_fp32(m, x), M.score_fp32(m, x, channels=(0,))
    rec = m.predict(x, verbose=0)
    np.testing.assert_allclose(fp_tel, ((x[:, :, 0] - rec[:, :, 0]) ** 2).mean(1), rtol=1e-5)
    assert fp.tobytes() == M.score_from_recon(x, rec).tobytes()
    s = Scorer(lambda a: a * 0.5, 0)
    assert s(x).tobytes() == ((x - 0.5 * x) ** 2).mean(axis=(1, 2)).tobytes()
    s.channels = (0,)
    np.testing.assert_allclose(s(x), ((0.5 * x[:, :, 0]) ** 2).mean(1), rtol=1e-6)
    assert len(runtimes_for("conv")) == 4 and len(runtimes_for("dense")) == 4
    assert runtimes_for("lstm") == () and runtimes_for("gru") == ()


def test_espdl_simulator_batches_dense_model():
    """Dense model: Reshape batch dims are freed after export and batched = one window at a time."""
    import tensorflow as tf
    from coda import model as M
    from coda.runtimes import espdl
    tf.keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, size=(24, 8, 5)).astype(np.float32)
    scorer = espdl(M.build_model("dense", 8, 5, 8), x[:16], target="esp32s3")
    assert scorer.batch == 512
    one = np.concatenate([scorer.recon(x[i:i + 1]) for i in range(len(x))])
    assert np.array_equal(scorer.recon(x), one)
    conv = espdl(M.build_model("conv", 8, 5, 8), x[:16], target="esp32s3")
    assert conv.batch == 512  # conv graph: no Reshape, nothing patched


def test_threads_pinned_in_fresh_process():
    """cache_scores.fix_threads pins 3 intra-op threads when called before any TensorFlow op."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import cache_scores as cs, tensorflow as tf; "
            "cs.fix_threads(); cs.fix_threads(); print(tf.config.threading.get_intra_op_parallelism_threads())")
    out = subprocess.run([sys.executable, "-c", code, str(ROOT / "experiments")], check=True, capture_output=True,
                         text=True)
    assert out.stdout.strip().splitlines()[-1] == "3"


@pytest.mark.skipif(not (HAVE_SMD and REF.exists()),
                    reason="needs SMD and the reference cache results/scores_blocks/machine-3-11_seed0.npz")
def test_default_smd_scores_identical(tmp_path):
    # Fresh process through the CLI with one worker. Trained weights depend on TensorFlow's
    # intra-op thread count: the reference was made with 3 threads (--workers 3), and
    # cache_scores.py now pins 3 threads for any --workers. (Before, a one-worker run used
    # TensorFlow's default count and its FP32 scores differed from the reference by about 0.2 %.)
    subprocess.run([sys.executable, str(ROOT / "experiments" / "cache_scores.py"), "--machines", "machine-3-11",
                    "--seeds", "0", "--results", str(tmp_path)], check=True, capture_output=True)
    new, ref = np.load(tmp_path / "scores_blocks" / "machine-3-11_seed0.npz"), np.load(REF)
    assert len(ref.files) == 42  # labels + other_machine + (fp32 + 7 back ends) x 5 score arrays
    for k in ref.files:
        assert new[k].dtype == ref[k].dtype and new[k].shape == ref[k].shape, k
        assert new[k].tobytes() == ref[k].tobytes(), k
    extra = set(new.files) - set(ref.files)
    assert extra == {"n_params"} | {f"bytes_{b}" for b in
                                    ("int8-pc", "int8-pt", "w4a8", "ort-int8-pc", "ort-int8-pt", "espdl-s3", "espdl-p4")}
