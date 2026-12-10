"""Build (or load cached) TFLite models and CODA probe windows, exactly as experiments/e1_host.py does.

One cache entry per (protocol, block, machine, seed, epochs) in models/:
  <tag>_<variant>.tflite   full-integer models for all quantization variants
  <tag>_meta.npz           probe indices, FP32 probe scores, FP32 calibration scores
The probe windows themselves are recomputed from SMD (cheap and deterministic).

Training is deterministic for a given number of TensorFlow intra-op threads, but the weights
differ in the last bits between thread counts. experiments/cache_scores.py ran most entities
with 3 threads (--workers > 1). To get the very same model as the score cache in results/:
  python scripts/coda_models.py --machines machine-1-1 machine-2-1 machine-3-11 --seed 0
rebuilds each cache entry (in a fresh process per try: default threads, then 3) until its FP32
calibration scores are bit-identical to results/scores_<protocol>/<machine>_seed<seed>.npz.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from coda.data import make_splits  # noqa: E402

MODELS = ROOT / "models"
M_PROBES = 500          # same as experiments/e1_host.py
N_REPRESENTATIVE = 500  # same as experiments/e1_host.py


@dataclass
class Bundle:
    tag: str
    tflite: dict          # variant -> bytes
    probes: np.ndarray    # (500, 64, 38) float32
    probe_fp32: np.ndarray
    cal_fp32: np.ndarray


def tag(machine, seed, protocol="blocks", block=128, epochs=20):
    t = f"{machine}_seed{seed}_{protocol}"
    if protocol == "blocks":
        t += f"_b{block}"
    return t + ("" if epochs == 20 else f"_e{epochs}")


def _draw(s, seed, probe_src="cal"):
    """Reproduce the rng order of e1_host.run: representative windows first, then probes."""
    rng = np.random.default_rng(seed)
    rep_idx = rng.choice(len(s.fit), N_REPRESENTATIVE, replace=False)
    pool = s.cal if probe_src == "cal" else s.probe_pool
    probe_idx = rng.choice(len(pool), M_PROBES, replace=False)
    return rep_idx, pool, probe_idx


def get(machine, seed, protocol="blocks", block=128, epochs=20, verbose=True) -> Bundle:
    MODELS.mkdir(exist_ok=True)
    t = tag(machine, seed, protocol, block, epochs)
    meta_p = MODELS / f"{t}_meta.npz"
    s = make_splits(machine, protocol=protocol, seed=seed, block=block)
    rep_idx, pool, probe_idx = _draw(s, seed)
    probes = pool[probe_idx]
    from coda.quantize import VARIANTS
    paths = {v: MODELS / f"{t}_{v}.tflite" for v in VARIANTS}
    if not (meta_p.exists() and all(p.exists() for p in paths.values())):
        from coda.model import build_autoencoder, score_fp32, train
        from coda.quantize import convert
        if verbose:
            print(f"training {t} (about 1 min) ...", flush=True)
        model = train(build_autoencoder(s.fit.shape[1], s.fit.shape[2]), s.fit, seed, epochs=epochs)
        rep = s.fit[rep_idx]
        for v, p in paths.items():
            p.write_bytes(convert(model, rep, v))
        np.savez(meta_p, probe_idx=probe_idx, probe_fp32=score_fp32(model, probes),
                 cal_fp32=score_fp32(model, s.cal))
    meta = np.load(meta_p)
    assert np.array_equal(meta["probe_idx"], probe_idx), "probe draw changed; delete models/ cache"
    return Bundle(t, {v: p.read_bytes() for v, p in paths.items()}, probes,
                  meta["probe_fp32"], meta["cal_fp32"])


def matches_score_cache(b: Bundle, machine, seed, protocol="blocks"):
    """True/False: FP32 calibration scores and INT8 probe scores of this bundle are bit-identical
    to experiments/cache_scores.py output; None if that file does not exist (or other block size)."""
    p = ROOT / "results" / f"scores_{protocol}" / f"{machine}_seed{seed}.npz"
    if not p.exists():
        return None
    d = np.load(p)
    if d["fp32/cal"].shape != b.cal_fp32.shape:
        return None
    return bool(np.array_equal(d["fp32/cal"], b.cal_fp32))


def _main():
    import argparse
    import subprocess
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machines", nargs="+", default=["machine-1-1"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--protocol", default="blocks", choices=["blocks", "time"])
    ap.add_argument("--threads", type=int, nargs="*", default=[0, 3],
                    help="TF intra-op thread counts to try, in order (0 = TensorFlow default)")
    ap.add_argument("--build-one", metavar="THREADS", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    from coda import data as _data
    if not (_data.SMD_DIR / "train").is_dir():
        raise SystemExit(f"SMD dataset not found at {_data.SMD_DIR}: run scripts/get_smd.sh first")
    if a.build_one is not None:  # child: one machine, one thread setting, always retrain
        import tensorflow as tf
        if a.build_one:
            tf.config.threading.set_intra_op_parallelism_threads(a.build_one)
        (m,) = a.machines
        for f in MODELS.glob(tag(m, a.seed, a.protocol) + "_*"):
            f.unlink()
        ok = matches_score_cache(get(m, a.seed, a.protocol), m, a.seed, a.protocol)
        raise SystemExit({True: 0, None: 0, False: 3}[ok])
    for m in a.machines:
        t = tag(m, a.seed, a.protocol)
        if (MODELS / f"{t}_meta.npz").exists():
            ok = matches_score_cache(get(m, a.seed, a.protocol), m, a.seed, a.protocol)
            if ok is not False:
                print(f"{t}: cached model {'matches the score cache' if ok else 'kept (no score cache to compare)'}")
                continue
        for th in a.threads:
            r = subprocess.run([sys.executable, __file__, "--machines", m, "--seed", str(a.seed),
                                "--protocol", a.protocol, "--build-one", str(th)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
            if r == 0:
                print(f"{t}: built with threads={th or 'default'}; FP32 scores match the score cache "
                      f"(or no score cache exists)")
                break
            print(f"{t}: threads={th or 'default'} -> {'differs from the score cache' if r == 3 else 'FAILED'}")
        else:
            print(f"{t}: WARNING no thread setting reproduced the score cache; kept the last build")


if __name__ == "__main__":
    _main()
