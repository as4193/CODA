"""Export the ESP-DL model (.espdl) for one SMD machine and keep esp-ppq's simulator scores.

Trains the same Keras model as scripts/coda_models.py / experiments/cache_scores.py (checked: its FP32
calibration scores must be bit-identical to models/<tag>_meta.npz), quantizes it with esp-ppq for the
ESP32-S3 exactly as src/coda/runtimes.py espdl() does, and writes into models/:
  <tag>_espdl-s3.espdl        the model file that ESP-DL loads on the chip
  <tag>_espdl-s3_meta.npz     simulator scores of the 500 probe windows, run as one batch (sim_probe, the
                              way the score cache was made) and one window at a time (sim_probe_b1, the
                              way the chip runs), the simulator's int8 outputs for both, and whether
                              sim_probe equals results/scores_<protocol>/ ("espdl-s3/cal")
Usage: export_espdl.py --machine machine-1-1 --seed 0 [--threads 3]
Exit code 3 if the retrained model is not the cached one (try the other --threads value).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

ap = argparse.ArgumentParser()
ap.add_argument("--machine", default="machine-1-1")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=0, help="TF intra-op threads (0 = default)")
a = ap.parse_args()

import tensorflow as tf  # noqa: E402

if a.threads:
    tf.config.threading.set_intra_op_parallelism_threads(a.threads)
import coda_models  # noqa: E402
from coda.data import make_splits  # noqa: E402
from coda.model import build_autoencoder, score_fp32, train  # noqa: E402
from coda.runtimes import espdl  # noqa: E402

bnd = coda_models.get(a.machine, a.seed)  # cached TFLite models + FP32 scores (same probes)
s = make_splits(a.machine, protocol="blocks", seed=a.seed, block=128)
rep_idx, pool, probe_idx = coda_models._draw(s, a.seed)
model = train(build_autoencoder(s.fit.shape[1], s.fit.shape[2]), s.fit, a.seed)
if not np.array_equal(score_fp32(model, s.cal), bnd.cal_fp32):
    print(f"{bnd.tag}: retrained model differs from models/ cache with threads={a.threads or 'default'}")
    raise SystemExit(3)

out = coda_models.MODELS / "_espdl_export" / bnd.tag
scorer = espdl(model, s.fit[rep_idx], target="esp32s3", export_dir=str(out))
blob = (out / "model_esp32s3.espdl").read_bytes()
(coda_models.MODELS / f"{bnd.tag}_espdl-s3.espdl").write_bytes(blob)
sim = scorer(bnd.probes)  # as experiments/cache_scores.py does: all windows in one simulator batch
cache = ROOT / "results" / "scores_blocks" / f"{a.machine}_seed{a.seed}.npz"
same = bool(np.array_equal(np.load(cache)["espdl-s3/cal"][probe_idx], sim)) if cache.exists() else None
# The chip sees one window at a time (the .espdl graph has batch size 1), so also run the simulator
# one window at a time and keep its int8 output (output scale is a power of two, zero point 0).
from coda.model import score_from_recon  # noqa: E402
recon_batch = scorer.recon(bnd.probes)
recon_b1 = np.concatenate([scorer.recon(bnd.probes[i:i + 1]) for i in range(len(bnd.probes))])
lsb = np.abs(recon_b1[recon_b1 != 0]).min()  # one output step (2^exponent)
q_b1, q_batch = np.round(recon_b1 / lsb), np.round(recon_batch / lsb)
assert np.array_equal(q_b1 * lsb, recon_b1) and np.abs(q_b1).max() <= 128
sim_b1 = score_from_recon(bnd.probes, recon_b1)
np.savez_compressed(coda_models.MODELS / f"{bnd.tag}_espdl-s3_meta.npz", sim_probe=sim, sim_probe_b1=sim_b1,
                    sim_q_b1=q_b1.astype(np.int8), sim_q_batch=q_batch.astype(np.int8), out_lsb=lsb,
                    sim_matches_score_cache=np.array(same))
print(f"{bnd.tag}: wrote {len(blob)} B .espdl; simulator probe scores equal the score cache: {same}; "
      f"mean simulator shift vs FP32 {float((sim - bnd.probe_fp32).mean()):.3g}; simulator batch-of-500 vs "
      f"one-window-at-a-time: {int(np.count_nonzero(q_b1 != q_batch))} of {q_b1.size} int8 outputs differ, "
      f"{int(np.sum(sim != sim_b1))} of {len(sim)} scores differ")
