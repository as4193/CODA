"""Train once per (entity, seed) and cache FP32 and quantized scores for offline analysis.

Entities are SMD machines (--dataset smd) or NASA channels (--dataset smap / msl, see coda.data).
Saves results/scores_<protocol>/<machine>_seed<seed>.npz for SMD (unchanged path) and
results/scores_<dataset>_<protocol>/<channel>_seed<seed>.npz for SMAP/MSL, with, for each split and each
TFLite variant (coda.quantize) and other-toolchain runtime (coda.runtimes),
the per-window anomaly scores. Probe pools of three kinds are scored as well:
  cal    host calibration windows (in-domain normal data)
  other  windows from a different entity of the same dataset (next SMD machine / next
         usable NASA channel; unlabeled, out-of-domain for this model)
  synth  synthetic AR(1) signals matched to per-channel mean/std of the fit data, clipped to
         [0, 1] for SMD and to the per-feature fit range for NASA
NASA channels are short, so pools are capped at what exists (fewer than 500 representative
windows / 2000 "other" windows; "other" uses stride 1 instead of 8).

Options for the ablations (each non-default value adds a suffix to the output folder, in this
order; the defaults reproduce the paths and scores above):
  --score telemetry   SMAP/MSL only: error over the telemetry channel (column 0)      _tel
  --model dense|lstm|gru   detector (coda.model.build_model); lstm/gru: TFLite only   _<model>
  --window L          window length; block length = max(128, 2 L)                     _w<L>
  --width W           layer width of the model (conv bottleneck = W / 4)              _width<W>
Each file also stores n_params and bytes_<back end> (deployed model size).

--extra-variants w4a8-mse,w4a8-qat (coda.quantize.W4_VARIANTS): stronger 4-bit models. Writes to
<folder>_w4better (e.g. results/scores_blocks_w4better) with fp32, int8-pc and w4a8 (reference,
same arrays as the default cache) plus the given variants, TFLite back end only (no other
runtimes). Host (fp32) scores and hence tau come from the original FP32 model in every case;
w4a8-qat fine-tunes a copy on the fit data only to produce the device model.
Results go to results/ of this checkout, or to $CODA_RESULTS / --results if given.
TensorFlow always runs with 3 intra-op threads here: training is bit-reproducible only for a
fixed thread count (before, one-worker runs used TensorFlow's default count).

Usage: python experiments/cache_scores.py [--dataset smd|smap|msl] [--machines ...] [--seeds ...]
       [--worker i --workers n]   (--machines takes SMD names or channel ids, e.g. A-1)
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from coda.data import BLOCK, entities, load_entity, make_splits, split_entity, windows  # noqa: E402
from coda.model import MODELS, SCORE_CHANNELS, build_model, score_fp32, train  # noqa: E402
from coda.quantize import VARIANTS, W4_VARIANTS, convert, score_int8  # noqa: E402
from coda.runtimes import build as build_runtime, runtimes_for  # noqa: E402

N_REPRESENTATIVE = 500
N_POOL = 2000
RESULTS = Path(os.environ.get("CODA_RESULTS") or ROOT / "results")
REFERENCE_VARIANTS = ("int8-pc", "w4a8")  # kept next to --extra-variants for comparison
TF_THREADS = 3  # trained weights are bit-reproducible only for a fixed intra-op thread count


def fix_threads():
    """Pin TensorFlow to TF_THREADS intra-op threads, whatever --workers is.

    Must run before the first TensorFlow op; TensorFlow raises RuntimeError if it is too late.
    """
    import tensorflow as tf
    if tf.config.threading.get_intra_op_parallelism_threads() != TF_THREADS:
        tf.config.threading.set_intra_op_parallelism_threads(TF_THREADS)


def synth_windows(fit: np.ndarray, n: int, rng, phi: float = 0.9, lo=0, hi=1) -> np.ndarray:
    mu, sd = fit.mean((0, 1)), fit.std((0, 1))
    e = rng.normal(size=(n, fit.shape[1], fit.shape[2])).astype(np.float32)
    z = np.empty_like(e)
    z[:, 0] = e[:, 0]
    for t in range(1, fit.shape[1]):
        z[:, t] = phi * z[:, t - 1] + np.sqrt(1 - phi ** 2) * e[:, t]
    return np.clip(mu + sd * z, lo, hi).astype(np.float32)


def block_for(window: int) -> int:
    """Block length of the blocks protocol: 128 steps, or 2 windows if that is longer."""
    return max(BLOCK, 2 * window)


def folder(dataset: str, protocol: str, score: str = "all", model: str = "conv", window: int = 64,
           width: int = 32, extra: bool = False) -> str:
    """Output folder name; all defaults give the original scores_<protocol> / scores_<dataset>_<protocol>."""
    tag = protocol if dataset == "smd" else f"{dataset}_{protocol}"
    tag += "_tel" if score == "telemetry" else ""
    tag += "" if model == "conv" else f"_{model}"
    tag += "" if window == 64 else f"_w{window}"
    tag += "" if width == 32 else f"_width{width}"
    tag += "_w4better" if extra else ""
    return f"scores_{tag}"


def run(machine: str, seed: int, out: Path, protocol: str, score: str = "all", model_kind: str = "conv",
        window: int = 64, width: int = 32, extra_variants=()):
    """`machine`: an entity as in coda.data (SMD machine name or "smap/A-1")."""
    fix_threads()
    t0 = time.time()
    ds, name = split_entity(machine)
    if score == "telemetry" and ds == "smd":
        raise ValueError("--score telemetry is for smap/msl (SMD has no telemetry channel)")
    ch, block = SCORE_CHANNELS[score], block_for(window)
    rng = np.random.default_rng(seed)
    s = make_splits(machine, protocol=protocol, seed=seed, length=window, block=block)
    model = train(build_model(model_kind, s.fit.shape[1], s.fit.shape[2], width), s.fit, seed)
    rep = s.fit[rng.choice(len(s.fit), min(N_REPRESENTATIVE, len(s.fit)), replace=False)]
    ms = entities(ds, protocol, window, block)
    other_m = ms[(ms.index(machine) + 1) % len(ms)]
    other = windows(load_entity(other_m)[0], s.fit.shape[1], 8 if ds == "smd" else 1)
    lo, hi = (0, 1) if ds == "smd" else (s.fit.min((0, 1)), s.fit.max((0, 1)))
    pools = {"other": other[rng.choice(len(other), min(N_POOL, len(other)), replace=False)],
             "synth": synth_windows(s.fit, N_POOL, rng, lo=lo, hi=hi)}
    data = {"cal": s.cal, "test_normal": s.test_normal, "test_all": s.test_all, **pools}
    arrs = {"test_win_labels": s.test_win_labels, "n_params": model.count_params()}
    for k, x in data.items():
        arrs[f"fp32/{k}"] = score_fp32(model, x, channels=ch)
    variants = REFERENCE_VARIANTS + tuple(extra_variants) if extra_variants else VARIANTS
    for v in variants:
        tfl = convert(model, rep, v, fit=s.fit, seed=seed)
        arrs[f"bytes_{v}"] = len(tfl)
        for k, x in data.items():
            arrs[f"{v}/{k}"] = score_int8(tfl, x, channels=ch)
    for rt in () if extra_variants else runtimes_for(model_kind):
        scorer = build_runtime(rt, model, rep, channels=ch)
        arrs[f"bytes_{rt}"] = scorer.model_bytes
        for k, x in data.items():
            arrs[f"{rt}/{k}"] = scorer(x)
    tmp = out / f".{name}_seed{seed}.tmp.npz"  # write then rename: a killed run leaves no partial file
    np.savez_compressed(tmp, other_machine=other_m, **arrs)
    tmp.replace(out / f"{name}_seed{seed}.npz")
    print(f"{machine} seed{seed} done ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["smd", "smap", "msl"], default="smd")
    ap.add_argument("--machines", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--protocol", choices=["blocks", "time"], default="blocks")
    ap.add_argument("--score", choices=sorted(SCORE_CHANNELS), default="all")
    ap.add_argument("--model", choices=MODELS, default="conv")
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--extra-variants", default="",
                    help=f"comma-separated subset of {','.join(W4_VARIANTS)}; output folder gets _w4better")
    ap.add_argument("--results", type=Path, default=RESULTS, help="results folder (default: $CODA_RESULTS or results/)")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if args.score == "telemetry" and args.dataset == "smd":
        ap.error("--score telemetry is for smap/msl (SMD has no telemetry channel)")
    extra = tuple(v for v in args.extra_variants.split(",") if v)
    for v in extra:
        if v not in W4_VARIANTS:
            ap.error(f"--extra-variants: {v} not in {W4_VARIANTS}")
    fix_threads()  # always, also with one worker: the thread count changes the trained weights
    out = args.results / folder(args.dataset, args.protocol, args.score, args.model, args.window, args.width,
                                bool(extra))
    out.mkdir(parents=True, exist_ok=True)
    pre = "" if args.dataset == "smd" else f"{args.dataset}/"
    logging.basicConfig(format="%(message)s")
    logging.getLogger("coda.data").setLevel(logging.INFO)  # log skipped NASA channels
    usable = entities(args.dataset, args.protocol, args.window, block_for(args.window))
    print(f"{len(usable)} usable {args.dataset} entities ({args.protocol} protocol)", flush=True)
    ents = [pre + m for m in args.machines] if args.machines else usable
    for e in ents:
        if e not in usable:
            raise SystemExit(f"{e}: not a usable {args.dataset} entity for protocol {args.protocol}")
    jobs = [(m, s) for m in ents for s in args.seeds]
    for m, seed in jobs[args.worker::args.workers]:
        if not (out / f"{split_entity(m)[1]}_seed{seed}.npz").exists():
            run(m, seed, out, args.protocol, args.score, args.model, args.window, args.width, extra)


if __name__ == "__main__":
    main()
