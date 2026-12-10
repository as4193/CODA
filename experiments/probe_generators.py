"""Probe generators for E6 (experiments/e6_probe_sources.py). SMD only (data in [0, 1]).

Every generator runs on the host and returns float32 windows (n, L, F) clipped to [0, 1].
The docstring of each generator states which statistics of the private fit data it uses.
"fit" = windows the autoencoder was trained on; "src" = real in-domain windows that are
neither training nor calibration data (the 10 % "probe" split of coda.data.make_splits).

GENERATORS (name -> what leaves the host / what private information it is built from):
  ar1         per-channel mean, std                       (current baseline, AR(1) phi = 0.9)
  iid         per-channel mean, std
  unif        nothing
  ar1_acf     per-channel mean, std, lag-1 autocorrelation
  chol_ar     per-channel mean, std, lag-1 autocorrelation, channel correlation matrix
  var1        per-channel mean, std, VAR(1) matrix and innovation covariance
  ar1_sweep   per-channel mean, std (amplitude and smoothness drawn at random per window)
  var1_sweep  as var1, amplitude drawn at random per window
  match_ar1   as ar1, plus the host-score distribution of in-domain windows: the amplitude of
              each window is tuned on the host until its host score hits a target quantile
  match_var1  as var1, plus the same host-score matching
  ae_*        the deployed model's reconstruction of another pool (ae_ar1, ae_unif, ae_other)
  dec_gauss   mean and covariance of the bottleneck activations of fit windows, then the decoder
  phase       real windows with Fourier phases randomized (same phases for all channels)
  phase_ind   same, independent phases per channel
  blockshuf   real windows cut into 8-step segments, segments shuffled in time
  chanboot    every channel taken from a different real window
  mixup       convex combination of two real windows
  other       raw windows of another SMD machine (public data, no private statistics)
  other_resc  other-machine windows rescaled per channel to the target mean, std
The surrogate family (phase*, blockshuf, chanboot, mixup) is derived from raw private windows:
no real window is released, but the outputs are transformations of real ones.
"""
import numpy as np

EPS = 1e-6


def _clip(x):
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def stats(fit: np.ndarray) -> dict:
    """Second-order statistics of the fit windows (N, L, F). Pairs (t, t+1) never cross blocks."""
    mu, sd = fit.mean((0, 1)), fit.std((0, 1))
    act = sd > EPS                                      # non-constant channels
    z = ((fit[:, :, act] - mu[act]) / sd[act]).astype(np.float64)
    k = z.shape[2]
    x, y = z[:, :-1].reshape(-1, k), z[:, 1:].reshape(-1, k)
    n = len(x)
    c0 = x.T @ x / n                                    # channel correlation matrix
    rho = np.zeros(fit.shape[2])
    rho[act] = np.clip((x * y).mean(0) / np.maximum((x * x).mean(0), EPS), -0.999, 0.999)
    a = np.linalg.solve(c0 + 1e-3 * np.eye(k), x.T @ y / n).T      # ridge VAR(1): y ~ A x
    radius = np.abs(np.linalg.eigvals(a)).max()
    if radius >= 0.999:                                 # keep the process stable
        a *= 0.999 / radius
    res = y - x @ a.T
    return {"mu": mu, "sd": sd, "act": act, "rho": rho, "c0": c0, "A": a, "Sigma": res.T @ res / n}


def _psd_sqrt(c: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(c)
    return v * np.sqrt(np.clip(w, 0, None))


def ar1(fit, n, rng, phi=0.9):
    """AR(1), phi = 0.9 for every channel. Uses: per-channel mean and std.
    Same code and random stream as cache_scores.synth_windows (the cached "synth" pool)."""
    mu, sd = fit.mean((0, 1)), fit.std((0, 1))
    e = rng.normal(size=(n, fit.shape[1], fit.shape[2])).astype(np.float32)
    z = np.empty_like(e)
    z[:, 0] = e[:, 0]
    for t in range(1, fit.shape[1]):
        z[:, t] = phi * z[:, t - 1] + np.sqrt(1 - phi ** 2) * e[:, t]
    return np.clip(mu + sd * z, 0, 1).astype(np.float32)


def _ar_filter(e, phi):
    """Unit-variance AR(1) along axis 1; phi scalar, per channel (F,) or per window (n, 1)."""
    z = np.empty_like(e)
    z[:, 0] = e[:, 0]
    g = np.sqrt(1 - phi ** 2)
    for t in range(1, e.shape[1]):
        z[:, t] = phi * z[:, t - 1] + g * e[:, t]
    return z


def iid(st, n, L, rng):
    """White Gaussian noise. Uses: per-channel mean and std."""
    return _clip(st["mu"] + st["sd"] * rng.normal(size=(n, L, len(st["mu"]))))


def unif(n, L, F, rng):
    """Uniform noise on [0, 1]. Uses no statistics of the private data."""
    return rng.uniform(size=(n, L, F)).astype(np.float32)


def ar1_acf(st, n, L, rng):
    """AR(1) with one phi per channel. Uses: per-channel mean, std, lag-1 autocorrelation."""
    z = _ar_filter(rng.normal(size=(n, L, len(st["mu"]))), st["rho"])
    return _clip(st["mu"] + st["sd"] * z)


def chol_ar(st, n, L, rng):
    """Innovations correlated across channels (square root of the channel correlation matrix),
    then the per-channel AR(1) filter. Uses: mean, std, lag-1 autocorrelation, correlation matrix."""
    e = rng.normal(size=(n, L, st["c0"].shape[0])) @ _psd_sqrt(st["c0"]).T
    out = np.tile(st["mu"], (n, L, 1)).astype(np.float64)
    out[:, :, st["act"]] += st["sd"][st["act"]] * _ar_filter(e, st["rho"][st["act"]])
    return _clip(out)


def var1_dev(st, n, L, rng):
    """Deviation from the mean, (n, L, F), of a Gaussian VAR(1) z_t = A z_{t-1} + e_t fitted by
    ridge least squares on standardized fit data and started from N(0, channel correlation)."""
    k = st["c0"].shape[0]
    l0, le = _psd_sqrt(st["c0"]), _psd_sqrt(st["Sigma"])
    z = np.empty((n, L, k))
    z[:, 0] = rng.normal(size=(n, k)) @ l0.T
    for t in range(1, L):
        z[:, t] = z[:, t - 1] @ st["A"].T + rng.normal(size=(n, k)) @ le.T
    dev = np.zeros((n, L, len(st["mu"])))
    dev[:, :, st["act"]] = st["sd"][st["act"]] * z
    return dev


def var1(st, n, L, rng):
    """Gaussian VAR(1): matches cross-channel covariance and lag-1 (cross-)autocovariance.
    Uses: per-channel mean, std, VAR(1) matrix A, innovation covariance."""
    return _clip(st["mu"] + var1_dev(st, n, L, rng))


def ar1_dev(st, n, L, rng, phi=0.9):
    """Deviation from the mean of an AR(1) with the fit std in every channel."""
    return st["sd"] * _ar_filter(rng.normal(size=(n, L, len(st["mu"]))), phi)


def ar1_sweep(st, n, L, rng):
    """AR(1) with a random amplitude a ~ U(0, 2) and smoothness phi ~ U(0, 0.99) per window, so the
    pool covers easy (flat) to hard (noisy) inputs. Uses: per-channel mean and std."""
    amp = rng.uniform(0, 2, size=(n, 1, 1))
    return _clip(st["mu"] + amp * ar1_dev(st, n, L, rng, phi=rng.uniform(0, 0.99, size=(n, 1))))


def var1_sweep(st, n, L, rng):
    """var1 with a random amplitude a ~ U(0, 2) per window."""
    return _clip(st["mu"] + rng.uniform(0, 2, size=(n, 1, 1)) * var1_dev(st, n, L, rng))


def tune_amplitude(score_fn, mu, dev, targets, a_max=4.0, iters=20):
    """Score-matched synthetic windows x_i = clip(mu + a_i * dev_i): the amplitude a_i in
    [0, a_max] is found by bisection on the HOST so that the host score of x_i equals
    targets[i] (a quantile of the host scores of private normal windows). If the flat window
    (a = 0) already scores above the target, or a_max is not enough, the nearest end is used.
    Uses: whatever `dev` uses, plus the host-score distribution of in-domain windows. Only the
    synthetic windows leave the host."""
    lo, hi = np.zeros(len(dev)), np.full(len(dev), a_max)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = score_fn(_clip(mu + mid[:, None, None] * dev)) < targets
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return _clip(mu + (0.5 * (lo + hi))[:, None, None] * dev)


def phase(src, n, rng, independent=False):
    """Phase-randomized Fourier surrogates of real windows: keeps every channel's mean and
    amplitude spectrum; with shared phases (default) also the cross-spectrum between channels
    (Prichard and Theiler 1994). Derived from raw windows `src`."""
    w = src[rng.integers(len(src), size=n)].astype(np.float64)
    spec = np.fft.rfft(w, axis=1)                       # (n, L/2+1, F)
    shape = spec.shape if independent else spec.shape[:2] + (1,)
    theta = rng.uniform(0, 2 * np.pi, size=shape)
    theta[:, 0] = 0                                     # keep the mean
    if w.shape[1] % 2 == 0:
        theta[:, -1] = 0                                # Nyquist bin stays real
    return _clip(np.fft.irfft(spec * np.exp(1j * theta), n=w.shape[1], axis=1))


def blockshuf(src, n, rng, seg=8):
    """Real windows cut into `seg`-step segments that are shuffled in time (all channels together).
    Keeps the value distribution and short-range structure. Derived from raw windows."""
    w = src[rng.integers(len(src), size=n)]
    L = w.shape[1]
    parts = w.reshape(n, L // seg, seg, -1)
    order = np.argsort(rng.random((n, L // seg)), axis=1)
    return np.ascontiguousarray(np.take_along_axis(parts, order[:, :, None, None], axis=1).reshape(w.shape))


def chanboot(src, n, rng):
    """Channel-wise independent bootstrap: channel c of each output window comes from its own
    randomly chosen real window. Keeps per-channel temporal shape, breaks channel dependence."""
    F = src.shape[2]
    idx = rng.integers(len(src), size=(n, F))
    return np.ascontiguousarray(src[idx, :, np.arange(F)].transpose(0, 2, 1))  # (n, F, L) -> (n, L, F)


def mixup(src, n, rng):
    """Convex combination lam * a + (1 - lam) * b of two real windows, lam ~ U(0, 1)."""
    lam = rng.uniform(size=(n, 1, 1)).astype(np.float32)
    a, b = src[rng.integers(len(src), size=n)], src[rng.integers(len(src), size=n)]
    return _clip(lam * a + (1 - lam) * b)


def rescale(other, other_all, st):
    """Other-machine windows mapped per channel to the target mean and std:
    x' = (x - mu_o) / sd_o * sd_t + mu_t (channels constant on the other machine get mu_t).
    Uses: per-channel mean and std of the target fit data; mu_o, sd_o are public."""
    mu_o, sd_o = other_all.mean((0, 1)), other_all.std((0, 1))
    z = np.where(sd_o > EPS, (other - mu_o) / np.maximum(sd_o, EPS), 0.0)
    return _clip(st["mu"] + st["sd"] * z)


def decoder_parts(model):
    """(encoder up to the bottleneck, decoder from the bottleneck) sharing the trained layers."""
    import tensorflow as tf
    enc = tf.keras.Model(model.input, model.layers[3].output)
    z_in = tf.keras.layers.Input(enc.output_shape[1:])
    h = z_in
    for layer in model.layers[4:]:
        h = layer(h)
    return enc, tf.keras.Model(z_in, h)


def dec_gauss(model, fit, n, rng, n_fit=5000):
    """Decoder sampling: fit one Gaussian (mean, full covariance) to the flattened bottleneck
    activations of up to `n_fit` fit windows, sample, clamp at 0 (the bottleneck follows a ReLU)
    and decode. Uses: mean and covariance of the bottleneck activations (and the model)."""
    enc, dec = decoder_parts(model)
    sub = fit[rng.choice(len(fit), min(n_fit, len(fit)), replace=False)]
    h = enc.predict(sub, batch_size=1024, verbose=0).astype(np.float64)
    flat = h.reshape(len(h), -1)
    m = flat.mean(0)
    cov = np.cov(flat - m, rowvar=False)
    samp = np.maximum(m + rng.normal(size=(n, flat.shape[1])) @ _psd_sqrt(cov).T, 0)
    return _clip(dec.predict(samp.reshape((n,) + h.shape[1:]).astype(np.float32), batch_size=1024, verbose=0))
