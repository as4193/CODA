import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coda import conformal as cf  # noqa: E402

spec = importlib.util.spec_from_file_location("e5_online", ROOT / "experiments" / "e5_online.py")
e5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e5)


def test_sliding_quantile_matches_brute_force_and_is_causal():
    rng = np.random.default_rng(0)
    s = rng.lognormal(size=700).astype(np.float32)
    W, n_min = 150, 100
    sq, aci = e5.stream_window(s, W, alphas=(0.05, 0.1), gammas=(0.01,), n_min=n_min)
    for alpha in (0.05, 0.1):
        assert np.all(np.isnan(sq[alpha][:n_min])) and not np.isnan(sq[alpha][n_min:]).any()
        for t in range(n_min, len(s)):
            assert sq[alpha][t] == cf.conformal_quantile(s[max(0, t - W):t], 1 - alpha)
    s2 = s.copy()
    s2[400:] = 100.0  # changing the future must not change earlier thresholds (window 400 included)
    sq2, aci2 = e5.stream_window(s2, W, alphas=(0.05, 0.1), gammas=(0.01,), n_min=n_min)
    assert np.array_equal(sq[0.05][n_min:401], sq2[0.05][n_min:401])
    assert np.array_equal(aci[(0.05, 0.01)][n_min:401], aci2[(0.05, 0.01)][n_min:401])


def test_aci_starts_at_inherited_threshold_and_controls_alarm_rate():
    """Label-free ACI: long-run ALARM rate -> alpha even when the stream is far from calibration."""
    rng = np.random.default_rng(1)
    cal = rng.normal(size=2000)
    s = np.r_[rng.normal(size=5000), rng.normal(2.0, 1.0, size=5000), rng.normal(size=5000)]
    for alpha in (0.01, 0.05, 0.1):
        tau = cf.threshold(cal, alpha)
        assert np.mean(s > tau) > 2 * alpha  # the fixed threshold is broken by the shift
        for g in (0.001, 0.005, 0.02):
            thr = e5.stream_aci_fixed(s, cal, alpha, g)
            assert thr[0] == tau
            assert e5.stream_aci_fixed(s, cal, alpha, g, offset=0.5)[0] == tau + 0.5
            # Gibbs & Candes (2021), Prop. 4.1 with err_t = alarm_t
            assert abs(np.mean(s > thr) - alpha) <= (max(alpha, 1 - alpha) + g) / (len(s) * g) + 1e-12


def test_device_window_aci_and_tracker_alarm_rate():
    rng = np.random.default_rng(2)
    s = np.exp(np.r_[rng.normal(size=6000), rng.normal(1.5, 1.0, size=6000)])
    alpha, g, n_min = 0.05, 0.005, 100
    _, aci = e5.stream_window(s, 500, alphas=(alpha,), gammas=(g,), n_min=n_min)
    thr = aci[(alpha, g)][n_min:]
    n = len(thr)
    assert abs(np.mean(s[n_min:] > thr) - alpha) <= (max(alpha, 1 - alpha) + g) / (n * g) + 1e-12
    tr = e5.stream_tracker(s, 1.0, alpha, 0.02)
    # telescoping the update: mean alarm - alpha = (log thr_T - log thr_0) / (gamma * T)
    drift = np.log(tr[-1] / tr[0]) / (0.02 * (len(s) - 1))
    assert tr[0] == 1.0 and abs(np.mean(s[:-1] > tr[:-1]) - alpha - drift) < 1e-9 and abs(drift) < 0.02


def test_adaptive_threshold_rises_during_a_long_anomaly():
    """The failure mode: an alarm-rate-targeting threshold absorbs a long anomaly."""
    rng = np.random.default_rng(3)
    s = rng.lognormal(size=6000)
    lab = np.zeros(6000, dtype=np.int8)
    s[3000:4500] *= 50.0
    lab[3000:4500] = 1
    st = e5.Stream(lab)
    fixed = st.metrics(s, cf.threshold(s[:2000], 0.05))
    sq, _ = e5.stream_window(s, 500, alphas=(0.05,), gammas=(0.005,))
    online = st.metrics(s, e5.warm(sq[0.05], cf.threshold(s[:2000], 0.05)))
    assert fixed["recall_win"] > 0.95 and fixed["thr_rise"] == 1.0
    assert online["recall_win"] < 0.5 and online["thr_rise"] > 10
    # the onset is caught (the buffer needs alpha * W = 25 anomalous scores to move), the rest is not
    assert online["recall_evt"] == 1.0 and online["rec_p0"] > 0.5 and online["rec_p2"] < 0.2
    assert np.mean(s[3000:3020] > sq[0.05][3000:3020]) >= 0.9


def test_stream_metrics():
    lab = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 0])
    s = np.array([0, 2, 0, 2, 0, 0, 0, 0, 0, 2.0])
    st = e5.Stream(lab)
    m = st.metrics(s, 1.0)
    assert list(st.starts) == [2, 7] and list(st.ends) == [5, 9]
    assert m["far"] == 2 / 5 and m["alarm_rate"] == 0.3 and m["recall_win"] == 1 / 5
    assert m["recall_evt"] == 0.5 and m["frac_inf"] == 0.0
    lab2 = np.array([0, 1, 1, 0, 0, 0, 0, 0, 1, 1])  # a segment that ends at the last window
    assert e5.Stream(lab2).metrics(np.r_[np.zeros(9), 2.0], 1.0)["recall_evt"] == 0.5
    assert e5.Stream(lab2).metrics(s, np.inf)["frac_inf"] == 1.0
