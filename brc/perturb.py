"""Test perturbations of EV-UAV streams (346 x 260). Every function takes the events (ev_loc, evs_norm) of test stream f
(test_XXX.npz) and returns the perturbed (ev_loc, evs_norm) and a mask of the injected (or kept) events.
Injected events are labelled background, their columns in evs_norm are x / 352, y / 288, t / 8192, polarity
(positive if u < 0.5), 0, 0, and the stream is sorted stably by time afterwards.

Seen during training (as noise injection and thinning):
  noise(lam)   Poisson(lam x 346 x 260 x duration) events, uniform in x, y, and t (random seed int(1000 lam) + stream);
  thin(kappa)  every event is kept with probability kappa (seed 7000 + round(100 kappa) + stream).
Replay speed:
  speed(p)     for p < 1 the first 8000 p ms are kept; t' = floor(t / p).
Held-out types (never used in training):
  hot     100 random pixels (without replacement), each firing as a 50-Hz Poisson process;
  ramp    Poisson(1 x 346 x 260 x duration) events, x weighted by (x + 0.5) (rate from about 0 to about 2), y, t uniform;
  burst   base noise of 0.25 over the whole stream plus 2 uniform bursts of 500 ms at 4 events per pixel per second;
  patch   uniform noise of 1 event per pixel per second in one random quadrant (173 x 130 px) of the sensor.
Random seeds of the held-out types: 31, 32, 33, 34 x 10^6 + stream number."""
import numpy as np

W, H = 346, 260


def noise(loc0, evs0, f, lam, phi=0.5):
    rng = np.random.default_rng(int(lam * 1000) + int(f[5:8]))
    t_lo, t_hi = loc0[:, 2].min(), loc0[:, 2].max()
    n = rng.poisson(lam * W * H * (t_hi - t_lo) / 1000.0)
    nl = np.c_[rng.integers(0, W, n), rng.integers(0, H, n), rng.integers(int(t_lo), int(t_hi) + 1, n)]
    u = rng.random(n)
    npol = (u < phi).astype(np.float64)
    nn = np.c_[nl[:, 0] / 352.0, nl[:, 1] / 288.0, nl[:, 2] / 8192.0, npol, np.zeros(n), np.zeros(n)].astype(evs0.dtype)
    loc = np.concatenate([loc0, nl.astype(loc0.dtype)]); evs = np.concatenate([evs0, nn])
    inj = np.r_[np.zeros(len(loc0), bool), np.ones(n, bool)]
    o = np.argsort(loc[:, 2], kind="stable")
    return loc[o], evs[o], inj[o]


def thin(loc0, evs0, f, kappa):
    rng = np.random.default_rng(7000 + int(round(100 * kappa)) + int(f[5:8]))
    keep = rng.random(len(loc0)) < kappa
    return loc0[keep], evs0[keep], keep


def speed(loc0, evs0, p):
    keep = loc0[:, 2] < 8000 * p if p < 1 else np.ones(len(loc0), bool)
    loc = np.asarray(loc0, np.int64)[keep].copy(); evs = np.asarray(evs0, np.float32)[keep].copy()
    loc[:, 2] = np.floor(loc[:, 2] / p).astype(np.int64); evs[:, 2] = evs[:, 2] / np.float32(p)
    return loc, evs, keep


def _merge(loc0, evs0, nl, rng, phi=0.5):
    n = len(nl); npol = (rng.random(n) < phi).astype(np.float64)
    nn_ = np.c_[nl[:, 0] / 352.0, nl[:, 1] / 288.0, nl[:, 2] / 8192.0, npol, np.zeros(n), np.zeros(n)].astype(evs0.dtype)
    loc = np.concatenate([loc0, nl.astype(loc0.dtype)]); evs = np.concatenate([evs0, nn_])
    inj = np.r_[np.zeros(len(loc0), bool), np.ones(n, bool)]
    o = np.argsort(loc[:, 2], kind="stable")
    return loc[o], evs[o], inj[o]


def _span(loc0):
    return int(loc0[:, 2].min()), int(loc0[:, 2].max())


def hot(loc0, evs0, f, n_hot=100, rate=50.0):
    rng = np.random.default_rng(31_000_000 + int(f[5:8])); t_lo, t_hi = _span(loc0)
    pix = rng.choice(W * H, n_hot, replace=False); cnt = rng.poisson(rate * (t_hi - t_lo) / 1000.0, n_hot)
    p = np.repeat(pix, cnt); n = len(p)
    nl = np.c_[p % W, p // W, rng.integers(t_lo, t_hi + 1, n)]
    return _merge(loc0, evs0, nl, rng)


def ramp(loc0, evs0, f, lam=1.0):
    rng = np.random.default_rng(32_000_000 + int(f[5:8])); t_lo, t_hi = _span(loc0)
    n = rng.poisson(lam * W * H * (t_hi - t_lo) / 1000.0)
    px = np.arange(W) + 0.5
    nl = np.c_[rng.choice(W, n, p=px / px.sum()), rng.integers(0, H, n), rng.integers(t_lo, t_hi + 1, n)]
    return _merge(loc0, evs0, nl, rng)


def burst(loc0, evs0, f, base=0.25, peak=4.0, nb=2, blen=500):
    rng = np.random.default_rng(33_000_000 + int(f[5:8])); t_lo, t_hi = _span(loc0)
    n0 = rng.poisson(base * W * H * (t_hi - t_lo) / 1000.0)
    parts = [np.c_[rng.integers(0, W, n0), rng.integers(0, H, n0), rng.integers(t_lo, t_hi + 1, n0)]]
    for _ in range(nb):
        s = int(rng.integers(t_lo, t_hi - blen + 2)); k = rng.poisson(peak * W * H * blen / 1000.0)
        parts.append(np.c_[rng.integers(0, W, k), rng.integers(0, H, k), rng.integers(s, s + blen, k)])
    return _merge(loc0, evs0, np.concatenate(parts), rng)


def patch(loc0, evs0, f, lam=1.0):
    rng = np.random.default_rng(34_000_000 + int(f[5:8])); t_lo, t_hi = _span(loc0)
    q = int(rng.integers(0, 4)); w, h = W // 2, H // 2; x0, y0 = (q % 2) * w, (q // 2) * h
    n = rng.poisson(lam * w * h * (t_hi - t_lo) / 1000.0)
    nl = np.c_[rng.integers(x0, x0 + w, n), rng.integers(y0, y0 + h, n), rng.integers(t_lo, t_hi + 1, n)]
    return _merge(loc0, evs0, nl, rng)


HELDOUT = {"hot": hot, "ramp": ramp, "burst": burst, "patch": patch}
