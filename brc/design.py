"""Feature designs on the EV-UAV pipeline (numpy).

design(sh, rn, hh, fset) builds the feature matrix from the first-stage counts sh (brc.event_counts, plus "lam"), the
second-stage seed counts rn (brc.seed_votes, plus "isd": the event is a seed), and the matched-velocity counts hh
(brc.grid_votes). Feature groups:
  Hcal   saliency of the matched-velocity seed count against the local seed density (sig), for the s, m, l scales;
  Sstat  stationary seed counts and their fractions of the event counts of the same boxes;
  Es     event counts, their saliencies relative to the stream-level rate lam, and z_mov; Em the moving tubes;
  inst   seeds and events in the boxes of +-25 ms and +-50 ms.
fset "eonly" (counts only, no seed statistics) is the seeder of V2; fset "c" is the judge of V2. BRC (brc.features)
reuses the seed-dependent columns of "c" and replaces the rate-dependent ones with saliencies relative to the local rate."""
import numpy as np
from scipy.special import gammainc

# expected count of each box or tube at unit rate (1 event per pixel per second) = pixels x seconds
MU = {"Es": 9 * 0.301, "El": 25 * 1.001, "Eg": 25 * 0.051, "nP": 81 * 1.001, "nS": 81 * 0.301, "Eb": 289 * 0.301}
FSETS = {"c": {"Hcal", "Sstat", "Em", "Es", "inst"}, "eonly": {"Em", "Es"}}
HWIN = {"s": (9, 17 * 17), "m": (25, 21 * 21), "l": (25, 41 * 41)}   # cross-section pixels of the tube and number of velocities per scale
NPX_WIDE = 25 * 25                                                  # pixels of the stationary box of half-width 12 px


def slog(z):
    return np.sign(z) * np.log1p(np.abs(z))


def sig(k, mu, K):
    """-log10 of the chance that the best of K velocities reaches k seeds when the local seeds are Poisson with mean mu
    per tube: P(max >= k) <= K * P(Poisson(mu) >= k). Clipped to [0, 30]."""
    k = np.asarray(k, np.float64); mu = np.asarray(mu, np.float64)
    p = np.where(k >= 1, gammainc(np.maximum(k, 1.0), mu), 1.0)
    return np.clip(-np.log10(np.maximum(np.minimum(1.0, K * p), 1e-30)), 0.0, 30.0).astype(np.float32)


def design(sh, rn, hh=None, fset="c"):
    L = np.log1p; lam = sh["lam"]; c = {}; G = FSETS[fset]
    if "Hraw" in G:
        for w in ("s", "m", "l"):
            for k in ("max", "c0", "r1", "r3"):
                c[f"H{w}_{k}"] = L(hh[f"{w}_{k}"])
            c[f"H{w}_mov"] = L(hh[f"{w}_max"]) - L(hh[f"{w}_c0"])
            c[f"H{w}_ctr"] = hh[f"{w}_r1"] / (hh[f"{w}_r3"] + 1)
            c[f"H{w}_spd"] = np.hypot(hh[f"{w}_vx"], hh[f"{w}_vy"])
    if "Hcal" in G:
        for w, (npx, K) in HWIN.items():
            mu = (hh[f"{w}_nw"].astype(np.float64) + 1.0) * npx / NPX_WIDE
            c[f"C{w}_max"] = sig(hh[f"{w}_max"], mu, K); c[f"C{w}_c0"] = sig(hh[f"{w}_c0"], mu, 1)
            c[f"C{w}_nw"] = L(hh[f"{w}_nw"])
    if "Sfix" in G:
        for k in ("Ss", "Sl"):
            c["S_" + k] = L(rn[k])
        c["Ss_mov"] = L(rn["Ss"]) - L(rn["Ss0"]); c["Sl_mov"] = L(rn["Sl"]) - L(rn["Sl0"])
        c["pur_s"] = rn["Ss"] / (sh["Es"] + 1); c["pur_l"] = rn["Sl"] / (sh["El"] + 1)
    if rn is not None:                                               # the seeder ("eonly") uses no seed statistics
        for k in ("Ss0", "Sl0", "Sb4", "Sp4", "Sb8"):
            c["S_" + k] = L(rn[k])
        c["pur_b4"] = rn["Sb4"] / (sh["nS"] + 1); c["pur_p4"] = rn["Sp4"] / (sh["nP"] + 1); c["pur_b8"] = rn["Sb8"] / (sh["Eb"] + 1)
    if "Es" in G:
        for k in ("Es", "Es0", "Eb", "El", "El0", "nP", "nS", "Eg"):
            c["E_" + k] = L(sh[k])
        for k, m in MU.items():
            mm = m * lam; c["z_" + k] = slog((sh[k] - mm) / np.sqrt(mm + 1))
        c["z_mov"] = slog((sh["El"] - sh["El0"]) / np.sqrt(MU["El"] * lam + 1))
        if "Em" not in G:
            for k in ("E_Es", "E_El", "z_Es", "z_El", "z_mov"):
                c.pop(k)
    c["lam"] = lam
    if rn is not None:
        c["isd"] = rn["isd"]
    if "score" in G:
        c["score"] = rn["score"]
    if "inst" in G:
        c["S_Sg"] = L(rn["Sg"]); c["S_Si4"] = L(rn["Si4"]); c["E_Ei4"] = L(rn["Ei4"])
        c["pur_g"] = rn["Sg"] / (sh["Eg"] + 1); c["pur_i4"] = rn["Si4"] / (rn["Ei4"] + 1)
    names = list(c)
    return np.column_stack([np.asarray(c[k], np.float32) for k in names]), names
