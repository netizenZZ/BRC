"""The two stages of the EV-UAV pipeline, the perturbed training copies, and the MLPs.

stage1: first-stage counts of all events (brc.event_counts.event_votes) and the stream-level rate (lam_gpu).
stage2: given the seed mask, the seed counts (brc.seed_votes.seed_votes) and the matched-velocity seed counts of the
        three scales (brc.grid_votes).
Training copies of each stream: orig, uniform noise of 0.25, 0.5, and 1 event per pixel per second (n0.25, n0.5, n1),
and thinning to 50% (k0.5); the copies of the validation streams use other random seeds."""
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from brc import paths
from brc import event_counts
from brc import seed_votes
from brc import grid_votes
from brc.velocity_grid import CellIndex
from brc.pixel_index import Index

DATA = paths.EVUAV
W, H = 346, 260; THETA = 0.9
VERSIONS = {"orig": None, "n0.25": ("noise", 0.25), "n0.5": ("noise", 0.5), "n1": ("noise", 1.0), "k0.5": ("thin", 0.5)}
VER_ID = {v: i for i, v in enumerate(VERSIONS)}
GRID = np.round(np.r_[np.arange(0.02, 0.98, 0.01), np.arange(0.98, 0.9995, 0.001)], 3)   # candidate thresholds tau
T0 = time.time()


def log(*m):
    print(f"[{time.time() - T0:7.0f}s]", *m, flush=True)


def stream_no(f):
    return int(f.split("_")[1][:3])


def make_version(loc0, y0, f, ver, split):
    """training / validation copies (the test perturbations are in brc.perturb). Returns loc, labels, injected mask"""
    if ver == "orig":
        return loc0, y0, np.zeros(len(loc0), bool)
    base = {"train": 10_000_000, "val": 20_000_000}[split]; kind, v = VERSIONS[ver]; s = stream_no(f)
    if kind == "noise":
        rng = np.random.default_rng(base + 1000 * int(round(v * 1000)) + s)
        t_lo, t_hi = loc0[:, 2].min(), loc0[:, 2].max()
        n = rng.poisson(v * W * H * (t_hi - t_lo) / 1000.0)
        nl = np.c_[rng.integers(0, W, n), rng.integers(0, H, n), rng.integers(int(t_lo), int(t_hi) + 1, n)].astype(np.int64)
        loc = np.concatenate([loc0, nl]); y = np.r_[y0, np.zeros(n, bool)]; inj = np.r_[np.zeros(len(loc0), bool), np.ones(n, bool)]
        o = np.argsort(loc[:, 2], kind="stable")
        return loc[o], y[o], inj[o]
    rng = np.random.default_rng(base + 5_000_000 + 1000 * int(round(v * 100)) + s)
    keep = rng.random(len(loc0)) < v
    return loc0[keep], y0[keep], np.zeros(int(keep.sum()), bool)


def rows_weights(inj, seed):
    """original events are all kept (weight 1); each injected event is kept with probability r = min(1, original /
    injected) and weighted 1/r. Returns row indices and weights"""
    n_inj = int(inj.sum()); n_orig = len(inj) - n_inj
    if n_inj == 0:
        return np.arange(len(inj)), np.ones(len(inj), np.float32)
    r = min(1.0, n_orig / n_inj); rng = np.random.default_rng(seed)
    keep = ~inj | (rng.random(len(inj)) < r)
    w = np.where(inj, np.float32(1.0 / r), np.float32(1.0)).astype(np.float32)
    idx = np.flatnonzero(keep)
    return idx, w[idx]


@torch.no_grad()
def stage1(loc):
    x, y, t = (torch.from_numpy(np.ascontiguousarray(loc[:, j])).cuda() for j in range(3))
    o = event_counts.event_votes(x, y, t); lam = event_counts.lam_gpu(x, y, t)
    sh = {k: v.float().cpu().numpy() for k, v in o.items()}; sh["lam"] = np.full(len(loc), lam, np.float32)
    return (x, y, t), sh, lam


@torch.no_grad()
def stage2(xyt, hi_np):
    """seed counts (brc.seed_votes) and matched-velocity seed counts of the three scales (brc.grid_votes) for a seed mask"""
    x, y, t = xyt; n = x.numel()
    hi = torch.from_numpy(hi_np).cuda()
    sv = seed_votes.seed_votes(x, y, t, hi)
    rn = {k: sv[k].float().cpu().numpy() for k in seed_votes.SEEDK}; rn["isd"] = hi_np.astype(np.float32)
    hh = {}
    if bool(hi.any()):
        own = hi.int(); ix = CellIndex(x[hi], y[hi], t[hi]); ip = Index(x[hi], y[hi], t[hi])
        q = [v.to(torch.int32).contiguous() for v in (x, y, t)]
        for nm, h in grid_votes.CFG.items():
            hh[f"{nm}_nw"] = (grid_votes.WIDE[nm].counts(ip, *q)[0] - own).float().cpu().numpy()
            oh = h(ix, x, y, t)
            for k in ("max", "c0", "r1", "r3"):
                hh[f"{nm}_{k}"] = (oh[k] - own).float().cpu().numpy()
            hh[f"{nm}_vx"] = oh["vx"].cpu().numpy(); hh[f"{nm}_vy"] = oh["vy"].cpu().numpy()
    else:
        for nm in grid_votes.CFG:
            for k in ("max", "c0", "r1", "r3", "vx", "vy", "nw"):
                hh[f"{nm}_{k}"] = np.zeros(n, np.float32)
    torch.cuda.empty_cache()
    return rn, hh


def load_mlp(path):
    ck = torch.load(path, map_location="cuda"); d = ck["net"]["0.weight"].shape[1]; hd = ck["net"]["0.weight"].shape[0]
    net = nn.Sequential(nn.Linear(d, hd), nn.SiLU(), nn.Linear(hd, hd), nn.SiLU(), nn.Linear(hd, hd), nn.SiLU(), nn.Linear(hd, 1)).cuda()
    net.load_state_dict(ck["net"]); net.eval()
    return net, ck["mu"].cuda(), ck["sd"].cuda()


@torch.no_grad()
def mlp_prob(model, X):
    net, mu, sd = model; out = []
    for i in range(0, len(X), 1 << 20):
        xb = torch.from_numpy(X[i:i + (1 << 20)]).cuda()
        out.append(torch.sigmoid(net((xb - mu) / sd).squeeze(1)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def train_mlp_w(X, y, w, path, bal, seed=0, epochs=6, hid=128):
    """MLP with three hidden layers of `hid` SiLU units, AdamW (lr 2e-3, weight decay 1e-4), one-cycle schedule,
    batches of 16,384, per-row weights w. bal=True: class-balanced loss with the weighted fraction of targets."""
    torch.manual_seed(seed); np.random.seed(seed)
    Xt = torch.from_numpy(X).cuda(); yt = torch.from_numpy(y.astype(np.float32)).cuda(); wt = torch.from_numpy(w.astype(np.float32)).cuda()
    mu, sd = Xt.mean(0), Xt.std(0).clamp(min=1e-6)
    d = X.shape[1]
    net = nn.Sequential(nn.Linear(d, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(),
                        nn.Linear(hid, 1)).cuda()
    w64 = w.astype(np.float64)
    pr = float(np.sum(w64 * y) / np.sum(w64))
    pw, nw = (0.5 / pr, 0.5 / (1 - pr)) if bal else (1.0, 1.0)
    bs = 16384; n = len(y); steps = epochs * math.ceil(n / bs)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
    for ep in range(epochs):
        perm = torch.randperm(n, device="cuda"); tot = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            z = net((Xt[b] - mu) / sd).squeeze(1)
            cw = torch.where(yt[b] > 0, pw, nw) * wt[b]
            loss = (F.binary_cross_entropy_with_logits(z, yt[b], reduction="none") * cw).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step(); tot += float(loss) * len(b)
        log(f"MLP epoch {ep + 1}/{epochs}, weighted BCE {tot / n:.4f}")
    net.eval()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"net": net.state_dict(), "mu": mu.cpu(), "sd": sd.cpu()}, path)
    nparam = sum(p.numel() for p in net.parameters())
    Xt = yt = wt = None; torch.cuda.empty_cache()
    return (net, mu, sd), dict(params=int(nparam), hidden=hid, epochs=epochs, rows=int(n), pos_frac_weighted=pr, pw=pw, nw=nw)


def counts(pred, pos):
    return [int((pred & pos).sum()), int((pred & ~pos).sum()), int((~pred & pos).sum())]


def iou(c):
    return round(100 * c[0] / max(c[0] + c[1] + c[2], 1), 2)
