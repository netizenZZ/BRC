"""GPU implementation of BRC inference on EV-UAV, used for the runtimes of the paper.

It computes the same features and labels as the reference pipeline (brc.stages.stage1 / stage2, brc.features.bg /
design1 / design2, brc.stages.mlp_prob), but keeps every step on the GPU:
  - the events are copied to the GPU once, and one index of all events serves the first-stage counts and Ei4;
  - box counts use the stationary bank of brc.tube_cuda.CuBank: its stationary count c0 equals TBank.counts - 1;
  - the local rate counts the cells with scatter_add (no host synchronization) and reads the 2 rings x 8 cells of
    every event at once, then sorts, takes the 4th smallest, the minimum of the rings, and divides, as LocalNull.lams;
  - the seeder and judge features are computed in torch with the same order of operations (float32; the Poisson
    saliencies C* in float64 with torch.special.gammainc instead of scipy.special.gammainc);
  - streams of at least N_BIG events compute the second-stage counts only for events that a seed can reach (every
    seed count is zero elsewhere by definition; the masks are conservative), and evaluate the saliencies C* once per
    distinct integer pair (k, nw); smaller streams compute them for all events, which avoids host synchronizations.
Floating-point functions (log1p, gammainc) differ between GPU and CPU libraries, so single features may differ in the
last bit; scripts/benchmark_runtime.py --check compares the labels of all test streams with those of the reference
pipeline. The judge scores every event; there is no rule that labels unsupported events as background."""
import numpy as np
import torch
import torch.nn.functional as Fn

from brc import design as D
from brc import event_counts
from brc import seed_votes as VF
from brc import grid_votes as HF
from brc import local_rate as R
from brc import stages as L
from brc.velocity_grid import CellIndex
from brc.pixel_index import Index
from brc.tube_cuda import CuBank

HWIN = D.HWIN; NPX_WIDE = D.NPX_WIDE
N_BIG = 150_000


# ---------------- features in torch ----------------
def slog(z):
    return torch.sign(z) * torch.log1p(torch.abs(z))


def zsig(E, mu, lam):
    m = mu * lam
    return slog((E - m) / torch.sqrt(m + 1))


def sig(k, mu, K):
    """brc.design.sig in float64: P = gammainc(max(k, 1), mu) for k >= 1, else 1; -log10(max(min(1, K P), 1e-30)) in [0, 30]"""
    k = k.double(); mu = mu.double()
    p = torch.where(k >= 1, torch.special.gammainc(torch.clamp(k, min=1.0), mu), torch.ones_like(mu))
    return torch.clamp(-torch.log10(torch.clamp(torch.clamp(K * p, max=1.0), min=1e-30)), 0.0, 30.0).float()


@torch.no_grad()
def mlp_prob_gpu(model, X):
    net, mu, sd = model; out = []
    for i in range(0, X.shape[0], 1 << 20):
        out.append(torch.sigmoid(net((X[i:i + (1 << 20)] - mu) / sd).squeeze(1)))
    return torch.cat(out) if out else torch.zeros(0, device="cuda")


def design1_gpu(sh, Lb):
    c = {"z_" + k: zsig(sh[k], mu, Lb[w]) for k, (mu, w) in R.LMU.items()}
    c["z_mov"] = slog((sh["El"] - sh["El0"]) / torch.sqrt(R.MU["El"] * Lb["l"] + 1))
    return torch.stack([c[k] for k in R.SEEDER_NAMES], 1)


def design2_gpu(sh, rn, hh, Lb, Z1):
    L1 = torch.log1p; c = {}
    for w, (npx, K) in HWIN.items():
        mu = (hh[f"{w}_nw"].double() + 1.0) * npx / NPX_WIDE
        c[f"C{w}_max"] = sig(hh[f"{w}_max"], mu, K); c[f"C{w}_c0"] = sig(hh[f"{w}_c0"], mu, 1); c[f"C{w}_nw"] = L1(hh[f"{w}_nw"])
    for k in ("Ss0", "Sl0", "Sb4", "Sp4", "Sb8"):
        c["S_" + k] = L1(rn[k])
    c["pur_b4"] = rn["Sb4"] / (sh["nS"] + 1); c["pur_p4"] = rn["Sp4"] / (sh["nP"] + 1); c["pur_b8"] = rn["Sb8"] / (sh["Eb"] + 1)
    for j, k in enumerate(R.SEEDER_NAMES):
        c[k] = Z1[:, j]
    c["isd"] = rn["isd"]; c["S_Sg"] = L1(rn["Sg"]); c["S_Si4"] = L1(rn["Si4"]); c["z_Ei4"] = zsig(rn["Ei4"], R.MU_I4, Lb["s"])
    c["pur_g"] = rn["Sg"] / (sh["Eg"] + 1); c["pur_i4"] = rn["Si4"] / (rn["Ei4"] + 1)
    return torch.stack([c[k] for k in R.HEAD_NAMES], 1)


def sig_lut(k, nw, npx, K):
    """sig(k, (nw + 1) npx / NPX_WIDE, K) evaluated once per distinct (k, nw) (non-negative integers stored as float32)"""
    key = k.long() * 1_000_000 + nw.long(); u, inv = torch.unique(key, return_inverse=True)
    ku = (u // 1_000_000).float(); nwu = (u % 1_000_000).float()
    return sig(ku, (nwu.double() + 1.0) * npx / NPX_WIDE, K)[inv]


def design2_lut(sh, rn, hh, Lb, Z1):
    """design2_gpu with the saliencies C* from sig_lut (identical values)"""
    L1 = torch.log1p; c = {}
    for w, (npx, K) in HWIN.items():
        nw = hh[f"{w}_nw"]
        c[f"C{w}_max"] = sig_lut(hh[f"{w}_max"], nw, npx, K); c[f"C{w}_c0"] = sig_lut(hh[f"{w}_c0"], nw, npx, 1); c[f"C{w}_nw"] = L1(nw)
    for k in ("Ss0", "Sl0", "Sb4", "Sp4", "Sb8"):
        c["S_" + k] = L1(rn[k])
    c["pur_b4"] = rn["Sb4"] / (sh["nS"] + 1); c["pur_p4"] = rn["Sp4"] / (sh["nP"] + 1); c["pur_b8"] = rn["Sb8"] / (sh["Eb"] + 1)
    for j, k in enumerate(R.SEEDER_NAMES):
        c[k] = Z1[:, j]
    c["isd"] = rn["isd"]; c["S_Sg"] = L1(rn["Sg"]); c["S_Si4"] = L1(rn["Si4"]); c["z_Ei4"] = zsig(rn["Ei4"], R.MU_I4, Lb["s"])
    c["pur_g"] = rn["Sg"] / (sh["Eg"] + 1); c["pur_i4"] = rn["Si4"] / (rn["Ei4"] + 1)
    return torch.stack([c[k] for k in R.HEAD_NAMES], 1)


# ---------------- local rate ----------------
_OFF = None


def _offsets(dev):
    global _OFF
    if _OFF is None or _OFF[0].device != dev:
        o = torch.tensor(R.OFFS, dtype=torch.long, device=dev)                 # (8, 2): (dx, dy)
        r = torch.tensor(R.RINGS, dtype=torch.long, device=dev)                # (2,)
        _OFF = ((o[None, :, 0] * r[:, None]).reshape(-1), (o[None, :, 1] * r[:, None]).reshape(-1))   # ring-major: 8 cells at r = 2, then 8 at r = 4
    return _OFF


@torch.no_grad()
def lams_fast(ln, x, y, t):
    """vectorized lookup, identical to brc.local_rate.LocalNull.lams"""
    cx = torch.div(x, R.CELL, rounding_mode="floor").long()
    cy = torch.div(y, R.CELL, rounding_mode="floor").long()
    bt = torch.div(t, R.BIN, rounding_mode="floor").long().clamp(0, ln.nb - 1)
    dx, dy = _offsets(x.device)
    nx = cx[:, None] + dx[None, :]; ny = cy[:, None] + dy[None, :]
    nx = torch.where((nx < 0) | (nx >= ln.ncx), cx[:, None] - dx[None, :], nx)
    ny = torch.where((ny < 0) | (ny >= ln.ncy), cy[:, None] - dy[None, :], ny)
    nr = len(R.RINGS); out = {}
    for nm, (S, den) in ln.win.items():
        v = S[bt[:, None], ny, nx].view(-1, nr, 8).sort(2).values[:, :, 3]
        best = v[:, 0]
        for j in range(1, nr):
            best = torch.minimum(best, v[:, j])
        out[nm] = best / den[bt]
    return out


Z0 = [(0.0, 0.0)]
BOX1 = {"Eb": CuBank(Z0, 8.0, 150), "nS": CuBank(Z0, 4.0, 150), "nP": CuBank(Z0, 4.0, 500), "Eg": CuBank(Z0, 2.0, 25)}   # = event_counts.BOX
BOX2 = {"Sb4": CuBank(Z0, 4.0, 150), "Sp4": CuBank(Z0, 4.0, 500), "Sb8": CuBank(Z0, 8.0, 150), "Sg": CuBank(Z0, 2.0, 25),
        "Si4": CuBank(Z0, 4.0, 50)}                                                                                   # = the boxes of seed_votes
WIDE2 = {nm: CuBank(Z0, 12.0, h.T) for nm, h in HF.CFG.items()}                                                       # = grid_votes.WIDE
MCELL, MBIN = 16, 50
NCX, NCY = -(-L.W // MCELL), -(-L.H // MCELL)
LNCX, LNCY = -(-L.W // R.CELL), -(-L.H // R.CELL)
_CONST = {}


def _const(dev):
    if dev not in _CONST:
        wx = torch.full((LNCX,), float(R.CELL), device=dev); wx[-1] = float(L.W - R.CELL * (LNCX - 1))
        wy = torch.full((LNCY,), float(R.CELL), device=dev); wy[-1] = float(L.H - R.CELL * (LNCY - 1))
        _CONST[dev] = (R.CELL * R.CELL) / (wy[:, None] * wx[None, :])
    return _CONST[dev]


class LocalNullNS(R.LocalNull):
    """the cell counts of brc.local_rate.LocalNull without assertions or .item(): nb comes from the host-side event times"""

    def __init__(self, x, y, t, nb):
        dev = x.device; self.ncx, self.ncy, self.nb = LNCX, LNCY, nb
        bt = torch.div(t, R.BIN, rounding_mode="floor").long()
        lin = (bt * self.ncy + torch.div(y, R.CELL, rounding_mode="floor").long()) * self.ncx + torch.div(x, R.CELL, rounding_mode="floor").long()
        M = torch.zeros(nb * self.ncy * self.ncx, device=dev).scatter_add_(0, lin, torch.ones(lin.numel(), device=dev)).view(nb, self.ncy, self.ncx)
        fac = _const(dev)
        cs = torch.cat([torch.zeros(1, self.ncy, self.ncx, device=dev), M.cumsum(0)], 0)
        ar = torch.arange(nb, device=dev); self.win = {}
        for nm, w in (("s", R.WS), ("l", R.WL)):
            lo, hi = (ar - w).clamp(min=0), (ar + w + 1).clamp(max=nb)
            self.win[nm] = ((cs[hi] - cs[lo]) * fac, (hi - lo).float() * (R.BIN / 1000.0) * (R.CELL * R.CELL))


# ---------------- reach of the seeds ----------------
def _pool(grid, kt, ks):
    return Fn.max_pool3d(grid[None, None], kernel_size=(2 * kt + 1, 2 * ks + 1, 2 * ks + 1), stride=1, padding=(kt, ks, ks))[0, 0] > 0


def _cells(px):
    return -(-int(np.ceil(px)) // MCELL) + 1


@torch.no_grad()
def masks(x, y, t, hi, nb):
    """events that a seed can reach, per component (a superset): cells of 16 px x 50 ms that contain a seed, dilated"""
    cx = torch.div(x, MCELL, rounding_mode="floor"); cy = torch.div(y, MCELL, rounding_mode="floor"); bt = torch.div(t, MBIN, rounding_mode="floor")
    grid = torch.zeros(nb, NCY, NCX, device=x.device)
    grid[bt[hi], cy[hi], cx[hi]] = 1.0
    out = {"sv": _pool(grid, -(-510 // MBIN) + 1, _cells(32))}                   # seed tubes and boxes (<= 27 px, 500 ms) and the wide boxes (12 px)
    for nm, h in HF.CFG.items():
        if nm != "l":
            out[nm] = _pool(grid, -(-(h.T + 10) // MBIN) + 1, _cells(0.16 * h.T + 3.5 + 8))
    stair = None                                                                 # scale l: a stepped cone
    kmax = -(-500 // MBIN) + 1
    rs = [_cells(0.16 * min((k + 1) * MBIN, 500) + 3.5) for k in range(kmax + 1)]
    for r in sorted(set(rs)):
        k2 = max(k for k in range(kmax + 1) if rs[k] == r)                        # largest time difference (bins) with spatial radius r
        p = _pool(grid, k2, r)
        stair = p if stair is None else stair | p
    out["l"] = stair
    return {k: v[bt, cy, cx] for k, v in out.items()}


# ---------------- stages ----------------
@torch.no_grad()
def stage1_v3(loc):
    g = torch.from_numpy(loc).cuda()
    x, y, t = g[:, 0].contiguous(), g[:, 1].contiguous(), g[:, 2].contiguous()
    ia = Index(x, y, t); q = [v.to(torch.int32).contiguous() for v in (x, y, t)]
    es, es0 = event_counts.SHORT.max_c0(ia, *q); el, el0 = event_counts.LONG.max_c0(ia, *q)
    o = dict(Es=es, Es0=es0, El=el, El0=el0)
    for k, b in BOX1.items():
        o[k] = b.max_c0(ia, *q)[1]                                               # = TBank.counts - 1
    return (x, y, t), {k: v.float() for k, v in o.items()}, ia, q


@torch.no_grad()
def stage2_v3(xyt, hi, ia, q, nb):
    """second stage only for the events that a seed can reach"""
    x, y, t = xyt; n = x.numel(); dev = x.device
    rn = {k: torch.zeros(n, device=dev) for k in VF.SEEDK}
    rn["Ei4"] = BOX2["Si4"].max_c0(ia, *q)[1].float()                            # = BOXI.counts(ia) - 1, all events
    rn["isd"] = hi.float()
    hh = {f"{nm}_{k}": torch.zeros(n, device=dev) for nm in HF.CFG for k in ("max", "c0", "nw")}
    M = masks(x, y, t, hi, nb)
    isv = M["sv"].nonzero().squeeze(1); nq = {"sv": int(isv.numel())}
    if nq["sv"] == 0:                                                            # no seed: all seed features are 0
        return rn, hh, nq
    ih = Index(x[hi], y[hi], t[hi]); ix = CellIndex(x[hi], y[hi], t[hi])
    qs = [v[isv].to(torch.int32).contiguous() for v in (x, y, t)]; own = hi[isv].to(torch.int32)
    ms, s0 = VF.SHORT.max_c0(ih, *qs); ml, l0 = VF.LONG.max_c0(ih, *qs); add = 1 - own
    sub = dict(Ss=ms + add, Ss0=s0 + add, Sl=ml + add, Sl0=l0 + add)
    for k, b in BOX2.items():
        sub[k] = b.max_c0(ih, *qs)[1] + 1 - own                                  # = TBank.counts - own
    for k, v in sub.items():
        rn[k][isv] = v.float()
    for nm in HF.CFG:
        hh[f"{nm}_nw"][isv] = (WIDE2[nm].max_c0(ih, *qs)[1] + 1 - own).float()  # = WIDE.counts - own
    for nm, h in HF.CFG.items():
        idx = M[nm].nonzero().squeeze(1); nq[nm] = int(idx.numel())
        if nq[nm] == 0:
            continue
        oh = h(ix, x[idx], y[idx], t[idx]); ow = hi[idx].to(torch.int32)
        hh[f"{nm}_max"][idx] = (oh["max"] - ow).float(); hh[f"{nm}_c0"][idx] = (oh["c0"] - ow).float()
    return rn, hh, nq


@torch.no_grad()
def stage2_all(xyt, hi, ia, q):
    """second stage for all events (same values as brc.stages.stage2, with the stationary CuBank boxes)"""
    x, y, t = xyt; n = x.numel(); dev = x.device
    rn = {k: torch.zeros(n, device=dev) for k in VF.SEEDK}
    rn["Ei4"] = BOX2["Si4"].max_c0(ia, *q)[1].float()
    rn["isd"] = hi.float()
    hh = {f"{nm}_{k}": torch.zeros(n, device=dev) for nm in HF.CFG for k in ("max", "c0", "nw")}
    if not bool(hi.any()):
        return rn, hh, {"all": 0}
    ih = Index(x[hi], y[hi], t[hi]); ix = CellIndex(x[hi], y[hi], t[hi]); own = hi.to(torch.int32)
    ms, s0 = VF.SHORT.max_c0(ih, *q); ml, l0 = VF.LONG.max_c0(ih, *q); add = 1 - own
    sub = dict(Ss=ms + add, Ss0=s0 + add, Sl=ml + add, Sl0=l0 + add)
    for k, b in BOX2.items():
        sub[k] = b.max_c0(ih, *q)[1] + 1 - own
    for k, v in sub.items():
        rn[k] = v.float()
    for nm, h in HF.CFG.items():
        hh[f"{nm}_nw"] = (WIDE2[nm].max_c0(ih, *q)[1] + 1 - own).float()
        oh = h(ix, x, y, t)
        hh[f"{nm}_max"] = (oh["max"] - own).float(); hh[f"{nm}_c0"] = (oh["c0"] - own).float()
    return rn, hh, {"all": n}


@torch.no_grad()
def _run(loc, seeder, cut):
    n = len(loc); tmax = int(loc[:, 2].max()); nb = tmax // R.BIN + 1; nbm = tmax // MBIN + 1; big = n >= N_BIG
    xyt, sh, ia, q = stage1_v3(loc); cut("stage1")
    x, y, t = xyt; Lb = lams_fast(LocalNullNS(x, y, t, nb), x, y, t); cut("local")
    Z1 = design1_gpu(sh, Lb); hi = mlp_prob_gpu(seeder, Z1) >= L.THETA; cut("seeder")
    rn, hh, nq = stage2_v3(xyt, hi, ia, q, nbm) if big else stage2_all(xyt, hi, ia, q); cut("stage2")
    X2 = design2_lut(sh, rn, hh, Lb, Z1) if big else design2_gpu(sh, rn, hh, Lb, Z1)
    return dict(sh=sh, Lb=Lb, Z1=Z1, hi=hi, X2=X2, nq=nq)


def features(loc, seeder):
    return _run(loc, seeder, lambda name: None)


@torch.no_grad()
def pipeline(loc, seeder, head, tau, timed=False):
    """labels of all events (host bool array). timed=True also returns the time of each step in ms (synchronizing
    between steps, for reference only); the end-to-end time is measured around the whole call without synchronization"""
    import time
    tm = {}; mark = [0.0]

    def cut(name):
        if timed:
            torch.cuda.synchronize(); now = time.perf_counter(); tm[name] = (now - mark[0]) * 1000.0; mark[0] = now
    if timed:
        torch.cuda.synchronize(); mark[0] = time.perf_counter(); t0 = mark[0]
    r = _run(loc, seeder, cut)
    pred = (mlp_prob_gpu(head, r["X2"]) >= tau).cpu().numpy(); cut("judge")
    if timed:
        tm["total"] = (time.perf_counter() - t0) * 1000.0
    tm["queries"] = r["nq"]
    return pred, tm, None
