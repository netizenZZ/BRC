"""Core computations on ES-UAV: the same boxes, tubes, 65 velocities, three matched-velocity scales, stream-level
rate, feature order, and MLP architecture as on EV-UAV (brc.event_counts, brc.seed_votes, brc.grid_votes, brc.design),
written in torch. The only change is the sensor size, 1280 x 720 (8-s segments, coordinates from 0, times in ms within
the segment, 0-7999).
brc.pixel_index, brc.tube_triton, and brc.tube_cuda bind W_ and H_ of brc.sensor when they are imported, so brc.sensor
is changed first and the counting modules are imported afterwards. The features with the stream-level rate (e_block,
seeder_design, stage2) are those of variant V2; BRC uses brc.esuav.local_rate."""
import torch
import torch.nn as nn

import brc.sensor as cg

cg.W_, cg.H_ = 1280, 720
from brc import pixel_index  # noqa: E402
from brc import tube_triton  # noqa: E402
from brc import tube_cuda  # noqa: E402
from brc import velocity_grid  # noqa: E402

velocity_grid.W_, velocity_grid.H_ = 1280, 720
from brc.pixel_index import Index  # noqa: E402
from brc.tube_table import velocities  # noqa: E402
from brc.tube_triton import TBank  # noqa: E402
from brc.tube_cuda import CuBank  # noqa: E402
from brc.velocity_grid import CellIndex, VelocityGrid  # noqa: E402

assert (pixel_index.W_, pixel_index.H_, tube_triton.W_, tube_triton.H_, tube_cuda.W_, tube_cuda.H_) == (1280, 720) * 3, \
    "import brc.esuav.core before the other brc modules"
W_, H_ = 1280, 720
THETA = 0.9
MU = {"Es": 9 * 0.301, "El": 25 * 1.001, "Eg": 25 * 0.051, "nP": 81 * 1.001, "nS": 81 * 0.301, "Eb": 289 * 0.301}
SHORT = CuBank(velocities([0.01, 0.02, 0.04, 0.08]), 1.5, 150)
LONG = CuBank(velocities([0.01, 0.02, 0.03, 0.05]), 2.0, 500)
Z = [(0.0, 0.0)]
SHORT0, LONG0 = TBank(Z, 1.5, 150), TBank(Z, 2.0, 500)
B8, B4S, B4P, GATE, BOXI = TBank(Z, 8.0, 150), TBank(Z, 4.0, 150), TBank(Z, 4.0, 500), TBank(Z, 2.0, 25), TBank(Z, 4.0, 50)
CFG = {"s": VelocityGrid(1.5, 150, 0.16, 0.02, 1.0, 3.5), "m": VelocityGrid(2.0, 250, 0.16, 0.016, 1.0, 3.5),
       "l": VelocityGrid(2.0, 500, 0.16, 0.008, 1.0, 3.5)}
WIDE = {nm: TBank(Z, 12.0, h.T) for nm, h in CFG.items()}
HWIN = {"s": (9, 17 * 17), "m": (25, 21 * 21), "l": (25, 41 * 41)}
NPX_WIDE = 625
EKEYS = ("Es", "Es0", "Eb", "El", "El0", "nP", "nS", "Eg")
L1 = torch.log1p


def slog(z):
    return torch.sign(z) * torch.log1p(torch.abs(z))


def i32(v):
    return v.to(torch.int32).contiguous()


def lam_of(x, y, t):
    """stream-level rate: median event count per pixel / segment duration (s), as brc.event_counts.lam_gpu (1280 x 720 pixels)"""
    cnt = torch.sort(torch.bincount(y * W_ + x, minlength=W_ * H_)).values
    m = cnt.numel()
    dur = (t.max() - t.min()).item() / 1000.0
    return float((cnt[(m - 1) // 2] + cnt[m // 2]).item()) / 2.0 / dur if dur > 0 else 0.0


@torch.no_grad()
def event_counts(ia, q):
    """first-stage counts (each without the event itself): short / long tube maxima and stationary counts, 4 boxes"""
    es, es0 = SHORT.max_c0(ia, *q)
    el, el0 = LONG.max_c0(ia, *q)
    return dict(Es=es, Es0=es0, El=el, El0=el0, Eb=B8.counts(ia, *q)[0] - 1, nS=B4S.counts(ia, *q)[0] - 1,
                nP=B4P.counts(ia, *q)[0] - 1, Eg=GATE.counts(ia, *q)[0] - 1)


def e_block(E, lam):
    """same order as the "Es" + "Em" part of brc.design.design: 8 E_*, 6 z_*, z_mov"""
    c = {}
    for k in EKEYS:
        c["E_" + k] = L1(E[k].float())
    for k, m in MU.items():
        mm = m * lam
        c["z_" + k] = slog((E[k].float() - mm) / (mm + 1) ** 0.5)
    c["z_mov"] = slog((E["El"].float() - E["El0"].float()) / (MU["El"] * lam + 1) ** 0.5)
    return c


SEEDER_NAMES = ["E_" + k for k in EKEYS] + ["z_" + k for k in MU] + ["z_mov", "lam"]


def seeder_design(E, lam):
    """lam: a scalar (one rate per segment) or a tensor with one value per row"""
    c = e_block(E, lam)
    n = E["Es"].numel()
    c["lam"] = lam.float() if torch.is_tensor(lam) else torch.full((n,), float(lam), device=E["Es"].device)
    return torch.stack([c[k] for k in SEEDER_NAMES], 1)


def sig(k, mu, K):
    k = k.double()
    mu = mu.double()
    p = torch.where(k >= 1, torch.special.gammainc(k.clamp(min=1.0), mu), torch.ones_like(mu))
    return torch.clamp(-torch.log10(torch.clamp(torch.clamp(K * p, max=1.0), min=1e-30)), 0.0, 30.0).float()


def head_names(fset):
    names = []
    if fset == "c":
        for w in ("s", "m", "l"):
            names += [f"C{w}_max", f"C{w}_c0", f"C{w}_nw"]
    names += ["S_Ss0", "S_Sl0", "S_Sb4", "S_Sp4", "S_Sb8", "pur_b4", "pur_p4", "pur_b8"]
    names += ["E_" + k for k in EKEYS] + ["z_" + k for k in MU] + ["z_mov", "lam", "isd"]
    names += ["S_Sg", "S_Si4", "E_Ei4", "pur_g", "pur_i4"]
    return names


@torch.no_grad()
def stage2(ih, ix, ia, xs, ys, ts, o, Es, lam, fset):
    """second-stage features in the order of head_names(fset).
    ih: Index of the seeds; ix: CellIndex of the seeds (fset "c"); ia: Index of all events; xs/ys/ts: queries;
    o: whether each query is a seed (int32); Es: first-stage counts of the queries (dict)"""
    qs = [i32(v) for v in (xs, ys, ts)]
    S = dict(Ss0=SHORT0.counts(ih, *qs)[0] - o, Sl0=LONG0.counts(ih, *qs)[0] - o, Sb4=B4S.counts(ih, *qs)[0] - o,
             Sp4=B4P.counts(ih, *qs)[0] - o, Sb8=B8.counts(ih, *qs)[0] - o, Sg=GATE.counts(ih, *qs)[0] - o,
             Si4=BOXI.counts(ih, *qs)[0] - o, Ei4=BOXI.counts(ia, *qs)[0] - 1)
    S = {k: v.float() for k, v in S.items()}
    d = {}
    if fset == "c":
        for w, h in CFG.items():
            r = h(ix, xs, ys, ts)
            mx = (r["max"] - o).float()
            c0 = (r["c0"] - o).float()
            nw = (WIDE[w].counts(ih, *qs)[0] - o).float()
            npx, K = HWIN[w]
            mu = (nw + 1.0) * npx / NPX_WIDE
            d[f"C{w}_max"] = sig(mx, mu, K)
            d[f"C{w}_c0"] = sig(c0, mu, 1.0)
            d[f"C{w}_nw"] = L1(nw)
    for k in ("Ss0", "Sl0", "Sb4", "Sp4", "Sb8"):
        d["S_" + k] = L1(S[k])
    d["pur_b4"] = S["Sb4"] / (Es["nS"].float() + 1)
    d["pur_p4"] = S["Sp4"] / (Es["nP"].float() + 1)
    d["pur_b8"] = S["Sb8"] / (Es["Eb"].float() + 1)
    d.update(e_block(Es, lam))
    d["lam"] = torch.full((xs.numel(),), float(lam), device=xs.device)
    d["isd"] = o.float()
    d["S_Sg"] = L1(S["Sg"])
    d["S_Si4"] = L1(S["Si4"])
    d["E_Ei4"] = L1(S["Ei4"])
    d["pur_g"] = S["Sg"] / (Es["Eg"].float() + 1)
    d["pur_i4"] = S["Si4"] / (S["Ei4"] + 1)
    return torch.stack([d[k] for k in head_names(fset)], 1)


def load_mlp(path, d):
    ck = torch.load(path)
    hd = ck["net"]["0.weight"].shape[0]
    net = nn.Sequential(nn.Linear(d, hd), nn.SiLU(), nn.Linear(hd, hd), nn.SiLU(), nn.Linear(hd, hd), nn.SiLU(),
                        nn.Linear(hd, 1)).cuda()
    net.load_state_dict(ck["net"])
    net.eval()
    mu, sd = ck["mu"].cuda(), ck["sd"].cuda()

    @torch.no_grad()
    def f(X):
        out = []
        for i in range(0, X.shape[0], 1 << 22):
            out.append(torch.sigmoid(net((X[i:i + (1 << 22)] - mu) / sd).squeeze(1)))
        return torch.cat(out) if out else torch.zeros(0, device=X.device)
    return f
