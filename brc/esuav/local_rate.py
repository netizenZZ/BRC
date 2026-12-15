"""BRC on ES-UAV: every count is replaced by its saliency relative to the local background rate; the raw counts and the
stream-level rate are removed. The local rate is defined as in brc.local_rate (cells of 8 px x 8 px x 50 ms; short
window +-3 bins, long window +-10 bins; two rings at 2 and 4 cells, 8 directions each, opposite cell outside the sensor;
4th smallest per ring, the smaller ring, divided by 64 px x window length). 1280 x 720 has only full cells."""
import torch

from brc.esuav import core as C

CELL, BIN = 8, 50
WS, WL = 3, 10
RINGS = (2, 4)
OFFS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
NCX, NCY = C.W_ // CELL, C.H_ // CELL
# per count: mu (pixels x seconds) and the window used
LMU = {"Es": (C.MU["Es"], "s"), "Es0": (C.MU["Es"], "s"), "Eb": (C.MU["Eb"], "s"), "El": (C.MU["El"], "l"),
       "El0": (C.MU["El"], "l"), "nP": (C.MU["nP"], "l"), "nS": (C.MU["nS"], "s"), "Eg": (C.MU["Eg"], "s")}
MU_I4 = 81 * 0.101
SEEDER_NAMES = ["z_" + k for k in C.EKEYS] + ["z_mov"]


class LocalNull:
    """local background rate of a segment: the cell counts are built once from all events, then the short- and
    long-window rates can be queried for any subset of events"""

    @torch.no_grad()
    def __init__(self, x, y, t):
        dev = x.device
        bt = torch.div(t, BIN, rounding_mode="floor").long()
        self.nb = int(bt.max().item()) + 1
        lin = (bt * NCY + torch.div(y, CELL, rounding_mode="floor").long()) * NCX + torch.div(x, CELL, rounding_mode="floor").long()
        M = torch.bincount(lin, minlength=self.nb * NCY * NCX).view(self.nb, NCY, NCX).float()
        cs = torch.cat([torch.zeros(1, NCY, NCX, device=dev), M.cumsum(0)], 0)
        ar = torch.arange(self.nb, device=dev)
        self.win = {}
        for nm, w in (("s", WS), ("l", WL)):
            lo, hi = (ar - w).clamp(min=0), (ar + w + 1).clamp(max=self.nb)
            self.win[nm] = (cs[hi] - cs[lo], (hi - lo).float() * (BIN / 1000.0) * (CELL * CELL))
        del bt, lin, M, cs

    @torch.no_grad()
    def lams(self, x, y, t):
        cx = torch.div(x, CELL, rounding_mode="floor").long()
        cy = torch.div(y, CELL, rounding_mode="floor").long()
        bt = torch.div(t, BIN, rounding_mode="floor").long().clamp(0, self.nb - 1)
        out = {}
        for nm, (S, den) in self.win.items():
            best = None
            for r in RINGS:
                vals = []
                for dx, dy in OFFS:
                    nx, ny = cx + dx * r, cy + dy * r
                    nx = torch.where((nx < 0) | (nx >= NCX), cx - dx * r, nx)
                    ny = torch.where((ny < 0) | (ny >= NCY), cy - dy * r, ny)
                    vals.append(S[bt, ny, nx])
                v = torch.stack(vals, 1).sort(1).values[:, 3]
                best = v if best is None else torch.minimum(best, v)
            out[nm] = best / den[bt]
        return out


def zsig(E, mu, lam):
    m = mu * lam
    return C.slog((E.float() - m) / (m + 1) ** 0.5)


def e_block_loc(E, L):
    c = {"z_" + k: zsig(E[k], mu, L[w]) for k, (mu, w) in LMU.items()}
    c["z_mov"] = C.slog((E["El"].float() - E["El0"].float()) / (C.MU["El"] * L["l"] + 1) ** 0.5)
    return c


def seeder_design(E, L):
    """E: the 8 counts (dict); L: {"s": short-window rate, "l": long-window rate}, tensors with one value per row"""
    c = e_block_loc(E, L)
    return torch.stack([c[k] for k in SEEDER_NAMES], 1)


def head_names(fset):
    names = []
    if fset == "c":
        for w in ("s", "m", "l"):
            names += [f"C{w}_max", f"C{w}_c0", f"C{w}_nw"]
    names += ["S_Ss0", "S_Sl0", "S_Sb4", "S_Sp4", "S_Sb8", "pur_b4", "pur_p4", "pur_b8"]
    names += SEEDER_NAMES + ["isd", "S_Sg", "S_Si4", "z_Ei4", "pur_g", "pur_i4"]
    return names


@torch.no_grad()
def stage2(ih, ix, ia, xs, ys, ts, o, Es, L, fset):
    """as brc.esuav.core.stage2, with the event block replaced by the saliencies relative to the local rate (no E_*,
    no lam) and E_Ei4 replaced by z_Ei4"""
    qs = [C.i32(v) for v in (xs, ys, ts)]
    S = dict(Ss0=C.SHORT0.counts(ih, *qs)[0] - o, Sl0=C.LONG0.counts(ih, *qs)[0] - o, Sb4=C.B4S.counts(ih, *qs)[0] - o,
             Sp4=C.B4P.counts(ih, *qs)[0] - o, Sb8=C.B8.counts(ih, *qs)[0] - o, Sg=C.GATE.counts(ih, *qs)[0] - o,
             Si4=C.BOXI.counts(ih, *qs)[0] - o, Ei4=C.BOXI.counts(ia, *qs)[0] - 1)
    S = {k: v.float() for k, v in S.items()}
    d = {}
    if fset == "c":
        for w, h in C.CFG.items():
            r = h(ix, xs, ys, ts)
            mx = (r["max"] - o).float()
            c0 = (r["c0"] - o).float()
            nw = (C.WIDE[w].counts(ih, *qs)[0] - o).float()
            npx, K = C.HWIN[w]
            mu = (nw + 1.0) * npx / C.NPX_WIDE
            d[f"C{w}_max"] = C.sig(mx, mu, K)
            d[f"C{w}_c0"] = C.sig(c0, mu, 1.0)
            d[f"C{w}_nw"] = C.L1(nw)
    for k in ("Ss0", "Sl0", "Sb4", "Sp4", "Sb8"):
        d["S_" + k] = C.L1(S[k])
    d["pur_b4"] = S["Sb4"] / (Es["nS"].float() + 1)
    d["pur_p4"] = S["Sp4"] / (Es["nP"].float() + 1)
    d["pur_b8"] = S["Sb8"] / (Es["Eb"].float() + 1)
    d.update(e_block_loc(Es, L))
    d["isd"] = o.float()
    d["S_Sg"] = C.L1(S["Sg"])
    d["S_Si4"] = C.L1(S["Si4"])
    d["z_Ei4"] = zsig(S["Ei4"], MU_I4, L["s"])
    d["pur_g"] = S["Sg"] / (Es["Eg"].float() + 1)
    d["pur_i4"] = S["Si4"] / (S["Ei4"] + 1)
    return torch.stack([d[k] for k in head_names(fset)], 1)
