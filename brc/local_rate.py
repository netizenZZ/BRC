"""Local background rate and the seeder features of BRC (torch / numpy; the sensor size is a parameter, so the same code
serves EV-UAV and ES-UAV).

Local rate: events are counted in cells of 8 px x 8 px x 50 ms; the short window spans +-3 bins and the long window
+-10 bins. Two rings at distances of 2 and 4 cells, 8 directions each (a cell outside the sensor is replaced by the
opposite one); each ring takes its 4th smallest count, the smaller of the two rings is taken and divided by
(64 px x window length) to give lambda_loc (events per pixel per second). Border cells smaller than 8 x 8 (on 346 x 260,
the last column is 2 px wide and the last row 4 px high) have their counts scaled by 64 / area before sorting; full
cells have factor 1.0, so on 1280 x 720 the result equals brc.esuav.local_rate.LocalNull. area_norm=False disables the
scaling (only for checks).
Seeder features: 9 saliencies z, in the order and with the names of brc.esuav.local_rate.SEEDER_NAMES."""
import numpy as np
import torch

CELL, BIN = 8, 50
WS, WL = 3, 10
RINGS = (2, 4)
OFFS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
MU = {"Es": 9 * 0.301, "El": 25 * 1.001, "Eg": 25 * 0.051, "nP": 81 * 1.001, "nS": 81 * 0.301, "Eb": 289 * 0.301}   # = brc.design.MU
LMU = {"Es": (MU["Es"], "s"), "Es0": (MU["Es"], "s"), "Eb": (MU["Eb"], "s"), "El": (MU["El"], "l"),
       "El0": (MU["El"], "l"), "nP": (MU["nP"], "l"), "nS": (MU["nS"], "s"), "Eg": (MU["Eg"], "s")}           # = brc.esuav.local_rate.LMU
MU_I4 = 81 * 0.101
EKEYS = ("Es", "Es0", "Eb", "El", "El0", "nP", "nS", "Eg")
SEEDER_NAMES = ["z_" + k for k in EKEYS] + ["z_mov"]
KEEP = [f"C{w}_{k}" for w in ("s", "m", "l") for k in ("max", "c0", "nw")] + \
       ["S_Ss0", "S_Sl0", "S_Sb4", "S_Sp4", "S_Sb8", "pur_b4", "pur_p4", "pur_b8"]
TAIL = ["isd", "S_Sg", "S_Si4", "z_Ei4", "pur_g", "pur_i4"]
HEAD_NAMES = KEEP + SEEDER_NAMES + TAIL                                                                      # = brc.esuav.local_rate.head_names("c")


class LocalNull:
    """local background rate of a stream: the cell counts are built once from all events, then the short- and
    long-window lambda_loc can be queried for any subset of events"""

    @torch.no_grad()
    def __init__(self, x, y, t, W, H, area_norm=True):
        assert int(x.min()) >= 0 and int(y.min()) >= 0 and int(t.min()) >= 0 and int(x.max()) < W and int(y.max()) < H
        dev = x.device
        self.ncx, self.ncy = -(-W // CELL), -(-H // CELL)
        bt = torch.div(t, BIN, rounding_mode="floor").long()
        self.nb = int(bt.max().item()) + 1
        lin = (bt * self.ncy + torch.div(y, CELL, rounding_mode="floor").long()) * self.ncx + torch.div(x, CELL, rounding_mode="floor").long()
        M = torch.bincount(lin, minlength=self.nb * self.ncy * self.ncx).view(self.nb, self.ncy, self.ncx).float()
        wx = torch.full((self.ncx,), float(CELL), device=dev)
        wx[-1] = float(W - CELL * (self.ncx - 1))
        wy = torch.full((self.ncy,), float(CELL), device=dev)
        wy[-1] = float(H - CELL * (self.ncy - 1))
        fac = (CELL * CELL) / (wy[:, None] * wx[None, :]) if area_norm else torch.ones(self.ncy, self.ncx, device=dev)
        self.full_cells = bool((fac == 1.0).all())
        cs = torch.cat([torch.zeros(1, self.ncy, self.ncx, device=dev), M.cumsum(0)], 0)
        ar = torch.arange(self.nb, device=dev)
        self.win = {}
        for nm, w in (("s", WS), ("l", WL)):
            lo, hi = (ar - w).clamp(min=0), (ar + w + 1).clamp(max=self.nb)
            self.win[nm] = ((cs[hi] - cs[lo]) * fac, (hi - lo).float() * (BIN / 1000.0) * (CELL * CELL))
        bt = lin = M = cs = None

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
                    nx = torch.where((nx < 0) | (nx >= self.ncx), cx - dx * r, nx)
                    ny = torch.where((ny < 0) | (ny >= self.ncy), cy - dy * r, ny)
                    vals.append(S[bt, ny, nx])
                v = torch.stack(vals, 1).sort(1).values[:, 3]
                best = v if best is None else torch.minimum(best, v)
            out[nm] = best / den[bt]
        return out


def slog(z):
    return np.sign(z) * np.log1p(np.abs(z))


def zsig(E, mu, lam):
    """E, lam: float32 arrays; same order of operations as brc.design (m = mu * lam; (E - m) / sqrt(m + 1))"""
    m = mu * lam
    return slog((E - m) / np.sqrt(m + 1))


def design1(sh, Lb):
    """the 9 seeder features. sh: first-stage counts (float32); Lb = {"s": short-window rate, "l": long-window rate},
    one value per event (float32)"""
    c = {"z_" + k: zsig(sh[k], mu, Lb[w]) for k, (mu, w) in LMU.items()}
    c["z_mov"] = slog((sh["El"] - sh["El0"]) / np.sqrt(MU["El"] * Lb["l"] + 1))
    return np.column_stack([np.asarray(c[k], np.float32) for k in SEEDER_NAMES]), list(SEEDER_NAMES)
