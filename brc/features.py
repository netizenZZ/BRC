"""Background references and the two feature stages of BRC and its variants on EV-UAV.

Background Lb = {"s": short window, "l": long window}, one value per event:
  local   the local rate (brc.local_rate.LocalNull, built on all events of the stream, 346 x 260): BRC;
  stream  the stream-level rate lam of brc.stages.stage1 for both windows: variant V3.
Seeder (9 features): brc.local_rate.design1.
Judge (32 features): the 22 columns of the judge of V2 (brc.design, fset "c") that do not depend on the background,
taken from the same design, plus the 9 saliencies of design1 and z_Ei4 (mu = 81 x 0.101, short window), in the order of
brc.local_rate.HEAD_NAMES."""
import numpy as np

from brc import design as D
from brc import local_rate as R
from brc import stages as L

assert D.MU == R.MU


def bg(sh, xyt, kind):
    if kind == "stream":
        return {"s": sh["lam"], "l": sh["lam"]}
    assert kind == "local", kind
    x, y, t = xyt
    o = R.LocalNull(x, y, t, L.W, L.H).lams(x, y, t)
    return {k: v.float().cpu().numpy() for k, v in o.items()}


def design1(sh, Lb):
    return R.design1(sh, Lb)


def design2(sh, rn, hh, Lb):
    X39, n39 = D.design(sh, rn, hh, "c")
    assert len(n39) == 39 and all(k in n39 for k in R.KEEP + ["isd", "S_Sg", "S_Si4", "pur_g", "pur_i4"]), n39
    col = {k: X39[:, j] for j, k in enumerate(n39)}
    z, zn = R.design1(sh, Lb)
    col.update({k: z[:, j] for j, k in enumerate(zn)})                 # replaces the same-named z of V2 (relative to lam)
    col["z_Ei4"] = np.asarray(R.zsig(rn["Ei4"], R.MU_I4, Lb["s"]), np.float32)
    return np.column_stack([col[k] for k in R.HEAD_NAMES]), list(R.HEAD_NAMES)
