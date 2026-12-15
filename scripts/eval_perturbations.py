"""Robustness of trained pipelines on perturbed EV-UAV test streams (brc.perturb), 16 settings:
  none (all 24 streams); noise 0.25, 0.5, 1, 2, 4 and thinning 0.5, 0.25 (the 21 clean streams, whose stream-level rate
  is zero); replay speed 0.33, 0.5, 2, 3 (all streams); held-out hot, ramp, burst, patch (clean streams).
The first-stage counts of each perturbed stream are computed once and shared by all pipelines; there is no gate and no
support rule; tau is taken from each config.json. The stream-level rate of the clean streams is zero, so V2 and V3 see
the same input there as BRC sees without noise.
Usage: python scripts/eval_perturbations.py OUT.json WEIGHTS_DIR1 [WEIGHTS_DIR2 ...] [--smoke]
(--smoke: the first 2 streams of 4 settings)"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from brc import design as D  # noqa: E402
from brc import event_counts  # noqa: E402
from brc import features as B  # noqa: E402
from brc import stages as L  # noqa: E402
from brc.perturb import HELDOUT, noise, speed, thin  # noqa: E402

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
SMOKE = "--smoke" in sys.argv
OUTF, WDIRS = ARGS[0], ARGS[1:]


def pipe(d):
    r = json.load(open(os.path.join(d, "config.json")))
    return dict(name=os.path.basename(os.path.normpath(d)), bg=r["background"], seeder=L.load_mlp(os.path.join(d, "seeder.pt")),
                head=L.load_mlp(os.path.join(d, "judge.pt")), tau=float(r["tau"]), f1=r["features_seeder"], f2=r["features_judge"])


@torch.no_grad()
def stream_rate(f):
    loc = np.ascontiguousarray(np.asarray(np.load(os.path.join(L.DATA, "test", f))["ev_loc"], np.int64))
    x, y, t = (torch.from_numpy(np.ascontiguousarray(loc[:, j])).cuda() for j in range(3))
    return event_counts.lam_gpu(x, y, t)


def main():
    PIPES = [pipe(d) for d in WDIRS]
    L.log("pipelines: " + ", ".join(p["name"] for p in PIPES))
    files = sorted(f for f in os.listdir(os.path.join(L.DATA, "test")) if f.endswith(".npz"))
    lam0 = {f: stream_rate(f) for f in files}
    clean = [f for f in files if lam0[f] == 0.0]
    assert len(clean) == 21 or len(files) != 24, len(clean)
    SETS = [("none", 1.0, files)] + [("noise", v, clean) for v in (0.25, 0.5, 1.0, 2.0, 4.0)] + [("thin", v, clean) for v in (0.5, 0.25)] + \
           [("speed", v, files) for v in (0.33, 0.5, 2.0, 3.0)] + [(k, 1.0, clean) for k in HELDOUT]
    if SMOKE:
        SETS = [("none", 1.0, files[:2]), ("noise", 4.0, clean[:2]), ("speed", 3.0, files[:2]), ("patch", 1.0, clean[:2])]
    out = {}
    for kind, v, fl in SETS:
        key = f"{kind}_{v}"
        acc = {p["name"]: dict(final=[0, 0, 0], seeds=[0, 0, 0], inj_fp=0) for p in PIPES}; ninj = 0
        for f in fl:
            z = np.load(os.path.join(L.DATA, "test", f)); loc0, en0 = z["ev_loc"], z["evs_norm"]; inj = None
            if kind == "noise":
                loc, evs, inj = noise(loc0, en0, f, v, 0.5)
            elif kind == "thin":
                loc, evs, _ = thin(loc0, en0, f, v)
            elif kind == "speed":
                loc, evs, _ = speed(loc0, en0, v)
            elif kind in HELDOUT:
                loc, evs, inj = HELDOUT[kind](loc0, en0, f)
            else:
                loc, evs = loc0, en0
            loc = np.ascontiguousarray(np.asarray(loc, np.int64)); pos = evs[:, 4] == 1
            inj = np.zeros(len(loc), bool) if inj is None else inj; ninj += int(inj.sum())
            xyt, sh, lam = L.stage1(loc)
            bgs = {p["bg"] for p in PIPES}
            Lb = {k: B.bg(sh, xyt, k) for k in bgs if k is not None}
            X1 = {k: (D.design(sh, None, None, "eonly") if k is None else B.design1(sh, Lb[k])) for k in bgs}
            for p in PIPES:
                Xa, na = X1[p["bg"]]; assert na == p["f1"], p["name"]
                hi = L.mlp_prob(p["seeder"], Xa) >= L.THETA
                rn, hh = L.stage2(xyt, hi)
                X2, n2 = D.design(sh, rn, hh, "c") if p["bg"] is None else B.design2(sh, rn, hh, Lb[p["bg"]])
                assert n2 == p["f2"], p["name"]
                pred = L.mlp_prob(p["head"], X2) >= p["tau"]
                c = L.counts(pred, pos); cs = L.counts(hi, pos); a = acc[p["name"]]
                a["final"] = [u + w for u, w in zip(a["final"], c)]; a["seeds"] = [u + w for u, w in zip(a["seeds"], cs)]
                a["inj_fp"] += int((pred & inj).sum())
                X2 = rn = hh = None
            X1 = Lb = sh = xyt = None
        rec = dict(kind=kind, value=v, streams=len(fl), injected=ninj,
                   pipes={k: dict(counts=a["final"], IoU=L.iou(a["final"]), seed_counts=a["seeds"], seed_IoU=L.iou(a["seeds"]),
                                  injected_fp=a["inj_fp"]) for k, a in acc.items()})
        out[key] = rec
        L.log(f"{key:<11} " + " | ".join(f"{k} {r['IoU']:6.2f}" for k, r in rec["pipes"].items()))
        json.dump(out, open(OUTF, "w"), indent=1)
    L.log("done")


if __name__ == "__main__":
    main()
