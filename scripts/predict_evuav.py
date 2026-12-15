"""Label the events of EV-UAV streams with trained weights (a folder written by scripts/train_evuav.py or one of
weights/evuav/*): seeder.pt, judge.pt, and config.json (variant, theta, tau).

  reference pipeline (default): brc.stages + brc.features / brc.design, the code used in training;
  --fast: the GPU implementation brc.fast_gpu (BRC only), the one timed in the paper.
Usage: python scripts/predict_evuav.py --weights weights/evuav/brc_s0 --out runs/pred_brc_s0 [--split test] [--fast]
Output: OUT/pred/<split>/<stream>.npz (key "pred"), OUT/counts.json (TP, FP, FN, and IoU over the split)."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from brc import design as D  # noqa: E402
from brc import features as B  # noqa: E402
from brc import stages as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--split", default="test", choices=("train", "val", "test"))
ap.add_argument("--fast", action="store_true")
A = ap.parse_args()
CONF = json.load(open(os.path.join(A.weights, "config.json")))
BG, TAU = CONF["background"], float(CONF["tau"])
SEEDER = L.load_mlp(os.path.join(A.weights, "seeder.pt"))
JUDGE = L.load_mlp(os.path.join(A.weights, "judge.pt"))
if A.fast:
    assert CONF["variant"] in ("brc",) and BG == "local", "--fast implements BRC only"
    from brc import fast_gpu  # noqa: E402


def label(loc):
    """boolean label of every event and the stream-level rate"""
    if A.fast:
        pred, _, _ = fast_gpu.pipeline(loc, SEEDER, JUDGE, TAU)
        return pred, None
    xyt, sh, lam = L.stage1(loc)
    if BG is None:
        X1, n1 = D.design(sh, None, None, "eonly")
    else:
        Lb = B.bg(sh, xyt, BG)
        X1, n1 = B.design1(sh, Lb)
    assert n1 == CONF["features_seeder"]
    hi = L.mlp_prob(SEEDER, X1) >= L.THETA
    rn, hh = L.stage2(xyt, hi)
    X2, n2 = D.design(sh, rn, hh, "c") if BG is None else B.design2(sh, rn, hh, Lb)
    assert n2 == CONF["features_judge"]
    return L.mlp_prob(JUDGE, X2) >= TAU, lam


def main():
    pdir = os.path.join(A.out, "pred", A.split)
    os.makedirs(pdir, exist_ok=True)
    files = sorted(f for f in os.listdir(os.path.join(L.DATA, A.split)) if f.endswith(".npz"))
    acc, rows = [0, 0, 0], {}
    for f in files:
        z = np.load(os.path.join(L.DATA, A.split, f))
        loc = np.ascontiguousarray(np.asarray(z["ev_loc"], np.int64)); y = z["evs_norm"][:, 4] == 1
        pred, lam = label(loc)
        c = L.counts(pred, y); acc = [a + b for a, b in zip(acc, c)]
        rows[f] = dict(events=int(len(loc)), counts=c, IoU=L.iou(c))
        np.savez(os.path.join(pdir, f), pred=pred)
        L.log(f"{f}: {len(loc)} events, TP/FP/FN {c}")
    res = dict(weights=A.weights, split=A.split, fast=A.fast, tau=TAU, counts=acc, IoU=L.iou(acc), streams=rows)
    json.dump(res, open(os.path.join(A.out, "counts.json"), "w"), indent=1)
    L.log(f"{A.split}: TP/FP/FN {acc}, event IoU {L.iou(acc)}")


if __name__ == "__main__":
    main()
