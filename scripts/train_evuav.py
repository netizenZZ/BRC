"""Train BRC (or a variant) on EV-UAV, choose tau on val, and label test once.

Variants (--variant) and training copies (--copies):
  brc  saliencies relative to the local rate (brc.features, background "local"); 9 seeder and 32 judge features;
  v3   the same saliencies relative to the stream-level rate (background "stream");
  v2   raw counts and the stream-level rate (brc.design: fset "eonly" for the seeder, 16 features; "c" for the judge, 39);
  --copies all    orig, n0.25, n0.5, n1, k0.5 (BRC, V2, V3);   --copies orig   original streams only (V4 = BRC, V1 = V2).
Steps:
  1. every train stream x copy (brc.stages.make_version): first-stage features -> seeder (weighted BCE, natural ratio);
  2. the same streams and copies: seeder scores -> seeds (>= theta = 0.9) -> second-stage features -> judge (weighted,
     class-balanced BCE). Both stages use the same rows and weights (brc.stages.rows_weights);
  3. the same copies of the val streams (other random seeds): tau maximizes the event IoU averaged over the copies;
     tau_orig (chosen on the original val streams only) is also recorded;
  4. the original test streams are labelled once.
--seed S sets the initialization and batch order of both MLPs; the training rows do not depend on it.

Usage: python scripts/train_evuav.py --out runs/brc_s0 [--variant brc|v3|v2] [--copies all|orig] [--seed S] [--smoke]
Output: seeder.pt, judge.pt, config.json (variant, theta, tau, feature names), result.json, pred/test/<stream>.npz (key
"pred": boolean label of every event, in the order of ev_loc), seeds/test/<stream>.npy (np.packbits of the seed mask)."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from brc import design as D  # noqa: E402
from brc import features as B  # noqa: E402
from brc import stages as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--variant", choices=("brc", "v3", "v2"), default="brc")
ap.add_argument("--copies", choices=("all", "orig"), default="all")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--smoke", action="store_true", help="3 train and 2 val / test streams, 1 epoch")
A = ap.parse_args()
VERS = list(L.VERSIONS) if A.copies == "all" else ["orig"]
BG = {"brc": "local", "v3": "stream", "v2": None}[A.variant]
SMOKE, SEED, OUT = A.smoke, A.seed, A.out
EPOCHS = 1 if SMOKE else 6


def files_of(split):
    fs = sorted(f for f in os.listdir(os.path.join(L.DATA, split)) if f.endswith(".npz"))
    return fs[:3 if split == "train" else 2] if SMOKE else fs


def load(split, f):
    z = np.load(os.path.join(L.DATA, split, f))
    return np.asarray(z["ev_loc"], np.int64), z["evs_norm"][:, 4] == 1


def row_seed(f, v):
    return 40_000_000 + 10_000 * L.VER_ID[v] + L.stream_no(f)


def run_stream(loc, seeder, head=None):
    """one stream from scratch: background, first-stage features, seeds, second-stage features (seeder None: first stage only)"""
    xyt, sh, lam = L.stage1(loc)
    if BG is None:
        X1, n1 = D.design(sh, None, None, "eonly")
    else:
        Lb = B.bg(sh, xyt, BG)
        X1, n1 = B.design1(sh, Lb)
    if seeder is None:
        return X1, n1, None, None, None, lam
    hi = L.mlp_prob(seeder, X1) >= L.THETA
    rn, hh = L.stage2(xyt, hi)
    X2, n2 = D.design(sh, rn, hh, "c") if BG is None else B.design2(sh, rn, hh, Lb)
    p2 = L.mlp_prob(head, X2) if head is not None else None
    return X1, n1, X2, n2, (hi, p2), lam


def build(stage, seeder=None):
    Xs, ys, ws, cnt = [], [], [], {}
    for f in files_of("train"):
        loc0, y0 = load("train", f)
        for v in VERS:
            loc, y, inj = L.make_version(loc0, y0, f, v, "train")
            X1, n1, X2, n2, _, lam = run_stream(loc, seeder if stage == 2 else None)
            X, names = (X1, n1) if stage == 1 else (X2, n2)
            idx, w = L.rows_weights(inj, row_seed(f, v))
            Xs.append(X[idx]); ys.append(y[idx]); ws.append(w)
            c = cnt.setdefault(v, dict(events=0, injected=0, rows=0, weight=0.0, pos=0))
            c["events"] += len(loc); c["injected"] += int(inj.sum()); c["rows"] += len(idx); c["weight"] += float(w.sum()); c["pos"] += int(y.sum())
            X1 = X2 = None
            torch.cuda.empty_cache()
    L.log(f"stage {stage} training rows: " + json.dumps(cnt))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws), names, cnt


def main():
    res = dict(variant=A.variant, copies=A.copies, versions=VERS, background=BG, seed=SEED, smoke=SMOKE)
    L.log(f"{A.variant}, copies {VERS}, MLP seed {SEED} -> {OUT}")
    X1, y1, w1, names1, cnt1 = build(1)
    seeder, info1 = L.train_mlp_w(X1, y1, w1, os.path.join(OUT, "seeder.pt"), bal=False, seed=SEED, epochs=EPOCHS)
    X1 = y1 = w1 = None
    res.update(features_seeder=names1, seeder_info=info1, rows_seeder=cnt1)
    X2, y2, w2, names2, cnt2 = build(2, seeder)
    assert cnt2 == cnt1
    head, info2 = L.train_mlp_w(X2, y2, w2, os.path.join(OUT, "judge.pt"), bal=True, seed=SEED, epochs=EPOCHS)
    X2 = y2 = w2 = None
    res.update(features_judge=names2, judge_info=info2, rows_judge=cnt2)
    curves, vseed = {}, {}
    for v in VERS:
        P, Y, sc = [], [], [0, 0, 0]
        for f in files_of("val"):
            loc0, y0 = load("val", f); loc, y, _ = L.make_version(loc0, y0, f, v, "val")
            _, _, _, _, (hi, p2), _ = run_stream(loc, seeder, head)
            P.append(p2); Y.append(y); c = L.counts(hi, y); sc = [a + b for a, b in zip(sc, c)]
        P = np.concatenate(P); Y = np.concatenate(Y)
        curves[v] = [L.iou(L.counts(P >= g, Y)) for g in L.GRID]; vseed[v] = dict(counts=sc, IoU=L.iou(sc))
        L.log(f"val {v}: {len(Y)} events, seed IoU {vseed[v]['IoU']}, best tau of this copy {L.GRID[int(np.argmax(curves[v]))]} IoU {max(curves[v])}")
    mean = np.mean([curves[v] for v in VERS], axis=0)
    tau = float(L.GRID[int(np.argmax(mean))]); tau_o = float(L.GRID[int(np.argmax(curves["orig"]))])
    res.update(tau=tau, tau_orig=tau_o, val_mean_at_tau=round(float(mean.max()), 3),
               val_at_tau={v: curves[v][int(np.argmax(mean))] for v in VERS}, val_seed=vseed,
               val_curves={v: dict(zip(map(str, L.GRID), curves[v])) for v in VERS})
    L.log(f"tau = {tau} (mean over the copies {mean.max():.3f}); tau_orig = {tau_o}")
    json.dump(dict(variant=A.variant, copies=A.copies, background=BG, seed=SEED, theta=L.THETA, tau=tau, tau_orig=tau_o,
                   features_seeder=names1, features_judge=names2), open(os.path.join(OUT, "config.json"), "w"), indent=1)
    acc = {k: [0, 0, 0] for k in ("all", "clean", "noise", "all_tau_orig", "seeds")}; rows = {}
    for d in ("pred/test", "seeds/test"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    for f in files_of("test"):
        loc, y = load("test", f)
        _, _, _, _, (hi, p2), lam = run_stream(loc, seeder, head)
        pred = p2 >= tau; c = L.counts(pred, y); co = L.counts(p2 >= tau_o, y); cs = L.counts(hi, y)
        for k, cc in (("all", c), ("clean" if lam == 0 else "noise", c), ("all_tau_orig", co), ("seeds", cs)):
            acc[k] = [a + b for a, b in zip(acc[k], cc)]
        rows[f] = dict(lam=round(lam, 4), final=c, seeds=cs)
        np.savez(os.path.join(OUT, "pred", "test", f), pred=pred); np.save(os.path.join(OUT, "seeds", "test", f[:-4] + ".npy"), np.packbits(hi))
    res["test"] = {k: dict(counts=c, IoU=L.iou(c)) for k, c in acc.items()}; res["test_rows"] = rows
    L.log("test: " + json.dumps(res["test"]))
    json.dump(res, open(os.path.join(OUT, "result.json"), "w"), indent=1)
    L.log("done")


if __name__ == "__main__":
    main()
