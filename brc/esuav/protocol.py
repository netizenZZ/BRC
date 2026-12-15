"""ES-UAV protocol: data, the ten folds, and the metrics.

Data: the 8-s segments written by scripts/esuav_convert.py (BRC_ESUAV_CLIPS/NNN_KK.npz, EV-UAV layout: ev_loc = x, y, t
in ms within the segment; evs_norm columns 4 and 5 = target label and instance id). The random streams of the training
copies are seeded with the index of a segment in the sorted list of all 83 segments, so the folder must hold all of them.
Folds: each of the ten sequences 012, 016, 017, 015, 013, 004, 007, 010, 011, 014 is the test sequence of one fold
(folds 1-10). Sequence 004 is the validation sequence (choice of tau), except in fold 6, where 004 is tested and 007
validates. All other segments train.
Metrics (frame_stats, summarize): event IoU, ACC (recall), precision, Pd (fraction of the target instances of each
50-ms frame whose events are classified with a correct fraction of at least 1e-4), and Fa (8-connected false-positive
components per frame, divided by 1280 x 720, x 1e6)."""
import os

import cv2
import numpy as np

from brc import paths

D = paths.ESUAV_CLIPS
FOLDS = {1: "012", 2: "016", 3: "017", 4: "015", 5: "013", 6: "004", 7: "007", 8: "010", 9: "011", 10: "014"}
VAL_OF = {F: ("007" if FOLDS[F] == "004" else "004") for F in FOLDS}
CLIPS = sorted(f[:-4] for f in os.listdir(D) if f.endswith(".npz")) if os.path.isdir(D) else []
CAP, CH = 10_000_000, 4_000_000
GRID = np.round(np.r_[np.arange(0.02, 0.98, 0.01), np.arange(0.98, 0.9995, 0.001)], 3)


def clips_of(F, role):
    v = VAL_OF[F]
    if role == "train":
        return [c for c in CLIPS if c[:3] not in (FOLDS[F], v)]
    return [c for c in CLIPS if c[:3] == (v if role == "val" else FOLDS[F])]


def load(name):
    e = np.load(f"{D}/{name}.npz")
    return np.ascontiguousarray(np.asarray(e["ev_loc"], np.int64)), e["evs_norm"]


def n_events(name):
    return int(np.load(f"{D}/{name}.npz")["ev_loc"].shape[0])


# ---------------- metrics ----------------
W, H, DT, CT = 1280, 720, 50, 1e-4
MASK = np.zeros((H + 16, W), np.uint8)


def frame_stats(t, x, y, pred, pos, inst):
    valid = (t % DT) != 0
    fr = t // DT
    nfr = int((t.max() - t.min()) / DT)
    objs = correct = comps = 0
    m = valid & (inst != 0)
    if m.any():
        k = fr[m].astype(np.int64) * (int(inst.max()) + 1) + inst[m]
        u, inv = np.unique(k, return_inverse=True)
        nc = np.bincount(inv, weights=(pred[m] == pos[m]).astype(np.float64), minlength=len(u))
        ls = np.bincount(inv, weights=pos[m].astype(np.float64), minlength=len(u))
        with np.errstate(divide="ignore", invalid="ignore"):
            ok = (nc / ls) >= CT
        objs, correct = len(u), int(ok.sum())
    fe = np.flatnonzero(valid & ~pos & pred)
    if len(fe):
        order = np.argsort(fr[fe], kind="stable")
        fe = fe[order]
        ff = fr[fe]
        cuts = np.flatnonzero(np.diff(ff)) + 1
        for seg in np.split(fe, cuts):
            MASK[:] = 0
            MASK[y[seg], x[seg]] = 1
            comps += cv2.connectedComponents(MASK, connectivity=8)[0] - 1
    return nfr, objs, correct, comps


def new():
    return dict(tp=0, fp=0, fn=0, frames=0, objs=0, correct=0, comps=0, events=0, targets=0)


def add(a, pred, pos, st):
    a["tp"] += int((pred & pos).sum())
    a["fp"] += int((pred & ~pos).sum())
    a["fn"] += int((~pred & pos).sum())
    a["events"] += len(pos)
    a["targets"] += int(pos.sum())
    a["frames"] += st[0]
    a["objs"] += st[1]
    a["correct"] += st[2]
    a["comps"] += st[3]


def summarize(a):
    tp, fp, fn = a["tp"], a["fp"], a["fn"]
    return dict(IoU=round(100 * tp / max(tp + fp + fn, 1), 2), ACC=round(100 * tp / max(tp + fn, 1), 2),
                precision=round(100 * tp / max(tp + fp, 1), 2), Pd=round(100 * a["correct"] / max(a["objs"], 1), 2),
                Fa_e6=round(1e6 * a["comps"] / max(a["frames"] * W * H, 1), 3), TP=tp, FP=fp, FN=fn,
                events=a["events"], targets=a["targets"])


def iou2(tp, fp, fn):
    return round(100 * tp / max(tp + fp + fn, 1), 2)
