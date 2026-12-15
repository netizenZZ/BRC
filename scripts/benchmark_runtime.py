"""Runtime of the GPU implementation of BRC (brc.fast_gpu) on the 24 EV-UAV test streams.

The streams are read into memory first. Each stream runs 2 warm-up passes and 5 timed passes; the end-to-end time is
measured with a synchronization only before and after the whole pipeline, and the median of the 5 passes is taken; the
table reports the mean over the streams. A second set of passes synchronizes between the steps and gives the time of
each step (for reference only).
--ref DIR compares the labels of every pass with DIR/<stream>.npz (key "pred"), e.g. the test predictions of
scripts/train_evuav.py or scripts/predict_evuav.py (reference pipeline), and stops on any difference.
Usage: python scripts/benchmark_runtime.py --weights weights/evuav/brc_s0 --out runtime.json [--ref runs/pred_brc_s0/pred/test]"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from brc import stages as L  # noqa: E402
from brc import fast_gpu as F2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ref", default=None)
ap.add_argument("--threads", type=int, default=16)
A = ap.parse_args()
torch.set_grad_enabled(False); torch.set_num_threads(A.threads)
WARM, REPS = 2, 5
seeder = L.load_mlp(os.path.join(A.weights, "seeder.pt")); head = L.load_mlp(os.path.join(A.weights, "judge.pt"))
conf = json.load(open(os.path.join(A.weights, "config.json"))); assert conf["variant"] == "brc"
tau = float(conf["tau"])
files = sorted(f for f in os.listdir(os.path.join(L.DATA, "test")) if f.endswith(".npz"))
rows = {}
for f in files:
    loc = np.ascontiguousarray(np.asarray(np.load(os.path.join(L.DATA, "test", f))["ev_loc"], np.int64))
    ref = np.load(os.path.join(A.ref, f))["pred"] if A.ref else None
    for _ in range(WARM):
        F2.pipeline(loc, seeder, head, tau)
    e2e = []
    for _ in range(REPS):
        torch.cuda.synchronize(); a = time.perf_counter()
        pred, tm, _ = F2.pipeline(loc, seeder, head, tau)
        torch.cuda.synchronize(); e2e.append((time.perf_counter() - a) * 1000.0)
        assert ref is None or np.array_equal(pred, ref), f"{f}: labels differ from {A.ref}"
    segs = [F2.pipeline(loc, seeder, head, tau, timed=True)[1] for _ in range(REPS)]
    seg_keys = tuple(k for k in segs[0] if k != "queries")
    lam0 = float(np.median(np.bincount(loc[:, 1] * 346 + loc[:, 0], minlength=346 * 260)))
    rows[f] = dict(events=int(len(loc)), clean=lam0 == 0.0, e2e_ms=float(np.median(e2e)), runs_ms=e2e,
                   seg_ms={k: float(np.median([s[k] for s in segs])) for k in seg_keys}, queries=segs[0].get("queries"))
    print(f"{f} {len(loc):>7} events, end to end {rows[f]['e2e_ms']:7.2f} ms | steps " + " ".join(f"{k} {rows[f]['seg_ms'][k]:.1f}" for k in seg_keys), flush=True)
summ = {}
for name, sel in (("all", files), ("clean", [f for f in files if rows[f]["clean"]]), ("noisy", [f for f in files if not rows[f]["clean"]])):
    if not sel:
        continue
    summ[name] = dict(e2e_ms=float(np.mean([rows[f]["e2e_ms"] for f in sel])), streams=len(sel),
                      seg_ms={k: float(np.mean([rows[f]["seg_ms"][k] for f in sel])) for k in rows[sel[0]]["seg_ms"]})
print("mean end-to-end time (ms):", {k: round(v["e2e_ms"], 2) for k, v in summ.items()}, flush=True)
json.dump(dict(env=dict(gpu=torch.cuda.get_device_name(0), warm=WARM, reps=REPS, labels_checked=A.ref), summary=summ, rows=rows),
          open(A.out, "w"), indent=1)
