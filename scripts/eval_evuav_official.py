"""Official EV-UAV test metrics (utils/eval.py of the EV-UAV repository, BRC_EVUAV_REPO) of predicted labels.

Each prediction folder holds <stream>.npz with key "pred" (boolean, one per event in the order of ev_loc), as written by
scripts/train_evuav.py (OUT/pred/test) or scripts/predict_evuav.py (OUT/pred/test).
Usage: python scripts/eval_evuav_official.py OUT.json PRED_DIR1 [PRED_DIR2 ...] [--allow-partial]
(--allow-partial evaluates only the streams that have a prediction; for smoke tests)"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from brc import paths  # noqa: E402

REPO, DATA = os.path.abspath(paths.EVUAV_REPO), paths.EVUAV
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
PART = "--allow-partial" in sys.argv
OUTJ, RUNS = ARGS[0], ARGS[1:]
sys.argv = [sys.argv[0], "--config", os.path.join(REPO, "configs", "evisseg_evuav.yaml")]
sys.path.insert(0, REPO)
from configs.configs import cfg  # noqa: E402
from utils.eval import evalute  # noqa: E402

files = sorted(f for f in os.listdir(os.path.join(DATA, "test")) if f.endswith(".npz"))
GT = []
for f in files:
    e = np.load(os.path.join(DATA, "test", f))
    loc, ev = e["ev_loc"], e["evs_norm"]
    GT.append((f, loc.astype(np.int64), ev[:, 4] == 1, ev[:, 5].astype(np.float64)))

out = {}
for pdir in RUNS:
    have = [g for g in GT if os.path.exists(os.path.join(pdir, g[0]))]
    assert PART or len(have) == len(GT), f"{pdir}: predictions for {len(have)}/{len(GT)} streams"
    ev = evalute(cfg)
    tp = fp = 0
    for k, (f, loc, pos, inst) in enumerate(have):
        pred = np.load(os.path.join(pdir, f))["pred"].astype(bool)
        assert len(pred) == len(pos), f"{pdir} {f}: {len(pred)} labels for {len(pos)} events"
        preds = torch.tensor(pred.astype(np.float32)); label = torch.tensor(pos.astype(np.float32))
        locs = torch.tensor(np.column_stack([np.zeros(len(pos)), loc[:, 0], loc[:, 1], loc[:, 2]]), dtype=torch.float32)
        ev.matches[str(k)] = {"seg_pred": preds.clone(), "seg_gt": label}
        ev.roc_update(locs[:, 3], preds.clone(), inst, label, locs)
        tp += int((pred & pos).sum()); fp += int((pred & ~pos).sum())
    pd_, fa = ev.cal_roc()
    out[pdir] = dict(streams=len(have), IoU=round(100 * ev.evaluate_semantic_segmantation_miou().item(), 2),
                     ACC=round(100 * ev.evaluate_semantic_segmantation_accuracy().item(), 2),
                     Pd=round(100 * float(pd_), 2), Fa_1e4=round(1e4 * float(fa), 3),
                     precision=round(100 * tp / max(tp + fp, 1), 2))
    print(f"{pdir:<40}", json.dumps(out[pdir]), flush=True)
json.dump(out, open(OUTJ, "w"), indent=1)
