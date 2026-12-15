"""Ten-fold ES-UAV summary of BRC and V2 from the result.json files of scripts/run_esuav_fold.py.

Means over the ten folds (event IoU, ACC, precision, Pd, Fa x 1e6), over folds 1-5 and 6-10, and the IoU of three scene
groups: bursts 012/016/017, clutter without bursts 004/007/015, sky 010/011/013/014.
Usage: python scripts/summarize_esuav.py [ROOT]   (ROOT default runs/esuav, folders <variant>_f<F>_s0) -> ROOT/summary.json"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from brc import paths  # noqa: E402

M = sys.argv[1] if len(sys.argv) > 1 else os.path.join(paths.RUNS, "esuav")
FOLDS = {1: "012", 2: "016", 3: "017", 4: "015", 5: "013", 6: "004", 7: "007", 8: "010", 9: "011", 10: "014"}
GROUPS = {"bursts": ["012", "016", "017"], "clutter": ["004", "007", "015"], "sky": ["010", "011", "013", "014"]}
KEYS = ("IoU", "ACC", "precision", "Pd", "Fa_e6")


def ours(variant, F):
    p = f"{M}/{variant}_f{F}_s0/result.json"
    if not os.path.exists(p):
        return None
    r = json.load(open(p)); assert r["test_seq"] == FOLDS[F], (p, r["test_seq"])
    return {k: r["test"][k] for k in KEYS}


out = {"folds": FOLDS, "groups": GROUPS}
for name, variant in (("BRC", "brc"), ("V2", "v2")):
    rows = {F: ours(variant, F) for F in FOLDS}
    rows = {F: v for F, v in rows.items() if v is not None}
    done = sorted(rows)

    def mean(fs, k):
        v = [rows[F][k] for F in fs if F in rows]
        return round(float(np.mean(v)), 2 if k != "Fa_e6" else 3) if len(v) == len(fs) else None
    seq_of = {FOLDS[F]: F for F in FOLDS}
    res = dict(done=done, per_fold={F: rows[F] for F in done},
               ten={k: mean(list(FOLDS), k) for k in KEYS}, folds1_5={k: mean([1, 2, 3, 4, 5], k) for k in KEYS},
               folds6_10={k: mean([6, 7, 8, 9, 10], k) for k in KEYS},
               groups={g: mean([seq_of[s] for s in ss], "IoU") for g, ss in GROUPS.items()},
               median_ten=round(float(np.median([rows[F]["IoU"] for F in FOLDS])), 2) if len(done) == 10 else None)
    out[name] = res
    print(f"== {name}: folds done {done}")
    print("   IoU per fold:", {FOLDS[F]: rows[F]["IoU"] for F in done})
    print("   ten-fold mean:", res["ten"], "| median", res["median_ten"])
    print("   groups (IoU):", res["groups"], "| folds 1-5 IoU", res["folds1_5"]["IoU"], "| folds 6-10 IoU", res["folds6_10"]["IoU"])
json.dump(out, open(f"{M}/summary.json", "w"), indent=1)
