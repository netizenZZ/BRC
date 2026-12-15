"""Convert the released ES-UAV annotations (one label_opint.csv per sequence) to 8-s segments in the EV-UAV layout,
after removing the stuck pixels.

Input: SRC/NNN/label_opint.csv, no header, columns x, y (1-based, 1..1280 / 1..720), polarity (0/1), t (us), label (0/1),
       instance (-1 or 1).
Output (OUT):
  seq/NNN.npz         whole sequence after stuck-pixel removal: x, y (uint16, 0-based), t_us, p, label, inst (0 = background)
  clips_8s/NNN_KK.npz one file per 8-s window [8K s, 8(K+1) s) of the recording clock, EV-UAV layout:
                      ev_loc int64 (N, 3) = x, y, t_ms relative to the window start (0..7999);
                      evs_norm float32 (N, 6) = x / 1280, y / 736, t_us_rel / 8.192e6, p, label, inst
                      (the sensor size is rounded up to a multiple of 32, as EV-UAV 346 x 260 -> 352 x 288)
  meta/NNN.json       counts, removed stuck pixels and their target labels, statistics
Stuck pixels: count > max(10000, 50 x the 99.99th percentile of the counts of the pixels that fire). The annotation blobs
cover some of them, so their target labels are removed with them and counted in meta/NNN.json.
Usage: python scripts/esuav_convert.py 004 007 010 011 012 013 014 015 016 017 --src RAW_DIR --out data/es_uav
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

W, H = 1280, 720
NX, NY = 32 * -(-W // 32), 32 * -(-H // 32)          # 1280, 736
WIN_US = 8_000_000
T_NORM = 8_192_000.0
CHUNK = 20_000_000
COLS = ["x", "y", "p", "t", "l", "i"]
DT = {"x": np.int32, "y": np.int32, "p": np.int8, "t": np.float64, "l": np.int8, "i": np.int16}


def read_chunks(path, usecols=None):
    return pd.read_csv(path, header=None, names=COLS, usecols=usecols, chunksize=CHUNK,
                       dtype={k: v for k, v in DT.items() if usecols is None or k in usecols})


def convert(src, seq, out):
    path = os.path.join(src, seq, "label_opint.csv")
    t0 = time.time()
    # pass 1: per-pixel counts
    cnt = np.zeros(W * H, dtype=np.int64)
    n_raw, lab_raw, bad_xy = 0, 0, 0
    for c in read_chunks(path, ["x", "y", "l"]):
        x, y = c["x"].values - 1, c["y"].values - 1
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        bad_xy += int((~ok).sum())
        cnt += np.bincount(y[ok] * W + x[ok], minlength=W * H)
        n_raw += len(c); lab_raw += int((c["l"].values == 1).sum())
    assert bad_xy == 0, f"{seq}: {bad_xy} events outside 1..{W} x 1..{H}"
    nz = cnt[cnt > 0]
    hot_min = max(10_000, 50 * float(np.percentile(nz, 99.99)))
    hot = cnt > hot_min
    hot_list = [[int(k % W), int(k // W), int(cnt[k])] for k in np.flatnonzero(hot)]
    print(f"[{seq}] {n_raw / 1e6:.1f}M events, {len(hot_list)} stuck pixels ({sum(h[2] for h in hot_list) / 1e6:.1f}M)", flush=True)
    # pass 2: drop stuck pixels, convert
    parts = {k: [] for k in ("x", "y", "t", "p", "l", "i")}
    lab_hot, last_t, nonmono = 0, -1, 0
    hot_tg = np.zeros(W * H, dtype=np.int64)
    for c in read_chunks(path):
        x = (c["x"].values - 1).astype(np.int32); y = (c["y"].values - 1).astype(np.int32)
        keep = ~hot[y * W + x]
        drop_tg = (~keep) & (c["l"].values == 1)
        lab_hot += int(drop_tg.sum())
        if drop_tg.any():
            hot_tg += np.bincount(y[drop_tg] * W + x[drop_tg], minlength=W * H)
        t = np.rint(c["t"].values).astype(np.int64)
        assert np.allclose(t, c["t"].values), "non-integer timestamps"
        nonmono += int((np.diff(np.concatenate([[last_t], t])) < 0).sum()); last_t = int(t[-1])
        parts["x"].append(x[keep].astype(np.uint16)); parts["y"].append(y[keep].astype(np.uint16))
        parts["t"].append(t[keep]); parts["p"].append(c["p"].values[keep].astype(np.uint8))
        parts["l"].append(c["l"].values[keep].astype(np.uint8))
        i = c["i"].values[keep].astype(np.int16); i[i < 0] = 0; parts["i"].append(i)
    assert nonmono == 0, f"{seq}: timestamps not sorted"
    hot_list = [h + [int(hot_tg[h[1] * W + h[0]])] for h in hot_list]
    x, y, t, p, l, inst = (np.concatenate(parts[k]) for k in ("x", "y", "t", "p", "l", "i"))
    assert int(l.sum()) == lab_raw - lab_hot and len(x) == n_raw - sum(h[2] for h in hot_list)
    os.makedirs(os.path.join(out, "seq"), exist_ok=True)
    np.savez_compressed(os.path.join(out, "seq", f"{seq}.npz"), x=x, y=y, t_us=t, p=p, label=l, inst=inst)
    # 8-s segments in the EV-UAV layout
    os.makedirs(os.path.join(out, "clips_8s"), exist_ok=True)
    win = t // WIN_US
    bounds = np.searchsorted(win, np.arange(win[0], win[-1] + 2))
    clips = []
    for k, (a, b) in zip(range(int(win[0]), int(win[-1]) + 1), zip(bounds[:-1], bounds[1:])):
        if b <= a:
            continue
        trel = t[a:b] - k * WIN_US
        ev_loc = np.stack([x[a:b], y[a:b], trel // 1000], 1).astype(np.int64)
        evs_norm = np.stack([x[a:b] / NX, y[a:b] / NY, trel / T_NORM, p[a:b], l[a:b], inst[a:b]], 1).astype(np.float32)
        name = f"{seq}_{k:02d}"
        np.savez_compressed(os.path.join(out, "clips_8s", name + ".npz"), ev_loc=ev_loc, evs_norm=evs_norm)
        clips.append({"clip": name, "start_s": k * 8, "events": int(b - a), "target": int(l[a:b].sum())})
    dur = (t[-1] - t[0]) / 1e6
    meta = {"sequence": seq, "raw_events": n_raw, "raw_target_events": lab_raw,
            "stuck_pixel_rule": f"count > max(10000, 50 x P99.99 of the counts of firing pixels) = {hot_min:.0f}",
            "stuck_pixels_removed": hot_list, "stuck_pixels_fields": ["x", "y", "events", "target_events"],
            "events_kept": int(len(x)), "target_events_on_stuck_pixels": lab_hot, "target_events_kept": int(l.sum()),
            "duration_s": dur, "clips_8s": clips, "normalization": {"NX": NX, "NY": NY, "T_NORM_us": T_NORM}}
    os.makedirs(os.path.join(out, "meta"), exist_ok=True)
    json.dump(meta, open(os.path.join(out, "meta", f"{seq}.json"), "w"), indent=1)
    print(f"[{seq}] kept {len(x) / 1e6:.2f}M events, {len(clips)} segments, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sequences", nargs="+")
    ap.add_argument("--src", required=True, help="directory with NNN/label_opint.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for s in a.sequences:
        convert(a.src, s, a.out)
