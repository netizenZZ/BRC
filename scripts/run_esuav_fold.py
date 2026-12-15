"""Train and test one fold of the ES-UAV protocol (brc.esuav.protocol) with the EV-UAV recipe.

  brc  features relative to the local rate (brc.esuav.local_rate): 9 seeder features, 32 judge features;
  v2   raw counts and the stream-level rate (brc.esuav.core): 16 and 39 features.
Every event may become a seed and the judge scores every event. Training copies orig, n0.25, n0.5, n1, k0.5 (noise and
thinning as brc.stages.make_version at 1280 x 720, seeded with the segment index); row weights as
brc.stages.rows_weights; both stages use the same training rows; MLPs as brc.stages.train_mlp_w (natural class ratio for
the seeder, class-balanced judge); theta = 0.9; tau maximizes the IoU averaged over the five copies of the validation
sequence; the test sequence is labelled once.
Memory only: the rows chosen by rows_weights are subsampled uniformly with one rate so that about CAP = 10 million rows
are expected.

Usage:
  python scripts/run_esuav_fold.py --fold F [--variant brc|v2] [--seed S] [--out DIR] [--smoke]
  python scripts/run_esuav_fold.py --fold F --weights weights/esuav/brc_f<F>     (test only, released weights and tau)
Output DIR (default runs/esuav/<variant>_f<F>_s<S>): seeder.pt, judge.pt, config.json, result.json, pred/<segment>.npy
(np.packbits of the labels)."""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brc.esuav import core as C  # noqa: E402  (first: sets the sensor size)
from brc.esuav import local_rate as LC  # noqa: E402
from brc.esuav import protocol as NM  # noqa: E402
from brc import paths  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--variant", choices=("brc", "v2"), default="brc")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None)
ap.add_argument("--weights", default=None, help="folder with seeder.pt, judge.pt, config.json: test only")
ap.add_argument("--smoke", action="store_true", help="2 training segments, 1 validation and 1 test segment, 1 epoch")
A = ap.parse_args()
FOLD, SMOKE, SEED = A.fold, A.smoke, A.seed
if A.weights:
    CONF = json.load(open(os.path.join(A.weights, "config.json")))
    A.variant = CONF["variant"]
CFG = A.variant
assert FOLD in NM.FOLDS
assert len(NM.CLIPS) == 83 or SMOKE, f"{NM.D}: {len(NM.CLIPS)} segments, the protocol needs all 83"
VSPEC = {"orig": None, "n0.25": ("noise", 0.25), "n0.5": ("noise", 0.5), "n1": ("noise", 1.0), "k0.5": ("thin", 0.5)}
VERS = list(VSPEC)
VER_ID = {v: i for i, v in enumerate(VSPEC)}
W, H = C.W_, C.H_
CAP, CH, GRID, THETA = NM.CAP, NM.CH, NM.GRID, C.THETA
EPOCHS = 1 if SMOKE else 6
CLIP_NO = {c: i for i, c in enumerate(NM.CLIPS)}
RUN = f"{A.variant}_f{FOLD}_s{SEED}" + ("_smoke" if SMOKE else "")
OUT = A.out or os.path.join(paths.RUNS, "esuav", RUN)
os.makedirs(f"{OUT}/pred", exist_ok=True)
NAMES1 = LC.SEEDER_NAMES if CFG == "brc" else C.SEEDER_NAMES
NAMES2 = LC.head_names("c") if CFG == "brc" else C.head_names("c")
T0 = time.time()
CHK = dict(zero_seed=[])


def log(*m):
    print(f"[{time.time() - T0:7.0f}s]", *m, flush=True)


def clips(role):
    cs = NM.clips_of(FOLD, role)
    if SMOKE:
        cs = cs[:2] if role == "train" else cs[:1]
    return cs


# ---------------- training copies and rows (as brc.stages) ----------------
def make_version(loc0, y0, name, ver, split):
    """as brc.stages.make_version: noise in events per pixel per second (1280 x 720), thinning by a fraction"""
    if ver == "orig":
        return loc0, y0, np.zeros(len(loc0), bool)
    base = {"train": 10_000_000, "val": 20_000_000}[split]
    kind, v = VSPEC[ver]
    s = CLIP_NO[name]
    if kind == "noise":
        rng = np.random.default_rng(base + 1000 * int(round(v * 1000)) + s)
        t_lo, t_hi = loc0[:, 2].min(), loc0[:, 2].max()
        n = rng.poisson(v * W * H * (t_hi - t_lo) / 1000.0)
        nl = np.c_[rng.integers(0, W, n), rng.integers(0, H, n), rng.integers(int(t_lo), int(t_hi) + 1, n)].astype(np.int64)
        loc = np.concatenate([loc0, nl])
        y = np.r_[y0, np.zeros(n, bool)]
        inj = np.r_[np.zeros(len(loc0), bool), np.ones(n, bool)]
        o = np.argsort(loc[:, 2], kind="stable")
        return np.ascontiguousarray(loc[o]), y[o], inj[o]
    rng = np.random.default_rng(base + 5_000_000 + 1000 * int(round(v * 100)) + s)
    keep = rng.random(len(loc0)) < v
    return np.ascontiguousarray(loc0[keep]), y0[keep], np.zeros(int(keep.sum()), bool)


def rows_weights(inj, seed):
    """as brc.stages.rows_weights"""
    n_inj = int(inj.sum())
    n_orig = len(inj) - n_inj
    if n_inj == 0:
        return np.arange(len(inj)), np.ones(len(inj), np.float32)
    r = min(1.0, n_orig / n_inj)
    rng = np.random.default_rng(seed)
    keep = ~inj | (rng.random(len(inj)) < r)
    w = np.where(inj, np.float32(1.0 / r), np.float32(1.0)).astype(np.float32)
    idx = np.flatnonzero(keep)
    return idx, w[idx]


def row_seed(name, v):
    return 40_000_000 + 10_000 * VER_ID[v] + CLIP_NO[name]


def plan_rate(cs):
    """expected training rows (after rows_weights): orig n; n_lambda: n + min(n, lambda W H 8 s); k0.5: 0.5 n.
    RATE = min(1, CAP / expected total)"""
    tot = 0.0
    for c in cs:
        n = float(NM.n_events(c))
        for v in VERS:
            sp = VSPEC[v]
            tot += n if sp is None else (n + min(n, sp[1] * W * H * 8.0) if sp[0] == "noise" else sp[1] * n)
    return min(1.0, CAP / tot), tot


# ---------------- pipeline ----------------
@torch.no_grad()
def prep(loc):
    g = torch.from_numpy(loc).cuda()
    x, y, t = g[:, 0], g[:, 1], g[:, 2]
    P = dict(x=x, y=y, t=t, n=int(x.numel()), ia=C.Index(x, y, t), q=[C.i32(v) for v in (x, y, t)])
    if CFG == "brc":
        P["bg"], P["lam"] = LC.LocalNull(x, y, t), None
    else:
        P["bg"], P["lam"] = None, C.lam_of(x, y, t)
    return P


@torch.no_grad()
def feat1(P, b):
    E = C.event_counts(P["ia"], [v[b] for v in P["q"]])
    if CFG == "brc":
        return LC.seeder_design(E, P["bg"].lams(P["x"][b], P["y"][b], P["t"][b]))
    return C.seeder_design(E, P["lam"])


@torch.no_grad()
def seeds(P, M1):
    hi = torch.zeros(P["n"], dtype=torch.bool, device="cuda")
    for a in range(0, P["n"], CH):
        b = torch.arange(a, min(a + CH, P["n"]), device="cuda")
        hi[b] = M1(feat1(P, b)) >= THETA
    return hi


@torch.no_grad()
def seed_index(P, hi, tag):
    if not bool(hi.any()):
        CHK["zero_seed"].append(tag)
    x, y, t = P["x"][hi], P["y"][hi], P["t"][hi]
    return C.Index(x, y, t), C.CellIndex(x, y, t)


@torch.no_grad()
def feat2(P, hi, ih, ix, b):
    E = C.event_counts(P["ia"], [v[b] for v in P["q"]])
    own = hi[b].to(torch.int32)
    if CFG == "brc":
        return LC.stage2(ih, ix, P["ia"], P["x"][b], P["y"][b], P["t"][b], own, E,
                         P["bg"].lams(P["x"][b], P["y"][b], P["t"][b]), "c")
    return C.stage2(ih, ix, P["ia"], P["x"][b], P["y"][b], P["t"][b], own, E, P["lam"], "c")


@torch.no_grad()
def score(loc, M1, M2, tag):
    """the whole pipeline: seed mask and judge probability of every event"""
    P = prep(loc)
    hi = seeds(P, M1)
    ih, ix = seed_index(P, hi, tag)
    big = P["n"] > 2 * CH                     # progress lines for large segments only
    if big:
        log(f"{tag}: {P['n']} events, {int(hi.sum())} seeds, second stage")
    p = torch.zeros(P["n"], device="cuda")
    for a in range(0, P["n"], CH):
        b = torch.arange(a, min(a + CH, P["n"]), device="cuda")
        p[b] = M2(feat2(P, hi, ih, ix, b)).float()
        if big:
            log(f"{tag}: second stage {min(a + CH, P['n'])}/{P['n']}")
    out = hi.cpu().numpy(), p.cpu().numpy(), (P["lam"] if P["lam"] is not None else -1.0)
    del P, hi, ih, ix, p
    torch.cuda.empty_cache()
    return out


# ---------------- MLP (as brc.stages.train_mlp_w) ----------------
def train_mlp_w(X, y, w, path, bal, seed, epochs=6, hid=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt = torch.from_numpy(np.ascontiguousarray(X, np.float32)).cuda()
    yt = torch.from_numpy(y.astype(np.float32)).cuda()
    wt = torch.from_numpy(w.astype(np.float32)).cuda()
    mu, sd = Xt.mean(0), Xt.std(0).clamp(min=1e-6)
    d = X.shape[1]
    net = nn.Sequential(nn.Linear(d, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(),
                        nn.Linear(hid, 1)).cuda()
    w64 = w.astype(np.float64)
    pr = float(np.sum(w64 * y) / np.sum(w64))
    pw, nw = (0.5 / pr, 0.5 / (1 - pr)) if bal else (1.0, 1.0)
    bs = 16384
    n = len(y)
    steps = epochs * math.ceil(n / bs)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
    for ep in range(epochs):
        perm = torch.randperm(n, device="cuda")
        tot = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            z = net((Xt[b] - mu) / sd).squeeze(1)
            cw = torch.where(yt[b] > 0, pw, nw) * wt[b]
            loss = (Fn.binary_cross_entropy_with_logits(z, yt[b], reduction="none") * cw).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
            tot += float(loss) * len(b)
        log(f"MLP epoch {ep + 1}/{epochs}, weighted BCE {tot / n:.4f}")
    net.eval()
    torch.save({"net": net.state_dict(), "mu": mu.cpu(), "sd": sd.cpu()}, path)
    nparam = sum(p.numel() for p in net.parameters())
    del Xt, yt, wt
    torch.cuda.empty_cache()
    return dict(params=int(nparam), hidden=hid, epochs=epochs, rows=int(n), pos_frac_weighted=pr, pw=pw, nw=nw)


# ---------------- training rows ----------------
def build(stage, plan, M1=None):
    """stage 1: choose the rows (stored in plan) and compute the seeder features; stage 2: the same rows, seeds from
    all events, then the judge features"""
    Xs, ys, ws, cnt = [], [], [], {}
    cs = clips("train")
    for i, c in enumerate(cs):
        loc0, ev = NM.load(c)
        y0 = ev[:, 4] == 1
        for v in VERS:
            loc, y, inj = make_version(loc0, y0, c, v, "train")
            if stage == 1:
                idx, w = rows_weights(inj, row_seed(c, v))
                keep = np.random.default_rng(row_seed(c, v) + 10_000_000).random(len(idx)) < plan["rate"]
                plan[(c, v)] = (idx[keep], w[keep])
            rows, w = plan[(c, v)]
            P = prep(loc)
            if stage == 2:
                hi = seeds(P, M1)
                ih, ix = seed_index(P, hi, f"train {c} {v}")
            rt = torch.from_numpy(rows).cuda()
            out = []
            for a in range(0, len(rows), CH):
                b = rt[a:a + CH]
                out.append((feat1(P, b) if stage == 1 else feat2(P, hi, ih, ix, b)).float().cpu())
            nf = len(NAMES1) if stage == 1 else len(NAMES2)
            X = torch.cat(out).numpy() if out else np.zeros((0, nf), np.float32)
            assert X.shape == (len(rows), nf), (X.shape, len(rows), nf)
            Xs.append(X)
            ys.append(y[rows])
            ws.append(w)
            k = cnt.setdefault(v, dict(events=0, injected=0, rows=0, weight=0.0, pos=0))
            k["events"] += len(loc)
            k["injected"] += int(inj.sum())
            k["rows"] += len(rows)
            k["weight"] += float(w.sum())
            k["pos"] += int(y[rows].sum())
            del P, rt, out, X
            if stage == 2:
                del hi, ih, ix
            torch.cuda.empty_cache()
        log(f"stage {stage}: {i + 1}/{len(cs)} {c}, {sum(k['rows'] for k in cnt.values())} rows so far")
    log(f"stage {stage} training rows: " + json.dumps(cnt))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws), cnt


def curve(p, y):
    """IoU of p >= g for every g of GRID"""
    pp, pn = np.sort(p[y]), np.sort(p[~y])
    tp = len(pp) - np.searchsorted(pp, GRID, side="left")
    fp = len(pn) - np.searchsorted(pn, GRID, side="left")
    return [NM.iou2(int(a), int(b), int(len(pp) - a)) for a, b in zip(tp, fp)]


def train(res):
    rate, tot = plan_rate(clips("train"))
    plan = dict(rate=rate)
    res.update(rate=rate, expected_rows=tot)
    log(f"{RUN}: {len(clips('train'))} training segments, {tot:.0f} expected rows, sampling rate {rate:.4f}, MLP seed {SEED}")
    t1 = time.time()
    X, y, w, cnt1 = build(1, plan)
    info1 = train_mlp_w(X, y, w, f"{OUT}/seeder.pt", bal=False, seed=SEED, epochs=EPOCHS)
    del X, y, w
    M1 = C.load_mlp(f"{OUT}/seeder.pt", len(NAMES1))
    res.update(rows_seeder=cnt1, seeder_info=info1, sec_stage1=round(time.time() - t1, 1))
    t2 = time.time()
    X, y, w, cnt2 = build(2, plan, M1)
    assert cnt2 == cnt1
    info2 = train_mlp_w(X, y, w, f"{OUT}/judge.pt", bal=True, seed=SEED, epochs=EPOCHS)
    del X, y, w
    M2 = C.load_mlp(f"{OUT}/judge.pt", len(NAMES2))
    res.update(rows_judge=cnt2, judge_info=info2, sec_stage2=round(time.time() - t2, 1))
    t3 = time.time()
    curves, vseed = {}, {}
    for v in VERS:
        Ps, Ys, sc = [], [], [0, 0, 0]
        for c in clips("val"):
            loc0, ev = NM.load(c)
            loc, yv, _ = make_version(loc0, ev[:, 4] == 1, c, v, "val")
            hi, p, _ = score(loc, M1, M2, f"val {c} {v}")
            Ps.append(p)
            Ys.append(yv)
            sc = [sc[0] + int((hi & yv).sum()), sc[1] + int((hi & ~yv).sum()), sc[2] + int((~hi & yv).sum())]
        curves[v] = curve(np.concatenate(Ps), np.concatenate(Ys))
        vseed[v] = dict(counts=sc, IoU=NM.iou2(*sc))
        log(f"val {v}: seed IoU {vseed[v]['IoU']}, best tau of this copy {GRID[int(np.argmax(curves[v]))]} IoU {max(curves[v])}")
    mean = np.mean([curves[v] for v in VERS], axis=0)
    tau = float(GRID[int(np.argmax(mean))])
    tau_o = float(GRID[int(np.argmax(curves["orig"]))])
    res.update(tau=tau, tau_orig=tau_o, val_mean_at_tau=round(float(mean.max()), 3),
               val_at_tau={v: curves[v][int(np.argmax(mean))] for v in VERS}, val_seed=vseed,
               val_curves={v: dict(zip(map(str, GRID), curves[v])) for v in VERS}, sec_val=round(time.time() - t3, 1))
    log(f"tau = {tau} (mean over the copies {mean.max():.3f}); tau_orig = {tau_o}")
    json.dump(dict(variant=A.variant, fold=FOLD, test_seq=NM.FOLDS[FOLD], val_seq=NM.VAL_OF[FOLD], seed=SEED, theta=THETA,
                   tau=tau, tau_orig=tau_o, features_seeder=NAMES1, features_judge=NAMES2),
              open(f"{OUT}/config.json", "w"), indent=1)
    return M1, M2, tau, tau_o


def main():
    res = dict(run=RUN, fold=FOLD, test_seq=NM.FOLDS[FOLD], variant=A.variant, seed=SEED, smoke=SMOKE, versions=VERS,
               features_seeder=NAMES1, features_judge=NAMES2, train_clips=clips("train"))
    if A.weights:
        assert CONF["fold"] == FOLD and CONF["features_seeder"] == NAMES1 and CONF["features_judge"] == NAMES2
        M1 = C.load_mlp(os.path.join(A.weights, "seeder.pt"), len(NAMES1))
        M2 = C.load_mlp(os.path.join(A.weights, "judge.pt"), len(NAMES2))
        tau, tau_o = CONF["tau"], CONF["tau_orig"]
        res.update(weights=A.weights, tau=tau, tau_orig=tau_o)
        log(f"{RUN}: released weights {A.weights}, tau = {tau}")
    else:
        M1, M2, tau, tau_o = train(res)
    agg, agg_o, per = NM.new(), NM.new(), []
    for c in clips("test"):
        loc, ev = NM.load(c)
        pos = ev[:, 4] == 1
        inst = ev[:, 5].astype(np.int64)
        torch.cuda.synchronize()
        a = time.perf_counter()
        hi, p, lam = score(loc, M1, M2, f"test {c}")
        torch.cuda.synchronize()
        sec = round(time.perf_counter() - a, 2)
        x, yy, t = loc[:, 0], loc[:, 1], loc[:, 2]
        pred = p >= tau
        NM.add(agg, pred, pos, NM.frame_stats(t, x, yy, pred, pos, inst))
        pred_o = p >= tau_o
        NM.add(agg_o, pred_o, pos, NM.frame_stats(t, x, yy, pred_o, pos, inst))
        np.save(f"{OUT}/pred/{c}.npy", np.packbits(pred))
        r = dict(clip=c, n=len(loc), lam=round(float(lam), 4), targets=int(pos.sum()), seeds=int(hi.sum()),
                 seed_tp=int((hi & pos).sum()), tp=int((pred & pos).sum()), fp=int((pred & ~pos).sum()),
                 fn=int((~pred & pos).sum()), sec=sec)
        per.append(r)
        log(json.dumps(r))
    res["test"] = NM.summarize(agg)
    res["test_tau_orig"] = NM.summarize(agg_o)
    res["test_clips"] = per
    res["checks"] = CHK
    res["sec_total"] = round(time.time() - T0, 1)
    log(f"test (tau = {tau}): " + json.dumps(res["test"]))
    json.dump(res, open(f"{OUT}/result.json", "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
