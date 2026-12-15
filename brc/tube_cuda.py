"""Tube counts with CUDA: for each query, the maximum count over the velocities of a bank and the count of the
stationary velocity, both without the query itself. The counts are identical to brc.tube_triton.TBank.counts.

The Triton bank enumerates table entries: the 65 velocities have 3,177 entries for (R 1.5, T 150 ms) and 10,185 for
(R 2, T 500 ms), each with two binary searches. These entries fall on only 497 and 1,673 distinct pixel offsets, so this
kernel enumerates pixel offsets instead: it binary-searches each offset pixel once for the union of the time intervals
of its velocities and hands the dt of each event found to the table entries of that pixel. Each query is shared by G
threads (G = 1..32, chosen from the number of queries) that each take 1/G of the offsets, and the counts are summed
within the warp before the maximum is taken. The counts are integers, so the order of summation does not matter.
When the union window of a pixel holds more than DENSE events (hot pixels), each entry binary-searches that window
twice instead, which gives the same counts. Many queries (>= SORT_MIN) are first sorted by pixel and time for cache
locality and put back in their original order; few queries (< SMALL) use the Triton bank."""
import os
from collections import defaultdict

import torch
from torch.utils.cpp_extension import load_inline

from brc.tube_table import table
from brc.tube_triton import TBank
from brc.sensor import W_, H_

_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

template <int NV, int G>
__global__ void tube_kernel(const int* __restrict__ qx, const int* __restrict__ qy, const int* __restrict__ qt, int n,
                            const int* __restrict__ ptr, const int* __restrict__ ts,
                            const int* __restrict__ odx, const int* __restrict__ ody, const int* __restrict__ oulo,
                            const int* __restrict__ ouhi, const int* __restrict__ oe0, int P,
                            const int* __restrict__ ev, const int* __restrict__ elo, const int* __restrict__ ehi,
                            int W, int H, int dense, int* __restrict__ out_max, int* __restrict__ out_c0) {
    const long long gi = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int i = (int)(gi / G), g = (int)(gi % G);      // thread g of query i (the G threads of a query are adjacent in a warp)
    const bool valid = i < n;
    int c[NV];
#pragma unroll
    for (int j = 0; j < NV; j++) c[j] = 0;
    if (valid) {
        const int x = qx[i], y = qy[i], t = qt[i];
        for (int p = g; p < P; p += G) {
            const int xx = x + odx[p], yy = y + ody[p];
            if (xx < 0 || xx >= W || yy < 0 || yy >= H) continue;
            const int pix = yy * W + xx;
            const int s = ptr[pix], e = ptr[pix + 1];
            if (s == e) continue;
            const int lo = t + oulo[p], hi = t + ouhi[p];
            int a = s, b = e;
            while (a < b) { const int m = (a + b) >> 1; if (ts[m] < lo) a = m + 1; else b = m; }
            if (a == e || ts[a] > hi) continue;
            const int q0 = oe0[p], q1 = oe0[p + 1];
            int z = e;                                     // end of the union window (first event > hi), searched only for dense pixels
            if (e - a > dense) {
                int u = a + 1, v = e;                      // ts[a] <= hi is known
                while (u < v) { const int m = (u + v) >> 1; if (ts[m] <= hi) u = m + 1; else v = m; }
                z = u;
            }
            if (z - a > dense) {                           // many events in the window: two binary searches per entry in [a, z)
                for (int q = q0; q < q1; q++) {
                    const int l = t + elo[q], h = t + ehi[q];
                    int u = a, v = z;
                    while (u < v) { const int m = (u + v) >> 1; if (ts[m] < l) u = m + 1; else v = m; }
                    int u2 = u, v2 = z;
                    while (u2 < v2) { const int m = (u2 + v2) >> 1; if (ts[m] <= h) u2 = m + 1; else v2 = m; }
                    c[ev[q]] += u2 - u;
                }
            } else {                                       // few events: hand the dt of each event to the entries
                for (int k = a; k < z; k++) {
                    const int tk = ts[k];
                    if (tk > hi) break;
                    const int dt = tk - t;
                    for (int q = q0; q < q1; q++)
                        if (elo[q] <= dt && dt <= ehi[q]) c[ev[q]] += 1;
                }
            }
        }
    }
    int mx = 0, c0 = 0;                                    // invalid threads join the warp sums (full mask), so no early return
#pragma unroll
    for (int j = 0; j < NV; j++) {
        int v = c[j];
#pragma unroll
        for (int o = G / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, G);
        if (j == 0) { mx = v; c0 = v; } else mx = max(mx, v);
    }
    if (valid && g == 0) { out_max[i] = mx - 1; out_c0[i] = c0 - 1; }
}

std::vector<torch::Tensor> tube_max(torch::Tensor qx, torch::Tensor qy, torch::Tensor qt, torch::Tensor ptr, torch::Tensor ts,
                                    torch::Tensor odx, torch::Tensor ody, torch::Tensor oulo, torch::Tensor ouhi, torch::Tensor oe0,
                                    torch::Tensor ev, torch::Tensor elo, torch::Tensor ehi, int64_t nv, int64_t W, int64_t H,
                                    int64_t group, int64_t threads, int64_t dense) {
    const int n = qx.size(0);
    auto out_max = torch::empty({n}, qx.options());
    auto out_c0 = torch::empty({n}, qx.options());
    if (n == 0) return {out_max, out_c0};
    const int th = (int)threads;
    TORCH_CHECK(th % 32 == 0, "tube_max: threads must be a multiple of 32");
    const long long tot = (long long)n * group;
    const int blocks = (int)((tot + th - 1) / th);
    auto stream = at::cuda::getCurrentCUDAStream();
    const int P = odx.size(0);
#define TUBE_LAUNCH(NVV, GG) tube_kernel<NVV, GG><<<blocks, th, 0, stream>>>(qx.data_ptr<int>(), qy.data_ptr<int>(), \
        qt.data_ptr<int>(), n, ptr.data_ptr<int>(), ts.data_ptr<int>(), odx.data_ptr<int>(), ody.data_ptr<int>(), \
        oulo.data_ptr<int>(), ouhi.data_ptr<int>(), oe0.data_ptr<int>(), P, ev.data_ptr<int>(), elo.data_ptr<int>(), \
        ehi.data_ptr<int>(), (int)W, (int)H, (int)dense, out_max.data_ptr<int>(), out_c0.data_ptr<int>())
#define TUBE_G(NVV) switch (group) { \
        case 1: TUBE_LAUNCH(NVV, 1); break; case 2: TUBE_LAUNCH(NVV, 2); break; case 4: TUBE_LAUNCH(NVV, 4); break; \
        case 8: TUBE_LAUNCH(NVV, 8); break; case 16: TUBE_LAUNCH(NVV, 16); break; case 32: TUBE_LAUNCH(NVV, 32); break; \
        default: TORCH_CHECK(false, "tube_max: group must be 1, 2, 4, 8, 16 or 32, got ", group); }
    if (nv == 65) { TUBE_G(65) }
    else if (nv == 1) { TUBE_G(1) }
    else TORCH_CHECK(false, "tube_max: unsupported number of velocities ", nv);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_max, out_c0};
}
"""
_CPP = ("std::vector<torch::Tensor> tube_max(torch::Tensor qx, torch::Tensor qy, torch::Tensor qt, torch::Tensor ptr, "
        "torch::Tensor ts, torch::Tensor odx, torch::Tensor ody, torch::Tensor oulo, torch::Tensor ouhi, torch::Tensor oe0, "
        "torch::Tensor ev, torch::Tensor elo, torch::Tensor ehi, int64_t nv, int64_t W, int64_t H, int64_t group, int64_t threads, int64_t dense);")
_BUILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_build", "tube")
os.makedirs(_BUILD, exist_ok=True)
_mod = load_inline(name="brc_tube_counts", cpp_sources=_CPP, cuda_sources=_CU, functions=["tube_max"],
                   extra_cuda_cflags=["-O3"], build_directory=_BUILD, verbose=False)
THREADS = int(os.environ.get("TUBE_THREADS", "128"))
GROUP = os.environ.get("TUBE_GROUP", "auto")                    # auto: G from the number of queries; or a fixed 1/2/4/8/16/32
TARGET = int(os.environ.get("TUBE_TARGET", str(torch.cuda.get_device_properties(0).multi_processor_count * 1024)))
DENSE = int(os.environ.get("TUBE_DENSE", "0"))                  # windows with more events per entry-wise search (0 was fastest)
SORT_MIN = int(os.environ.get("TUBE_SORT_MIN", "16384"))        # sort the queries by pixel from this many queries on
SMALL = int(os.environ.get("TUBE_SMALL", "1000"))               # below this many queries, use the Triton bank (same counts)


def pick_group(n, target=None):
    """queries x G reach at least `target` threads (default 1024 per SM), G at most 32"""
    target = TARGET if target is None else target
    g = 1
    while g < 32 and n * g < target:
        g *= 2
    return g


class CuBank:
    """the tube tables of a set of velocities for (R, T), grouped by pixel offset (the same tables as TBank)"""

    def __init__(self, vels, R, T, device="cuda"):
        groups = defaultdict(list)
        for j, (vx, vy) in enumerate(vels):
            for dx, dy, lo, hi in table(vx, vy, R, int(T)):
                groups[(dx, dy)].append((j, lo, hi))
        offs = sorted(groups, key=lambda d: (d[1], d[0]))       # row-major: adjacent offsets visit adjacent pixels
        odx, ody, oulo, ouhi, oe0, ev, elo, ehi = [], [], [], [], [0], [], [], []
        for d in offs:
            g = groups[d]
            odx.append(d[0]); ody.append(d[1])
            oulo.append(min(lo for _, lo, _ in g)); ouhi.append(max(hi for _, _, hi in g))
            for j, lo, hi in g:
                ev.append(j); elo.append(lo); ehi.append(hi)
            oe0.append(len(ev))
        mk = lambda a: torch.tensor(a, dtype=torch.int32, device=device)
        self.tabs = [mk(a) for a in (odx, ody, oulo, ouhi, oe0, ev, elo, ehi)]
        self.nv = len(vels); self.n_off = len(offs); self.n_ent = len(ev)
        assert self.nv in (1, 65), self.nv
        self.tb = TBank(vels, R, T, device)                      # used for few queries

    def max_c0(self, ix, xq, yq, tq, sort=None, group=None, threads=None, target=None, dense=None, small=None):
        """ix: brc.pixel_index.Index of the counted events; xq, yq, tq: query coordinates (int32 or int64, cuda).
        Returns (maximum count over the velocities - 1, stationary count - 1), int32, identical to
        (TBank.counts - 1).max(0).values and [0]"""
        n = xq.numel()
        if n == 0:
            z = torch.zeros(0, dtype=torch.int32, device=xq.device)
            return z, z
        if n < (SMALL if small is None else small):
            c = self.tb.counts(ix, *[v.to(torch.int32).contiguous() for v in (xq, yq, tq)]) - 1
            return c.max(0).values, c[0]
        sort = (n >= SORT_MIN) if sort is None else sort
        group = GROUP if group is None else group
        group = pick_group(n, target) if group == "auto" else int(group)
        dense = DENSE if dense is None else dense
        threads = THREADS if threads is None else threads
        if sort:
            perm = torch.argsort((yq.long() * W_ + xq.long()) * 8192 + tq.long())
            q = [v[perm].to(torch.int32).contiguous() for v in (xq, yq, tq)]
        else:
            q = [v.to(torch.int32).contiguous() for v in (xq, yq, tq)]
        mx, c0 = _mod.tube_max(*q, ix.ptr, ix.ts, *self.tabs, self.nv, W_, H_, int(group), int(threads), int(dense))
        if sort:
            omx = torch.empty_like(mx); omx[perm] = mx
            oc0 = torch.empty_like(c0); oc0[perm] = c0
            return omx, oc0
        return mx, c0
