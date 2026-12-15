"""Seed counts on a matched velocity grid (CUDA).

For each query event i and each velocity v = (-vmax + a*dv, -vmax + b*dv) of a Cartesian grid (a, b = 0..NG-1, which
contains v = 0), the kernel counts the reference events (the seeds) with |dx - vx*dt| <= R, |dy - vy*dt| <= R, and
|dt| <= T, including i itself (the callers subtract it). The step satisfies dv*T/2 <= R, so for every uniform trajectory
with |v| <= vmax one grid velocity keeps the whole trajectory inside its tube (a matched filter bank).
Method: the velocities that admit a reference event with dt != 0 form the rectangle [(dx-R)/dt, (dx+R)/dt] x
[(dy-R)/dt, (dy+R)/dt] in the velocity plane; it is mapped to grid indices and added to a 2-D difference array, whose
prefix sums are the counts of all velocities. A reference event with dt = 0 and |dx|, |dy| <= R adds one to every
velocity. One warp handles one query: its 32 threads share the nearby C x C pixel cells (events in a cell sorted by
time), and the difference array lives in shared memory.
Outputs: the maximum count over the velocities, the index of the velocity that attains it (ties go to the velocity
closest to zero), the count of the zero velocity, and the counts at radii R1 and R3 around the best velocity."""
import os

import torch
from torch.utils.cpp_extension import load_inline

from brc.sensor import W_, H_

_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

__global__ void grid_kernel(const int* __restrict__ qx, const int* __restrict__ qy, const int* __restrict__ qt, int n,
                            const int* __restrict__ cptr, const int* __restrict__ sx, const int* __restrict__ sy,
                            const int* __restrict__ st, int GW, int GH, int C, float R, int T, float vmax, float dv,
                            int NG, float R1, float R3, int* __restrict__ o_max, int* __restrict__ o_arg,
                            int* __restrict__ o_c0, int* __restrict__ o_r1, int* __restrict__ o_r3) {
    extern __shared__ int sh[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wpb = blockDim.x >> 5;
    const int NP = NG + 1, S = NP * NP;
    int* D = sh + warp * S;
    const long long q = (long long)blockIdx.x * wpb + warp;
    if (q >= n) return;                                   // the whole warp exits together
    for (int k = lane; k < S; k += 32) D[k] = 0;
    __syncwarp();
    const int x = qx[q], y = qy[q], t = qt[q];
    const float reach = R + vmax * (float)T + 1.0f;
    const int cx0 = max(0, (int)floorf((x - reach) / C)), cx1 = min(GW - 1, (int)floorf((x + reach) / C));
    const int cy0 = max(0, (int)floorf((y - reach) / C)), cy1 = min(GH - 1, (int)floorf((y + reach) / C));
    const int ncx = cx1 - cx0 + 1, ncell = ncx * (cy1 - cy0 + 1);
    const float eps = 1e-4f;
    for (int c = lane; c < ncell; c += 32) {
        const int cell = (cy0 + c / ncx) * GW + (cx0 + c % ncx);
        const int a = cptr[cell], e = cptr[cell + 1];
        if (a == e) continue;
        int u = a, v = e; const int lo = t - T;
        while (u < v) { const int m = (u + v) >> 1; if (st[m] < lo) u = m + 1; else v = m; }
        for (int k = u; k < e; k++) {
            const int dt = st[k] - t;
            if (dt > T) break;
            const float dx = (float)(sx[k] - x), dy = (float)(sy[k] - y);
            if (dt == 0) {
                if (fabsf(dx) <= R && fabsf(dy) <= R) atomicAdd(&D[0], 1);
                continue;
            }
            const float fdt = (float)dt;
            float ax = (dx - R) / fdt, bx = (dx + R) / fdt, ay = (dy - R) / fdt, by = (dy + R) / fdt;
            if (ax > bx) { const float z = ax; ax = bx; bx = z; }
            if (ay > by) { const float z = ay; ay = by; by = z; }
            const int i0 = max(0, (int)ceilf((ax + vmax) / dv - eps)), i1 = min(NG - 1, (int)floorf((bx + vmax) / dv + eps));
            const int j0 = max(0, (int)ceilf((ay + vmax) / dv - eps)), j1 = min(NG - 1, (int)floorf((by + vmax) / dv + eps));
            if (i0 > i1 || j0 > j1) continue;
            atomicAdd(&D[i0 * NP + j0], 1); atomicAdd(&D[i0 * NP + j1 + 1], -1);
            atomicAdd(&D[(i1 + 1) * NP + j0], -1); atomicAdd(&D[(i1 + 1) * NP + j1 + 1], 1);
        }
    }
    __syncwarp();
    for (int i = lane; i < NG; i += 32) { int s = 0; for (int j = 0; j < NG; j++) { s += D[i * NP + j]; D[i * NP + j] = s; } }
    __syncwarp();
    for (int j = lane; j < NG; j += 32) { int s = 0; for (int i = 0; i < NG; i++) { s += D[i * NP + j]; D[i * NP + j] = s; } }
    __syncwarp();
    const int ctr = (NG - 1) / 2;
    int best = -1, bk = 0, bsp = 1 << 30;                  // maximum count; ties go to the velocity closest to zero
    for (int k = lane; k < NG * NG; k += 32) {
        const int i = k / NG, j = k % NG, val = D[i * NP + j], sp = (i - ctr) * (i - ctr) + (j - ctr) * (j - ctr);
        if (val > best || (val == best && sp < bsp)) { best = val; bk = k; bsp = sp; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const int ob = __shfl_xor_sync(0xffffffffu, best, o), ok = __shfl_xor_sync(0xffffffffu, bk, o),
                  os = __shfl_xor_sync(0xffffffffu, bsp, o);
        if (ob > best || (ob == best && (os < bsp || (os == bsp && ok < bk)))) { best = ob; bk = ok; bsp = os; }
    }
    const float vx = -vmax + (bk / NG) * dv, vy = -vmax + (bk % NG) * dv;
    int r1 = 0, r3 = 0;
    for (int c = lane; c < ncell; c += 32) {
        const int cell = (cy0 + c / ncx) * GW + (cx0 + c % ncx);
        const int a = cptr[cell], e = cptr[cell + 1];
        if (a == e) continue;
        int u = a, v = e; const int lo = t - T;
        while (u < v) { const int m = (u + v) >> 1; if (st[m] < lo) u = m + 1; else v = m; }
        for (int k = u; k < e; k++) {
            const int dt = st[k] - t;
            if (dt > T) break;
            const float ex = fabsf((float)(sx[k] - x) - vx * dt), ey = fabsf((float)(sy[k] - y) - vy * dt);
            r1 += (ex <= R1 && ey <= R1); r3 += (ex <= R3 && ey <= R3);
        }
    }
    for (int o = 16; o > 0; o >>= 1) { r1 += __shfl_xor_sync(0xffffffffu, r1, o); r3 += __shfl_xor_sync(0xffffffffu, r3, o); }
    if (lane == 0) { o_max[q] = best; o_arg[q] = bk; o_c0[q] = D[ctr * NP + ctr]; o_r1[q] = r1; o_r3[q] = r3; }
}

std::vector<torch::Tensor> grid_votes(torch::Tensor qx, torch::Tensor qy, torch::Tensor qt, torch::Tensor cptr, torch::Tensor sx,
                                      torch::Tensor sy, torch::Tensor st, int64_t GW, int64_t GH, int64_t C, double R, int64_t T,
                                      double vmax, double dv, int64_t NG, double R1, double R3, int64_t wpb) {
    const int n = qx.size(0);
    auto o = qx.options();
    auto omax = torch::zeros({n}, o), oarg = torch::zeros({n}, o), oc0 = torch::zeros({n}, o), or1 = torch::zeros({n}, o),
         or3 = torch::zeros({n}, o);
    if (n == 0) return {omax, oarg, oc0, or1, or3};
    const int blocks = (int)((n + wpb - 1) / wpb);
    const size_t shm = (size_t)wpb * (NG + 1) * (NG + 1) * sizeof(int);
    TORCH_CHECK(shm <= 96 * 1024, "grid_votes: shared memory too large");
    if (shm > 48 * 1024) cudaFuncSetAttribute(grid_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm);
    grid_kernel<<<blocks, (int)(wpb * 32), shm, at::cuda::getCurrentCUDAStream()>>>(
        qx.data_ptr<int>(), qy.data_ptr<int>(), qt.data_ptr<int>(), n, cptr.data_ptr<int>(), sx.data_ptr<int>(),
        sy.data_ptr<int>(), st.data_ptr<int>(), (int)GW, (int)GH, (int)C, (float)R, (int)T, (float)vmax, (float)dv, (int)NG,
        (float)R1, (float)R3, omax.data_ptr<int>(), oarg.data_ptr<int>(), oc0.data_ptr<int>(), or1.data_ptr<int>(),
        or3.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {omax, oarg, oc0, or1, or3};
}
"""
_CPP = ("std::vector<torch::Tensor> grid_votes(torch::Tensor qx, torch::Tensor qy, torch::Tensor qt, torch::Tensor cptr, "
        "torch::Tensor sx, torch::Tensor sy, torch::Tensor st, int64_t GW, int64_t GH, int64_t C, double R, int64_t T, "
        "double vmax, double dv, int64_t NG, double R1, double R3, int64_t wpb);")
_BUILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_build", "velocity_grid")
os.makedirs(_BUILD, exist_ok=True)
_mod = load_inline(name="brc_velocity_grid", cpp_sources=_CPP, cuda_sources=_CU, functions=["grid_votes"],
                   extra_cuda_cflags=["-O3"], build_directory=_BUILD, verbose=False)


class CellIndex:
    """reference events grouped into C x C pixel cells, sorted by time within each cell"""

    def __init__(self, x, y, t, C=8):
        self.C = C; self.GW = (W_ + C - 1) // C; self.GH = (H_ + C - 1) // C
        cell = (y.long() // C) * self.GW + (x.long() // C)
        o = torch.argsort(cell * 8192 + t.long())
        self.sx, self.sy, self.st = (v[o].to(torch.int32).contiguous() for v in (x, y, t))
        cnt = torch.bincount(cell, minlength=self.GW * self.GH)
        self.cptr = torch.zeros(self.GW * self.GH + 1, dtype=torch.int32, device=x.device)
        self.cptr[1:] = cnt.cumsum(0).to(torch.int32)


class VelocityGrid:
    """matched-velocity seed counts for one (R, T, vmax, dv); R1 and R3 are the radii of the profile at the best velocity"""

    def __init__(self, R, T, vmax, dv, R1, R3, wpb=4):
        self.R, self.T, self.vmax, self.dv, self.R1, self.R3, self.wpb = float(R), int(T), float(vmax), float(dv), float(R1), float(R3), wpb
        self.NG = int(round(2 * vmax / dv)) + 1
        assert abs((self.NG - 1) * dv - 2 * vmax) < 1e-9 and self.NG % 2 == 1, "the grid must be symmetric and contain zero"

    def __call__(self, ix, xq, yq, tq):
        q = [v.to(torch.int32).contiguous() for v in (xq, yq, tq)]
        mx, arg, c0, r1, r3 = _mod.grid_votes(*q, ix.cptr, ix.sx, ix.sy, ix.st, ix.GW, ix.GH, ix.C, self.R, self.T, self.vmax,
                                              self.dv, self.NG, self.R1, self.R3, self.wpb)
        vx = -self.vmax + (arg // self.NG).float() * self.dv; vy = -self.vmax + (arg % self.NG).float() * self.dv
        return dict(max=mx, c0=c0, r1=r1, r3=r3, vx=vx, vy=vy)
