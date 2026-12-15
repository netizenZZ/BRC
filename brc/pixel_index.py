"""Per-pixel index of an event set on the GPU.

The events are sorted by (pixel, time); PTR[p]..PTR[p+1] are the events at pixel p and TS holds their sorted time
stamps. The counting kernels (brc.tube_triton, brc.tube_cuda) enumerate the pixels around each query and binary-search
the time stamps of each pixel, so all counts are exact integers."""
import math

import torch
import triton
import triton.language as tl

from brc.sensor import keys, W_, H_, T_


@triton.jit
def _lower(TS, a, b, target, ok, NIT, UPPER: tl.constexpr):
    """first index in [a, b) with TS[i] >= target (UPPER: > target); vectorized fixed-iteration binary search"""
    for _ in range(NIT):
        act = ok & (a < b)
        mid = (a + b) // 2
        v = tl.load(TS + mid, mask=act, other=0)
        if UPPER:
            go = v <= target
        else:
            go = v < target
        a = tl.where(act & go, mid + 1, a)
        b = tl.where(act & (~go), mid, b)
    return a


class Index:
    """per-pixel CSR of an event set: PTR[p]..PTR[p+1] are its events at pixel p, TS their sorted time stamps"""

    def __init__(self, x, y, t):
        k = keys(x, y, t)
        pix = k // T_
        self.ts = (k - pix * T_).to(torch.int32).contiguous()
        cnt = torch.bincount(pix, minlength=W_ * H_)
        self.ptr = torch.zeros(W_ * H_ + 1, dtype=torch.int32, device=x.device)
        self.ptr[1:] = cnt.cumsum(0).to(torch.int32)
        mx = int(cnt.max().item()) if k.numel() else 0
        self.nit = max(1, math.ceil(math.log2(mx + 1)) + 1)
        self.n = k.numel()
