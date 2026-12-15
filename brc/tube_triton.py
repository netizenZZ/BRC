"""Tube and box counts with Triton.

A bank holds the offset tables (brc.tube_table) of a set of velocities for one (R, T). Each program handles BLOCK
queries and one velocity: for every table entry (dx, dy, lo, hi) it binary-searches the time stamps of pixel
(x + dx, y + dy) for [t + lo, t + hi] and accumulates the number of events. A box is a bank with only the stationary
velocity. The counts include the query itself when it belongs to the indexed set; the callers subtract it."""
import torch
import triton
import triton.language as tl

from brc.pixel_index import _lower
from brc.sensor import W_, H_
from brc.tube_table import table


@triton.jit
def _tube_kernel(XQ, YQ, TQ, DX, DY, LO, HI, VOFF, PTR, TS, OUT, N, NIT,
                 W: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    v = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(XQ + offs, mask=m, other=0)
    y = tl.load(YQ + offs, mask=m, other=0)
    t = tl.load(TQ + offs, mask=m, other=0)
    e0 = tl.load(VOFF + v)
    e1 = tl.load(VOFF + v + 1)
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    for e in range(e0, e1):
        dx = tl.load(DX + e)
        dy = tl.load(DY + e)
        lo = tl.load(LO + e)
        hi = tl.load(HI + e)
        xx = x + dx
        yy = y + dy
        ok = m & (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
        p = tl.where(ok, yy * W + xx, 0)
        s = tl.load(PTR + p, mask=ok, other=0)
        en = tl.load(PTR + p + 1, mask=ok, other=0)
        a = _lower(TS, s, en, t + lo, ok, NIT, False)
        b = _lower(TS, s, en, t + hi, ok, NIT, True)
        c = b - a
        acc += tl.where(ok & (c > 0), c, 0)
    tl.store(OUT + v * N + offs, acc, mask=m)


class TBank:
    def __init__(self, vels, R, T, device="cuda"):
        rows, off = [], [0]
        for vx, vy in vels:
            tb = table(vx, vy, R, int(T)); rows += tb; off.append(len(rows))
        a = torch.tensor(rows, dtype=torch.int32, device=device)
        self.dx, self.dy, self.lo, self.hi = (a[:, j].contiguous() for j in range(4))
        self.voff = torch.tensor(off, dtype=torch.int32, device=device)
        self.nv = len(vels)

    def counts(self, ix, xq, yq, tq, BLOCK=128):
        """[number of velocities, number of queries] int32 counts; ix: brc.pixel_index.Index of the counted events"""
        n = xq.numel()
        out = torch.zeros((self.nv, n), dtype=torch.int32, device=xq.device)
        if n:
            _tube_kernel[(triton.cdiv(n, BLOCK), self.nv)](xq, yq, tq, self.dx, self.dy, self.lo, self.hi, self.voff,
                                                          ix.ptr, ix.ts, out, n, ix.nit, W=W_, H=H_, BLOCK=BLOCK)
        return out
