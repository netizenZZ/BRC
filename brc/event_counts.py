"""First-stage counts of all events of an EV-UAV stream (346 x 260), each without the event itself:
  Es / Es0  short tubes (+-150 ms, half-width 1.5 px, 65 velocities: stationary + 16 directions x 0.01, 0.02, 0.04,
            0.08 px/ms): maximum over the velocities / stationary count;
  El / El0  long tubes (+-500 ms, half-width 2 px, speeds 0.01, 0.02, 0.03, 0.05 px/ms): the same;
  Eb        box of half-width 8 px, +-150 ms;   nS / nP  boxes of half-width 4 px, +-150 / +-500 ms;
  Eg        box of half-width 2 px, +-25 ms.
lam_gpu is the stream-level rate (median event count per pixel / stream duration in seconds), used by the variants
with a stream-level reference (V2, V3)."""
import torch

from brc.pixel_index import Index
from brc.tube_table import velocities
from brc.tube_triton import TBank
from brc.tube_cuda import CuBank

W_, H_ = 346, 260
SHORT = CuBank(velocities([0.01, 0.02, 0.04, 0.08]), 1.5, 150)
LONG = CuBank(velocities([0.01, 0.02, 0.03, 0.05]), 2.0, 500)
BOX = {"Eb": TBank([(0.0, 0.0)], 8.0, 150), "nS": TBank([(0.0, 0.0)], 4.0, 150), "nP": TBank([(0.0, 0.0)], 4.0, 500),
       "Eg": TBank([(0.0, 0.0)], 2.0, 25)}


def lam_gpu(x, y, t):
    cnt = torch.sort(torch.bincount(y * W_ + x, minlength=W_ * H_)).values; n = cnt.numel()
    return float((cnt[(n - 1) // 2] + cnt[n // 2]).item()) / 2.0 / ((t.max() - t.min()).item() / 1000.0)


@torch.no_grad()
def event_votes(x, y, t):
    ia = Index(x, y, t); q = [v.to(torch.int32).contiguous() for v in (x, y, t)]
    es, es0 = SHORT.max_c0(ia, *q); el, el0 = LONG.max_c0(ia, *q)          # already without the event itself
    o = dict(Es=es, Es0=es0, El=el, El0=el0)
    for k, b in BOX.items():
        o[k] = b.counts(ia, *q)[0] - 1
    return o
