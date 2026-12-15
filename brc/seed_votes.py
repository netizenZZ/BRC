"""Second-stage seed counts of all events, each without the event itself (hi marks the seeds):
  Ss / Ss0   short tubes (as Es / Es0 in brc.event_counts) over the seeds: maximum over the velocities / stationary;
  Sl / Sl0   long tubes over the seeds;
  Sb4 / Sp4 / Sb8   seeds in the boxes of nS / nP / Eb (half-width 4 px +-150 ms, 4 px +-500 ms, 8 px +-150 ms);
  Sg / Si4   seeds in the boxes of half-width 2 px +-25 ms and 4 px +-50 ms;
  Ei4        events in the box of half-width 4 px +-50 ms."""
import torch

from brc.pixel_index import Index
from brc.tube_table import velocities
from brc.tube_triton import TBank
from brc.tube_cuda import CuBank

SHORT = CuBank(velocities([0.01, 0.02, 0.04, 0.08]), 1.5, 150)
LONG = CuBank(velocities([0.01, 0.02, 0.03, 0.05]), 2.0, 500)
BOX4 = TBank([(0.0, 0.0)], 4.0, 150); BOXP = TBank([(0.0, 0.0)], 4.0, 500); BOX8 = TBank([(0.0, 0.0)], 8.0, 150)
GATE = TBank([(0.0, 0.0)], 2.0, 25); BOXI = TBank([(0.0, 0.0)], 4.0, 50)
SEEDK = ("Ss", "Ss0", "Sl", "Sl0", "Sb4", "Sp4", "Sb8", "Sg", "Si4", "Ei4")


def seed_votes(x, y, t, hi):
    n = x.numel()
    if not bool(hi.any()):
        o = {k: torch.zeros(n, dtype=torch.int32, device=x.device) for k in SEEDK}
        q = [v.to(torch.int32).contiguous() for v in (x, y, t)]
        o["Ei4"] = BOXI.counts(Index(x, y, t), *q)[0] - 1
        return o
    ih = Index(x[hi], y[hi], t[hi]); q = [v.to(torch.int32).contiguous() for v in (x, y, t)]
    own = hi.to(torch.int32)
    ms, s0 = SHORT.max_c0(ih, *q); ml, l0 = LONG.max_c0(ih, *q)      # these subtract 1 (query assumed indexed): add it back for non-seeds
    add = 1 - own
    return dict(Ss=ms + add, Ss0=s0 + add, Sl=ml + add, Sl0=l0 + add,
                Sb4=BOX4.counts(ih, *q)[0] - own, Sp4=BOXP.counts(ih, *q)[0] - own, Sb8=BOX8.counts(ih, *q)[0] - own,
                Sg=GATE.counts(ih, *q)[0] - own, Si4=BOXI.counts(ih, *q)[0] - own, Ei4=BOXI.counts(Index(x, y, t), *q)[0] - 1)
