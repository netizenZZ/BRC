"""The three scales of matched-velocity seed counts (brc.velocity_grid). Every grid covers |vx|, |vy| <= 0.16 px/ms with a
step that satisfies dv*T/2 <= R:
  s: +-150 ms, R 1.5, dv 0.02 (17 x 17 velocities);  m: +-250 ms, R 2, dv 0.016 (21 x 21);  l: +-500 ms, R 2, dv 0.008 (41 x 41).
WIDE counts the seeds in a stationary box of half-width 12 px over the same time window; it estimates the local seed
density against which the matched count is standardized."""
from brc.velocity_grid import VelocityGrid
from brc.tube_triton import TBank

CFG = {"s": VelocityGrid(1.5, 150, 0.16, 0.02, 1.0, 3.5), "m": VelocityGrid(2.0, 250, 0.16, 0.016, 1.0, 3.5),
       "l": VelocityGrid(2.0, 500, 0.16, 0.008, 1.0, 3.5)}
WIDE = {nm: TBank([(0.0, 0.0)], 12.0, h.T) for nm, h in CFG.items()}
