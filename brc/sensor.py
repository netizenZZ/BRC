"""Sensor size and the sort key of events.

EV-UAV: 346 x 260 pixels. Times are integer milliseconds below T_ (every stream or segment lasts at most 8.192 s).
brc.esuav.core sets W_ and H_ to 1280 x 720 before it imports the counting modules, because they bind these values when
they are imported."""
import torch

W_, H_, T_ = 346, 260, 8192


def keys(x, y, t):
    return ((y * W_ + x) * T_ + t).sort().values
