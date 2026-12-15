"""Velocity sets and the offset tables of velocity tubes.

A tube of velocity v = (vx, vy), half-width R (pixels), and half-length T (ms) around a query event contains the events
with |dx - vx*dt| <= R, |dy - vy*dt| <= R, and |dt| <= T. For fixed v, R, and T, the integer pixel offsets (dx, dy) and
the integer time interval [lo, hi] that satisfy these conditions depend only on the relative position, so they are
listed once in a table."""
import math


def velocities(speeds, dirs=16):
    """the stationary velocity followed by `dirs` directions for each speed (pixels per ms)"""
    return [(0.0, 0.0)] + [(s * math.cos(2 * math.pi * k / dirs), s * math.sin(2 * math.pi * k / dirs))
                           for s in speeds for k in range(dirs)]


def table(vx, vy, R, T):
    """integer table of (dx, dy, lo, hi) that satisfy the tube conditions"""
    D = int(math.floor(R + max(abs(vx), abs(vy)) * T + 1e-9))
    out = []
    for dx in range(-D, D + 1):
        for dy in range(-D, D + 1):
            lo, hi = -T, T
            for d, v in ((dx, vx), (dy, vy)):
                if abs(v) < 1e-12:
                    if abs(d) > R + 1e-9:
                        lo, hi = 1, 0
                else:
                    a, b = (d - R) / v, (d + R) / v
                    if a > b:
                        a, b = b, a
                    lo = max(lo, math.ceil(a - 1e-9)); hi = min(hi, math.floor(b + 1e-9))
            if lo <= hi:
                out.append((dx, dy, lo, hi))
    return out
