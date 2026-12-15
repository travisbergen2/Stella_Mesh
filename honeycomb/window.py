"""Observer window: the whole plane compressed into the square (0,4) x (0,4).

Design (Travis, 2026-12-13):
  "0.00 is a label; (2,2) = 0.00 today; everything is compressed between 0-4,
   squeezing out into decimals and hyperoperations; the numbers go forever in
   all directions."
  "1 step is selected at a time and each selection burns the remaining
   choices"; "it should never notice it is going from scale to scale";
  the selection is made by the observer window.

Pieces already in the Lean files:
* windowMap W(x) = 2 + (4/pi) arctan x sends the real line into (0,4), W(0)=2
  (IMM_NumberlineCompression: windowMap_zero, windowMap_mem_window);
* the anchor (2,2) has tail 0 (IMM_InformationManifold: anchor_tail_at_anchor):
  the point labelled 0.00 is "today", every other label is a displacement;
* ResolutionWindow.resolution: here the number of decimals.

The scale coordinate (the part chosen here)
-------------------------------------------
    sigma(r) = r                    for 0 <= r <= 1
    sigma(r) = 1 + sigma(log r)     for r > 1
    s(x)     = sign(x) * sigma(|x|)

sigma is the linear-approximation super-logarithm (it appears in level-index
arithmetic).  It satisfies the Abel equation
    sigma(exp r) = sigma(r) + 1      for every r > 0,
so moving up one exponential scale is a shift of exactly 1 in s.  sigma is
continuous with a continuous slope at every seam 1, e, e^e, ..., so nothing in
the reading jumps or kinks where one scale hands over to the next: the
observer is never told which scale it is on.  The scale is still recoverable
as floor(s) (`hidden_scale`), but the reading does not show it.

Each unit of s is one step; as s grows, everything below it is squeezed into
less and less of the window (one step at 2 decimals is 0.10 of window near
s = 3.4 and 0.01 near s = 11): the passed choices are burned, in the sense that
the window can no longer resolve them.

The observer window selects: the reading is taken relative to its anchor
("today") and its scale, both set by the whole system.

Reading:  w = (W(s(re d)), W(s(im d))),  d = (z - anchor) / scale.

Symmetries (tested): s and W are odd about 0 / 2, so the mirror z -> -z is
w -> 4 - w (the same reflection about 2 as the honeycomb mirror k -> 4 - k),
and conjugation flips only the imaginary window coordinate.

Scope: the coordinate is applied to the real and imaginary parts separately.
An Abel function for the complex tower z -> (2+i)^z (whose iterates converge to
a fixed point) is a different object and is not built here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

CENTRE = 2.0


def W(x: float) -> float:
    return CENTRE + (4.0 / math.pi) * math.atan(x)


def W_inv(w: float) -> float:
    if not 0.0 < w < 4.0:
        raise ValueError("window value must be inside (0, 4)")
    return math.tan(math.pi * (w - CENTRE) / 4.0)


def sigma(r: float) -> float:
    if r < 0:
        raise ValueError("sigma takes r >= 0")
    k = 0
    while r > 1.0:
        r, k = math.log(r), k + 1
    return k + r


def sigma_inv(t: float) -> float:
    if t < 0:
        raise ValueError("sigma_inv takes t >= 0")
    k = math.floor(t) if t > 1 else 0
    r = t - k
    for _ in range(k):
        r = math.exp(r)          # OverflowError past float range
    return r


def s(x: float) -> float:
    return math.copysign(sigma(abs(x)), x)


def s_inv(t: float) -> float:
    return math.copysign(sigma_inv(abs(t)), t)


def hidden_scale(x: float) -> int:
    """Which exponential scale x is on. Internal only; not part of a reading."""
    return math.floor(sigma(abs(x)))


@dataclass(frozen=True)
class Reading:
    w_re: float
    w_im: float
    decimals: int

    def label(self) -> str:
        f = f"{{:.{self.decimals}f}}"
        return f"({f.format(self.w_re)}, {f.format(self.w_im)})"


def U(x: float) -> float:
    """Label-free window coordinate in (-1, 1): today is 0."""
    return (2.0 / math.pi) * math.atan(x)


@dataclass(frozen=True)
class Observer:
    """Labels are choices (Travis, 2026-12-14): `centre` is what "today" is
    called, `half_width` how wide the window is drawn, `decimals` the
    resolution shown.  Defaults: today = 2 in the window 0-4, 2 decimals."""
    anchor: complex = 0j      # "today"
    scale: float = 1.0        # set by the whole system (e.g. its spread)
    decimals: int = 2
    centre: float = CENTRE
    half_width: float = 2.0

    def coord(self, z: complex) -> tuple[float, float]:
        d = (complex(z) - self.anchor) / self.scale
        return s(d.real), s(d.imag)

    def label(self, u: float) -> float:
        return round(self.centre + self.half_width * u, self.decimals)

    def unlabel(self, w: float) -> float:
        u = (w - self.centre) / self.half_width
        if not -1.0 < u < 1.0:
            raise ValueError("window value must be inside the window")
        return u

    def read(self, z: complex) -> Reading:
        a, b = self.coord(z)
        return Reading(self.label(U(a)), self.label(U(b)), self.decimals)

    def read_towered(self, r: float, height: int) -> float:
        """Window value of the positive real exp^height(r), r > 0, without
        computing it (it may be far past float range): s = height + sigma(r)."""
        if r <= 0:
            raise ValueError("needs r > 0")
        return self.label(U(height + sigma(r)))

    def expand(self, reading: Reading) -> complex:
        """Back to a value, to the reading's resolution."""
        to_s = lambda w: s_inv(math.tan(math.pi / 2 * self.unlabel(w)))
        d = complex(to_s(reading.w_re), to_s(reading.w_im))
        return d * self.scale + self.anchor
