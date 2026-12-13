"""Observer window: the whole plane compressed into the square (0,4) x (0,4).

Reading of the design (Travis, 2026-12-13): "0.00 is a label; (2,2) = 0.00
today; everything is compressed between 0-4, squeezing out into decimals and
hyperoperations; the numbers go forever in all directions."

Pieces, each already in the Lean files:
* windowMap W(x) = 2 + (4/pi) arctan x sends the real line into (0,4), W(0)=2
  (IMM_NumberlineCompression: windowMap_zero, windowMap_mem_window);
* the anchor (2,2) has tail 0 (IMM_InformationManifold: anchor_tail_at_anchor),
  so the point labelled 0.00 is "today", and every other label is a signed
  displacement from it;
* a ResolutionWindow carries a resolution, here a number of decimals;
* a RenderedScalar carries an OperationLevel, here the hyperoperation level.

The rule that ties them together (the part that is a choice, made here):
* a complex value z is read relative to the anchor and a scale set by the
  whole system: d = (z - anchor) / scale;
* both coordinates are compressed with W, so (re, im) -> (W(re), W(im)) and
  d = 0 lands on (2,2);
* with p decimals, a unit step at x is still visible while W'(x) >= 10^-p,
  i.e. |x| <= R_p = sqrt(4 / (pi 10^-p) - 1)  (R_2 ~ 11.2);
* when a coordinate is beyond R_p the observer goes up one level: both
  coordinates are replaced by L(x) = sign(x) log(1 + |x|) and the test repeats.
  Each level is one logarithm, the inverse of one exponentiation, so the level
  counts how many exponentials tall the value is: a tetration height.
  Resolution is the price: at level n a visible step is a step of the n-times
  logged value, a ratio, not an amount.

Symmetries (tested): W(-x) = 4 - W(x), so the mirror x -> -x is w -> 4 - w, the
same reflection about 2 as the honeycomb level mirror k -> 4 - k; conjugation
flips only the imaginary window coordinate; L is odd, so levels respect both.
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


def L(x: float) -> float:
    """One level up: odd, fixes 0, inverse of E."""
    return math.copysign(math.log1p(abs(x)), x)


def E(y: float) -> float:
    """One level down: inverse of L."""
    return math.copysign(math.expm1(abs(y)), y)


def visible_radius(decimals: int) -> float:
    """Largest |x| at which a unit step still moves W by at least 10^-decimals."""
    return math.sqrt(4.0 / (math.pi * 10.0 ** -decimals) - 1.0)


@dataclass(frozen=True)
class Reading:
    level: int          # hyperoperation level (number of logs taken)
    w_re: float         # window coordinate in (0,4), rounded to `decimals`
    w_im: float
    decimals: int

    def label(self) -> str:
        f = f"{{:.{self.decimals}f}}"
        return f"L{self.level} ({f.format(self.w_re)}, {f.format(self.w_im)})"


@dataclass(frozen=True)
class Observer:
    anchor: complex = 0j      # "today": the value read as (2,2), label 0.00
    scale: float = 1.0        # set by the whole system (e.g. its spread)
    decimals: int = 2

    def read(self, z: complex, level: int = 0) -> Reading:
        """Compress z. `level` > 0 means z is given already logged that many times."""
        d = (complex(z) - self.anchor) / self.scale if level == 0 else complex(z)
        x, y = d.real, d.imag
        R = visible_radius(self.decimals)
        while max(abs(x), abs(y)) > R:
            x, y, level = L(x), L(y), level + 1
        r = lambda v: round(W(v), self.decimals)
        return Reading(level, r(x), r(y), self.decimals)

    def expand(self, reading: Reading) -> complex:
        """Back to a value (to the reading's resolution). Overflows to inf when
        the value is beyond float range; the reading itself never does."""
        x, y = W_inv(reading.w_re), W_inv(reading.w_im)
        for _ in range(reading.level):
            x, y = E(x), E(y)
        return complex(x, y) * self.scale + self.anchor
