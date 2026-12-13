"""Perspective -> expectation -> action -> new perspective, batched and fast.

Design (Travis, 2026-12-13): "cycle perspective, expectation, action, new
perspective really fast", with the observer window doing the selecting and
(2,2) = 0.00 = today.

One cycle, for B independent series at once (torch, CPU or GPU):

  perspective  anchor a_t ("today") and scale c_t (the system's spread);
  expectation  e_t: where the observer expects the next value to read in the
               current window (default: (2,2), i.e. "today stays today";
               a model plugs in here);
  observation  z_{t+1} read in the CURRENT window: w = W(s((z - a_t) / c_t));
               surprise = w - e_t (window units, per coordinate);
  action       the window selects: a_{t+1} = z_{t+1} (the new today is 0.00),
               c_{t+1} = (1 - alpha) c_t + alpha |z_{t+1} - a_t| (floored);
               the previous perspective is not kept (burned);
  new perspective -> next cycle.

Properties (tested): adding a constant to a series, or multiplying it (and the
starting scale) by c > 0, leaves every reading and every surprise unchanged,
so the observer never sees the level or size of the data, only its own window;
negating a series reflects readings about 2.

The scale coordinate s is the seamless one from honeycomb.window; here it is
unrolled to a fixed number of log steps so it runs as plain tensor ops
(SIGMA_STEPS = 6 covers every float64 value, since sigma(1.8e308) < 5).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch

SIGMA_STEPS = 6
FOUR_OVER_PI = 4.0 / math.pi


def sigma_t(r: torch.Tensor) -> torch.Tensor:
    """Seamless super-logarithm, elementwise, r >= 0 (matches window.sigma)."""
    k = torch.zeros_like(r)
    for _ in range(SIGMA_STEPS):
        big = r > 1.0
        r = torch.where(big, torch.log(torch.where(big, r, torch.ones_like(r))), r)
        k = k + big.to(r.dtype)
    return k + r


def s_t(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * sigma_t(x.abs())


def W_t(x: torch.Tensor) -> torch.Tensor:
    return 2.0 + FOUR_OVER_PI * torch.atan(x)


Expectation = Callable[["State"], torch.Tensor]   # returns [B, 2] window coords


@dataclass
class State:
    anchor: torch.Tensor   # [B, 2] (re, im) of today
    scale: torch.Tensor    # [B]


def persistence(state: State) -> torch.Tensor:
    """Default expectation: the next today reads as today, (2, 2)."""
    return torch.full_like(state.anchor, 2.0)


@dataclass
class Cycle:
    alpha: float = 0.1          # how fast the window's scale follows the system
    min_scale: float = 1e-12
    expect: Expectation = persistence

    def start(self, z0: torch.Tensor, scale0: torch.Tensor) -> State:
        return State(anchor=z0.clone(), scale=scale0.clone())

    def step(self, state: State, z_next: torch.Tensor):
        e = self.expect(state)                                  # expectation
        d = (z_next - state.anchor) / state.scale[:, None]
        w = W_t(s_t(d))                                         # reading in current window
        surprise = w - e
        move = torch.linalg.vector_norm(z_next - state.anchor, dim=1)
        scale = ((1 - self.alpha) * state.scale + self.alpha * move).clamp_min(self.min_scale)
        new = State(anchor=z_next, scale=scale)                 # action -> new perspective
        return new, w, e, surprise

    def run(self, z: torch.Tensor, scale0: Optional[torch.Tensor] = None):
        """z: [T, B, 2]. Returns readings, expectations, surprises: [T-1, B, 2]."""
        T, B, _ = z.shape
        if scale0 is None:
            scale0 = torch.ones(B, dtype=z.dtype, device=z.device)
        st = self.start(z[0], scale0)
        ws, es, ss = [], [], []
        for t in range(1, T):
            st, w, e, sp = self.step(st, z[t])
            ws.append(w); es.append(e); ss.append(sp)
        return torch.stack(ws), torch.stack(es), torch.stack(ss)
