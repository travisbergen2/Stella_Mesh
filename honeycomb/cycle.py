"""Perspective -> expectation -> action -> new perspective, batched and fast.

Design (Travis, 2026-12-13): "cycle perspective, expectation, action, new
perspective really fast", with the observer window doing the selecting and
(2,2) = 0.00 = today.

One cycle, for B independent series at once (torch, CPU or GPU):

  perspective  anchor a_t ("today") and scale c_t (the system's spread);
  expectation  e_t: where the observer expects the next value to read in the
               current window (default: (2,2), "today stays today";
               OptimisticExpectation: hope where unsure; a model plugs in here);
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

Labels (Travis, 2026-12-14: "0.00 is a choice ... it's a resolution choice"):
the cycle works only in label-free internal units u = (2/pi) arctan(s) in
(-1, 1), u = 0 being "today".  Where today is drawn, how wide the window is
and how many decimals are shown are a `Labelling` applied to the outputs only.
Every internal choice, and the surprise in internal units, is unchanged by
relabelling (tested).  The default labelling is today at 2, window 0-4.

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


def U_t(x: torch.Tensor) -> torch.Tensor:
    """Label-free internal window coordinate in (-1, 1); U(0) = 0, U(+-1) = +-1/2."""
    return (2.0 / math.pi) * torch.atan(x)


def W_t(x: torch.Tensor) -> torch.Tensor:
    """Default-labelled window (today at 2, window 0-4)."""
    return DEFAULT_LABELS.apply(U_t(x))


@dataclass(frozen=True)
class Labelling:
    """How internal units are written down: a pure display choice."""
    centre: float = 2.0        # label of "today"
    half_width: float = 2.0    # window = (centre - half_width, centre + half_width)
    decimals: Optional[int] = None

    def apply(self, u: torch.Tensor) -> torch.Tensor:
        w = self.centre + self.half_width * u
        return torch.round(w, decimals=self.decimals) if self.decimals is not None else w

    def remove(self, w: torch.Tensor) -> torch.Tensor:
        return (w - self.centre) / self.half_width


DEFAULT_LABELS = Labelling()

Expectation = Callable[["State"], torch.Tensor]   # returns [B, 2] internal units


@dataclass
class State:
    anchor: torch.Tensor   # [B, 2] (re, im) of today
    scale: torch.Tensor    # [B]


def persistence(state: State) -> torch.Tensor:
    """Default expectation: the next today reads as today (u = 0)."""
    return torch.zeros_like(state.anchor)


@dataclass
class Cycle:
    alpha: float = 0.1          # how fast the window's scale follows the system
    min_scale: float = 1e-12
    expect: Expectation = persistence
    labels: Labelling = DEFAULT_LABELS

    def start(self, z0: torch.Tensor, scale0: torch.Tensor) -> State:
        return State(anchor=z0.clone(), scale=scale0.clone())

    def step_internal(self, state: State, z_next: torch.Tensor):
        """One cycle in label-free units: (new state, reading u, expectation e_u)."""
        e = self.expect(state)                                  # expectation
        d = (z_next - state.anchor) / state.scale[:, None]
        u = U_t(s_t(d))                                         # reading in current window
        move = torch.linalg.vector_norm(z_next - state.anchor, dim=1)
        scale = ((1 - self.alpha) * state.scale + self.alpha * move).clamp_min(self.min_scale)
        new = State(anchor=z_next, scale=scale)                 # action -> new perspective
        if hasattr(self.expect, "update"):
            self.expect.update(u, e)
        return new, u, e

    def step(self, state: State, z_next: torch.Tensor):
        """One cycle, outputs written in this cycle's labelling."""
        new, u, e = self.step_internal(state, z_next)
        L = self.labels
        return new, L.apply(u), L.apply(e), L.half_width * (u - e)

    def run(self, z: torch.Tensor, scale0: Optional[torch.Tensor] = None):
        """z: [T, B, 2]. Returns labelled readings, expectations, surprises: [T-1, B, 2]."""
        T, B, _ = z.shape
        if scale0 is None:
            scale0 = torch.ones(B, dtype=z.dtype, device=z.device)
        st = self.start(z[0], scale0)
        ws, es, ss = [], [], []
        for t in range(1, T):
            st, w, e, sp = self.step(st, z[t])
            ws.append(w); es.append(e); ss.append(sp)
        return torch.stack(ws), torch.stack(es), torch.stack(ss)


DIGITS = torch.tensor([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)])   # 9 cells, index 4 = (0,0)


class OptimisticExpectation:
    """Optimism under uncertainty ("hope where unsure"), Travis 2026-12-13.

    Options: the 9 internal points (d1, d2) * STEP, d in {-1,0,1}, STEP = 1/2 =
    U(s = 1): one balanced-ternary step of one scale unit per coordinate
    (drawn as 2 +- 1 in the default labelling).  Context: the option cell the
    last reading landed in.  Everything here is in label-free units, so beta
    means the same thing under every labelling.
    Each cycle it picks, for its context,
        argmax  mean_reward + beta * sqrt(log(1 + n_context) / n_option),
    with never-tried options scoring +inf (so they are tried first).  Reward
    is minus the surprise distance |w - e|.  It learns only from the option it
    picked; the other options are not updated that cycle.  The bonus depends
    only on counts, never on direction, so there is no up/down lean.
    Exact ties are broken at random (seeded).
    """

    STEP = 0.5

    def __init__(self, batch: int, beta: float = 0.5, seed: int = 0,
                 dtype=torch.float64, device=None):
        self.beta = beta
        self.options = self.STEP * DIGITS.to(dtype=dtype, device=device)         # [9,2]
        self.N = torch.zeros(batch, 9, 9, dtype=dtype, device=device)
        self.R = torch.zeros(batch, 9, 9, dtype=dtype, device=device)
        self.ctx = torch.full((batch,), 4, dtype=torch.long, device=device)
        self.choice = torch.full((batch,), 4, dtype=torch.long, device=device)
        self.gen = torch.Generator(device=device or "cpu").manual_seed(seed)

    def scores(self) -> torch.Tensor:
        b = torch.arange(self.N.shape[0], device=self.N.device)
        N, R = self.N[b, self.ctx], self.R[b, self.ctx]                           # [B,9]
        n_ctx = N.sum(1, keepdim=True)
        mean = torch.where(N > 0, R / N.clamp_min(1), torch.zeros_like(R))
        bonus = self.beta * torch.sqrt(torch.log1p(n_ctx) / N.clamp_min(1))
        return torch.where(N > 0, mean + bonus, torch.full_like(R, float("inf")))

    def __call__(self, state: State) -> torch.Tensor:
        sc = self.scores()
        top = sc == sc.max(1, keepdim=True).values
        noise = torch.rand(sc.shape, generator=self.gen, dtype=sc.dtype, device=sc.device)
        self.choice = torch.where(top, noise, torch.full_like(noise, -1.0)).argmax(1)
        return self.options[self.choice]

    def update(self, w: torch.Tensor, e: torch.Tensor) -> None:
        b = torch.arange(w.shape[0], device=w.device)
        reward = -torch.linalg.vector_norm(w - e, dim=1)
        self.N[b, self.ctx, self.choice] += 1
        self.R[b, self.ctx, self.choice] += reward
        d = torch.round(w / self.STEP).clamp(-1, 1).long()                      # new context
        self.ctx = (d[:, 0] + 1) * 3 + (d[:, 1] + 1)
