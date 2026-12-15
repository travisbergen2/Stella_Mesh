"""The honeycomb net as the cycle's expectation.

Placement (a design choice, made here): the observer's last K = L internal
readings u (each a point in (-1,1)^2, today = 0) are drawn into the periodic
honeycomb as points
        p = ((u_re + 1) L / 2,  (u_im + 1) L / 2,  age)  +  (1/4, 1/4, 1/4)
with age 0..L-1 wrapping modulo L ("0 is every n moves").  Each point is
written into the cell it falls in (found with the four-coordinate system of
honeycomb.coords: m = floor(x), level k = -sum m); a cell's input is the sum of
(u_re, u_im, 1) over the points in it.  The 1/4 shift keeps "today" (u = 0) off
lattice corners, so every point has one cell.

The net reads the whole honeycomb and its pooled output is a predicted reward
(minus surprise, internal units) for each of the 9 options of
OptimisticExpectation.  Choice = argmax(prediction + hope bonus), the bonus
being the same count-based optimism as before ("hope where unsure").  It learns
online, one gradient step per cycle, only from the option it picked.

Everything is in internal units, so labels cannot reach it (tested).
Not claimed: mirror equivariance (the placement's 1/4 shift breaks it).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .cycle import DIGITS, State
from .lattice import Honeycomb
from .net import HoneycombNet

A = torch.tensor([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)], dtype=torch.float64)


class CellLocator:
    """Vectorised point -> cell index on a periodic Honeycomb (tets first, then cores)."""

    def __init__(self, H: Honeycomb):
        L = H.L
        self.H, self.L = H, L
        even = np.full((L, L, L), -1, dtype=np.int64)
        for i, p in enumerate(H.even_pts):
            even[tuple(p)] = i
        core = np.full((L, L, L), -1, dtype=np.int64)
        for i, p in enumerate(H.core_pts):
            core[tuple(p)] = i
        self.even = torch.from_numpy(even)
        self.core = torch.from_numpy(core)
        self.T = H.n_tets

    def levels(self, p: torch.Tensor):
        x = p.to(torch.float64) @ A.T / 2                 # four coordinates
        m = torch.floor(x)
        k = -m.sum(-1)
        centre = (m + k[..., None] / 4) @ A / 2           # cell centroid, Cartesian
        return k.long(), centre

    def __call__(self, p: torch.Tensor) -> torch.Tensor:
        k, centre = self.levels(p)
        L = self.L
        core_pt = torch.round(centre).long() % L
        up_v = torch.round(centre - 0.5).long() % L
        dn_v = torch.round(centre + 0.5).long() % L
        g = lambda tab, q: tab[q[..., 0], q[..., 1], q[..., 2]]
        idx = torch.where(k == 2, self.T + g(self.core, core_pt),
              torch.where(k == 3, 2 * g(self.even, up_v), 2 * g(self.even, dn_v) + 1))
        return idx


class NetExpectation:
    STEP = 0.5

    def __init__(self, batch: int, L: int = 4, d: int = 32, beta: float = 0.5, lr: float = 3e-3,
                 seed: int = 0, mirror_tied: bool = False, rounds: int | None = None):
        g = torch.manual_seed(seed)
        self.H = Honeycomb(L)
        self.loc = CellLocator(self.H)
        self.K, self.L, self.beta = L, L, beta
        self.net = HoneycombNet(self.H, d_in=3, d=d, d_out=9, rounds=rounds, mirror_tied=mirror_tied)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.options = self.STEP * DIGITS.to(torch.float64)
        self.hist = torch.zeros(batch, self.K, 2, dtype=torch.float64)   # newest last
        self.N = torch.zeros(batch, 9, 9, dtype=torch.float64)
        self.ctx = torch.full((batch,), 4, dtype=torch.long)
        self.choice = torch.full((batch,), 4, dtype=torch.long)
        self.gen = torch.Generator().manual_seed(seed + 1)
        self._pred = None
        self.n_cells = self.H.n_tets + self.H.n_cores

    def cell_inputs(self) -> torch.Tensor:
        B, K, L = self.hist.shape[0], self.K, self.L
        age = torch.arange(K - 1, -1, -1, dtype=torch.float64)          # newest has age 0
        pos = torch.stack([(self.hist[..., 0] + 1) * L / 2,
                           (self.hist[..., 1] + 1) * L / 2,
                           age.expand(B, K) % L], -1) + 0.25
        idx = self.loc(pos)                                               # [B, K]
        feat = torch.cat([self.hist, torch.ones(B, K, 1, dtype=torch.float64)], -1)
        cells = torch.zeros(B, self.n_cells, 3, dtype=torch.float64)
        cells.scatter_add_(1, idx[..., None].expand(B, K, 3), feat)
        return cells.float()

    def __call__(self, state: State) -> torch.Tensor:
        cells = self.cell_inputs()
        T = self.H.n_tets
        out_t, out_c = self.net(cells[:, :T], cells[:, T:])
        pred = torch.cat([out_t, out_c], 1).mean(1)                       # [B, 9]
        b = torch.arange(pred.shape[0])
        N = self.N[b, self.ctx]
        bonus = self.beta * torch.sqrt(torch.log1p(N.sum(1, keepdim=True)) / N.clamp_min(1))
        sc = torch.where(N > 0, pred.detach().double() + bonus, torch.full_like(N, float("inf")))
        top = sc == sc.max(1, keepdim=True).values
        noise = torch.rand(sc.shape, generator=self.gen, dtype=sc.dtype)
        self.choice = torch.where(top, noise, torch.full_like(noise, -1.0)).argmax(1)
        self._pred = pred[b, self.choice]
        return self.options[self.choice]

    def update(self, u: torch.Tensor, e: torch.Tensor) -> None:
        b = torch.arange(u.shape[0])
        reward = -torch.linalg.vector_norm(u - e, dim=1)
        loss = ((self._pred - reward.float()) ** 2).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.last_loss = loss.item()
        self.N[b, self.ctx, self.choice] += 1
        d = torch.round(u / self.STEP).clamp(-1, 1).long()
        self.ctx = (d[:, 0] + 1) * 3 + (d[:, 1] + 1)
        self.hist = torch.cat([self.hist[:, 1:], u.detach()[:, None]], 1)
