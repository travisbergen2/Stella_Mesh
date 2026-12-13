"""HoneycombNet: a neural architecture whose wiring is the tetra-core honeycomb.

Structural rules, each taken from a Lean-checked fact and tested here:
  * Alternation (HoneycombAlternation): every contact is a tet against a core.
    A round is  tets -> cores  then  cores -> tets.  No tet-tet or core-core edges.
  * Contact slots: a tet sends/receives through its 4 faces (slot i = face i),
    a core through its 8 faces (slot s = sign triple). Each slot has its own
    weights, shared by every cell (translation equivariance: a 3D convolution
    on the honeycomb).
  * Mirror (TetraOctaRecursion.mirror, the 3D conjugation): with
    mirror_tied=True the weights are tied so that central inversion
    (up(v) <-> down(-v), core c <-> core -c) commutes with the network exactly.
    With mirror_tied=False the two orientations are told apart by a learned
    orientation embedding (the "two polar tetrahedra" carry different roles).
  * Scales (TetraOctaRecursion): `HoneycombPyramid` pools a fine honeycomb into a
    coarse one of half the side and back, using the exact refinement
    (tet = 4 tets + 1 core, core = 6 cores + 8 tets), weighted by volume.

What is NOT claimed: that this architecture is universal. See PROTOCOL_HONEYCOMB.md.
The precondition it can be tested for is reach: after `diameter_rounds` rounds
every cell's output depends on every cell's input (tested).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .lattice import CORE_VOLUME, SIGNS, TET_VOLUME, Honeycomb, refinement


def _mlp(d_in, d, d_out):
    return nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d_out))


class HoneycombLayer(nn.Module):
    """One round: tets -> cores, then cores -> tets."""

    def __init__(self, H: Honeycomb, d: int, mirror_tied: bool = False):
        super().__init__()
        self.register_buffer("core_tet", torch.as_tensor(H.core_tet))  # (C, 8)
        self.register_buffer("tet_core", torch.as_tensor(H.tet_core))  # (T, 4)
        self.mirror_tied = mirror_tied
        # core slot s and -s share weights when tied (inversion maps slot s to -s)
        if mirror_tied:
            neg = [int(np.nonzero((SIGNS == -SIGNS[s]).all(1))[0][0]) for s in range(8)]
            group = [min(s, neg[s]) for s in range(8)]
            uniq = sorted(set(group))
            self.register_buffer("core_slot_w", torch.as_tensor([uniq.index(g) for g in group]))
            n_core_w = len(uniq)
        else:
            self.register_buffer("core_slot_w", torch.arange(8))
            n_core_w = 8
        self.W_core = nn.Parameter(torch.randn(n_core_w, d, d) / np.sqrt(8 * d))
        # tet face i: up(v) slot i <-> down(-v) slot i under inversion, so one set suffices
        self.W_tet = nn.Parameter(torch.randn(4, d, d) / np.sqrt(4 * d))
        self.core_up = _mlp(2 * d, 2 * d, d)
        self.tet_up = _mlp(2 * d, 2 * d, d)
        self.norm_c = nn.LayerNorm(d)
        self.norm_t = nn.LayerNorm(d)

    def forward(self, tet_h: torch.Tensor, core_h: torch.Tensor):
        # tet_h (B, T, d), core_h (B, C, d)
        nb = tet_h[:, self.core_tet]  # (B, C, 8, d)
        W = self.W_core[self.core_slot_w]  # (8, d, d)
        msg = torch.einsum("bcsd,sde->bce", nb, W)
        core_h = core_h + self.core_up(torch.cat([self.norm_c(core_h), msg], -1))
        nb = core_h[:, self.tet_core]  # (B, T, 4, d)
        msg = torch.einsum("btid,ide->bte", nb, self.W_tet)
        tet_h = tet_h + self.tet_up(torch.cat([self.norm_t(tet_h), msg], -1))
        return tet_h, core_h


class HoneycombNet(nn.Module):
    """Input and output live on cells. `tet_in` (B, T, d_in) and `core_in`
    (B, C, d_in) are the per-cell inputs (zeros where a cell has no input);
    the output is a per-cell readout (B, T, d_out), (B, C, d_out)."""

    def __init__(self, H: Honeycomb, d_in: int, d: int, d_out: int, rounds: int | None = None,
                 mirror_tied: bool = False):
        super().__init__()
        self.H = H
        self.rounds = rounds if rounds is not None else H.diameter_rounds()
        self.mirror_tied = mirror_tied
        self.enc_t = nn.Linear(d_in, d)
        self.enc_c = nn.Linear(d_in, d)
        self.orient = None if mirror_tied else nn.Embedding(2, d)
        self.register_buffer("tet_down", torch.as_tensor((~H.tet_up).astype(np.int64)))
        self.layers = nn.ModuleList(HoneycombLayer(H, d, mirror_tied) for _ in range(self.rounds))
        self.dec_t = nn.Linear(d, d_out)
        self.dec_c = nn.Linear(d, d_out)

    def forward(self, tet_in: torch.Tensor, core_in: torch.Tensor):
        tet_h, core_h = self.enc_t(tet_in), self.enc_c(core_in)
        if self.orient is not None:
            tet_h = tet_h + self.orient(self.tet_down)
        for layer in self.layers:
            tet_h, core_h = layer(tet_h, core_h)
        return self.dec_t(tet_h), self.dec_c(core_h)


class HoneycombPyramid(nn.Module):
    """Exact two-scale pooling between a fine honeycomb (side 2L) and a coarse
    one (side L): each coarse cell is the volume-weighted mean of its children
    (tet: 4 tets of 1/8 + 1 core of 4/8; core: 6 cores of 4/8 + 8 tets of 1/8,
    volumes from TetraOctaRecursion), and unpooling copies a parent to its children."""

    def __init__(self, coarse: Honeycomb, fine: Honeycomb):
        super().__init__()
        tc, cc = refinement(coarse, fine)
        Tf, Cf = fine.n_tets, fine.n_cores
        rows, cols, vals = [], [], []
        for parents, off in ((tc, 0), (cc, coarse.n_tets)):
            for p, ch in enumerate(parents):
                total = sum(TET_VOLUME if k == "tet" else CORE_VOLUME for k, _ in ch)
                for k, j in ch:
                    rows.append(off + p)
                    cols.append(j if k == "tet" else Tf + j)
                    vals.append((TET_VOLUME if k == "tet" else CORE_VOLUME) / total)
        n_c, n_f = coarse.n_tets + coarse.n_cores, Tf + Cf
        P = torch.zeros(n_c, n_f)
        P[rows, cols] = torch.tensor(vals)
        self.register_buffer("pool", P)                      # rows sum to 1
        self.register_buffer("unpool", (P > 0).float().T)    # each fine cell has one parent
        self.Tc, self.Tf = coarse.n_tets, Tf

    def down(self, tet_h, core_h):
        x = torch.cat([tet_h, core_h], 1)
        y = torch.einsum("cf,bfd->bcd", self.pool, x)
        return y[:, :self.Tc], y[:, self.Tc:]

    def up(self, tet_h, core_h):
        x = torch.cat([tet_h, core_h], 1)
        y = torch.einsum("fc,bcd->bfd", self.unpool, x)
        return y[:, :self.Tf], y[:, self.Tf:]
