"""Stella Mesh, Variant B (relaxed mesh) -- design note section 4.

Mapping to the design note's rows (what is kept exact, what is relaxed):
  row 1  node alphabet      KEPT: node i's three states are {1, chi_i, chi_i-bar};
                            chi_i's values come from the fixed table (theorem),
                            not learned. RELAXED: the node holds a softmax
                            distribution pi_i over its digits {0, 1, 2}.
  row 2  assembly           KEPT: the global soft character is the PRODUCT of
                            node values; there is no aggregator node and no
                            pooling across nodes.
  row 3  wiring grammar     KEPT by construction: each node has one digit, so
                            configurations are squarefree; the 9-node has its own
                            alphabet.
  row 7  lateral edges      Each node receives, per observed prime, the product
                            of every OTHER node's value (leave-one-out product):
                            peer-to-peer reconciliation, no parent.
  row 11 readout            a_hat(p) = 1 + Psi(p) + conj(Psi(p)) = 1 + 2 Re Psi(p):
                            the factorizing head (base x code x conjugate code).
  row 12 carry the pair     The loss is the minimum over the two orientations;
                            the head is conjugation-invariant.
  sec 6  diversity warning  Initial digit logits get seeded Gaussian noise.
                            Without it, a ramified node starts with pi(1) = pi(2),
                            every node value is real, and the conjugation-symmetric
                            input gives the network no way to pick an orientation.

Phases are complex (Variant B: "let phases range over C"), held as (re, im) pairs.
Weights are shared by all nodes (peers); a node's identity enters only through
its alphabet row, so the same weights run on any number of nodes.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

OMEGA_RE, OMEGA_IM = -0.5, math.sqrt(3) / 2


def alphabet_phases(char_table: torch.Tensor) -> torch.Tensor:
    """(Q, P) int table in {-1, 0, 1, 2} -> (Q, P, 2) value of chi at digit 1."""
    k = char_table.clamp(min=0).float()
    ang = 2 * math.pi * k / 3
    re, im = torch.cos(ang), torch.sin(ang)
    zero = char_table < 0
    re = torch.where(zero, torch.zeros_like(re), re)
    im = torch.where(zero, torch.zeros_like(im), im)
    return torch.stack([re, im], dim=-1)


def cmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.stack([a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1],
                        a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0]], dim=-1)


def leave_one_out_product(v: torch.Tensor, dim: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """v: (..., Q, ..., 2) complex along last axis. Returns (excl, total) where
    excl[i] = prod_{j != i} v[j]. Prefix/suffix products: no division, so a
    node value of 0 (ramified prime) is handled exactly."""
    Q = v.shape[dim]
    one = torch.zeros_like(v.select(dim, 0))
    one[..., 0] = 1.0
    pre = [one]
    for i in range(Q - 1):
        pre.append(cmul(pre[-1], v.select(dim, i)))
    suf = [one]
    for i in range(Q - 1, 0, -1):
        suf.append(cmul(suf[-1], v.select(dim, i)))
    suf = suf[::-1]
    excl = torch.stack([cmul(pre[i], suf[i]) for i in range(Q)], dim=dim)
    total = cmul(pre[-1], v.select(dim, Q - 1))
    return excl, total


class ObsEncoder(nn.Module):
    """Learned perception front end: one token per observed prime."""

    def __init__(self, task: str, n_primes: int, d: int):
        super().__init__()
        self.task = task
        if task == "splitting":
            self.emb = nn.Embedding(3, d)  # a_p in {0, 1, 3} -> class {0, 1, 2}
        elif task == "polynomial":
            self.prime_emb = nn.Embedding(n_primes, d)
            self.mlp = nn.Sequential(nn.Linear(3 + d, 2 * d), nn.GELU(),
                                     nn.Linear(2 * d, 2 * d), nn.GELU(),
                                     nn.Linear(2 * d, d))
        else:
            raise ValueError(task)

    def forward(self, x: torch.Tensor, primes: torch.Tensor) -> torch.Tensor:
        if self.task == "splitting":
            cls = torch.where(x == 3, 2, x.long())  # 0->0, 1->1, 3->2
            return self.emb(cls)
        # x: (B, P, 3) residues; normalise by p
        r = x.float() / primes.float().view(1, -1, 1)
        pe = self.prime_emb.weight.unsqueeze(0).expand(x.shape[0], -1, -1)
        return self.mlp(torch.cat([r, pe], dim=-1))


class StellaMeshB(nn.Module):
    def __init__(self, task: str, char_table: torch.Tensor, d: int = 64,
                 rounds: int = 6, init_noise: float = 0.5):
        super().__init__()
        self.register_buffer("chi", alphabet_phases(char_table))  # (Q, P, 2)
        self.register_buffer("is_zero", (char_table < 0).float())  # (Q, P)
        Q, P = char_table.shape
        self.rounds, self.init_noise, self.d = rounds, init_noise, d
        self.obs = ObsEncoder(task, P, d)
        # per (node, prime) edge features: chi(2) zero(1) v(2) excl(2) total(2) pi(3) = 12
        self.edge = nn.Sequential(nn.Linear(12 + d + d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.node = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.to_logits = nn.Linear(d, 3)
        self.h0 = nn.Parameter(torch.zeros(d))

    def node_values(self, pi: torch.Tensor) -> torch.Tensor:
        """pi: (B, Q, 3) -> soft node value v[b, q, p] = pi0 + pi1 chi + pi2 chi-bar."""
        chi = self.chi.unsqueeze(0)  # (1, Q, P, 2)
        conj = torch.stack([chi[..., 0], -chi[..., 1]], dim=-1)
        v = pi[..., 1, None, None] * chi + pi[..., 2, None, None] * conj
        v = v.clone()
        v[..., 0] = v[..., 0] + pi[..., 0, None]
        return v  # (B, Q, P, 2)

    def forward(self, x: torch.Tensor, primes: torch.Tensor, generator: torch.Generator | None = None):
        B = x.shape[0]
        Q, P = self.is_zero.shape
        o = self.obs(x, primes)  # (B, P, d)
        noise = torch.randn((B, Q, 3), generator=generator, device=x.device) if generator is not None \
            else torch.randn((B, Q, 3), device=x.device)
        logits = self.init_noise * noise
        h = self.h0.expand(B, Q, self.d)
        for _ in range(self.rounds):
            pi = logits.softmax(-1)
            v = self.node_values(pi)
            excl, total = leave_one_out_product(v, dim=1)
            feats = torch.cat([
                self.chi.unsqueeze(0).expand(B, -1, -1, -1),
                self.is_zero.unsqueeze(0).unsqueeze(-1).expand(B, -1, -1, 1),
                v, excl,
                total.unsqueeze(1).expand(-1, Q, -1, -1),
                pi.unsqueeze(2).expand(-1, -1, P, -1),
                o.unsqueeze(1).expand(-1, Q, -1, -1),
                h.unsqueeze(2).expand(-1, -1, P, -1),
            ], dim=-1)
            m = self.edge(feats).mean(dim=2)  # mean over this node's own observations
            h = h + self.node(torch.cat([h, m], dim=-1))
            logits = logits + self.to_logits(h)
        pi = logits.softmax(-1)
        _, psi = leave_one_out_product(self.node_values(pi), dim=1)  # (B, P, 2)
        a_hat = 1.0 + 2.0 * psi[..., 0]
        return logits, a_hat


def pair_loss(logits: torch.Tensor, digits: torch.Tensor) -> torch.Tensor:
    """Orientation-free cross-entropy: min over {e, -e mod 3} (row 12)."""
    conj = (-digits.long()) % 3
    ce = lambda t: F.cross_entropy(logits.permute(0, 2, 1), t, reduction="none").sum(-1)
    return torch.minimum(ce(digits.long()), ce(conj)).mean()
