"""Exact symbolic decoder (the oracle / ceiling for the recovery benchmark).

Given the observations a_p at the observed primes, return every cyclic cubic
field (conjugate pair) in the node universe that is consistent with them.

This uses the theorem-given structure only (node alphabets, conductor grammar,
multiplicative assembly). It is not the model under test; it states what the
data can and cannot decide. A field whose observation vector is shared with
another field is *unidentifiable* at that prime budget: by the sealed-room
argument (SealedRoom.no_inside_test), no decoder of any kind, learned or not,
can separate the two.
"""

from __future__ import annotations

import itertools

import numpy as np

from .arith import NINE, CubicField, ind3_table, node_prime


def char_table(nodes: list[int], primes: list[int]) -> np.ndarray:
    """T[i, j] = ind(primes[j]) mod 3 at node nodes[i], or -1 where chi = 0."""
    T = np.empty((len(nodes), len(primes)), dtype=np.int8)
    for i, q in enumerate(nodes):
        t = ind3_table(q)
        for j, p in enumerate(primes):
            T[i, j] = t[p % q]
    return T


def signature(field: CubicField, primes: list[int]) -> np.ndarray:
    return np.array([field.a_p(p) for p in primes], dtype=np.int8)


def active_nodes_from_obs(obs: np.ndarray, nodes: list[int], primes: list[int]) -> tuple[int, ...]:
    """Ramified rational primes (a_p == 1) -> active nodes. Requires every
    node's prime to be among the observed primes."""
    pidx = {p: j for j, p in enumerate(primes)}
    act = []
    for q in nodes:
        j = pidx[node_prime(q)]
        if obs[j] == 1:
            act.append(q)
    return tuple(sorted(act))


def decode(obs: np.ndarray, nodes: list[int], primes: list[int]) -> list[CubicField]:
    """All conjugate pairs consistent with obs."""
    act = active_nodes_from_obs(obs, nodes, primes)
    if not act:
        return []
    # Any ramified prime outside the node universe would make obs inconsistent.
    node_primes = {node_prime(q) for q in nodes}
    for j, p in enumerate(primes):
        if obs[j] == 1 and p not in node_primes:
            return []
    idx = [nodes.index(q) for q in act]
    T = char_table(list(act), primes)
    out = []
    for rest in itertools.product((1, 2), repeat=len(act) - 1):
        e = np.array((1,) + rest, dtype=np.int64)
        zero = (T < 0).any(axis=0)
        k = (e[:, None] * np.where(T < 0, 0, T)).sum(axis=0) % 3
        pred = np.where(zero, 1, np.where(k == 0, 3, 0))
        if np.array_equal(pred, obs):
            out.append(CubicField(act, tuple(int(x) for x in e)))
    del idx
    return out


def identifiable(field: CubicField, nodes: list[int], primes: list[int]) -> bool:
    cands = decode(signature(field, primes), nodes, primes)
    return len(cands) == 1 and cands[0] == field
