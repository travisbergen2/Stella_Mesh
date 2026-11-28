"""Deterministic dataset builder for the recovery benchmark (PROTOCOL.md).

Usage:  python -m stella_mesh.data --out data/stella_v1.npz

Every value written is exact (integers). Two input encodings of the same
fields are stored, one per registered task:
  * splitting  : obs[n, j] = a_p in {0, 1, 3} at the j-th observed prime
  * polynomial : res[n, j] = (b, c, d) mod p_j of the canonical period
                 polynomial x^3 + b x^2 + c x + d
Targets: digits[n, i] in {0, 1, 2}, canonical representative of the pair.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random

import numpy as np

from .arith import CubicField, enumerate_fields, node_set, primes_upto
from .oracle import char_table, identifiable, signature

DEFAULTS = dict(qmax=200, pmax=200, seed=20261128, frac_train=0.8, frac_val=0.1,
                n_t4=5000, n_t5=5000)


def _sample_fields(nodes, t, n, rng):
    """n distinct fields with exactly t active nodes, sampled uniformly."""
    seen, out = set(), []
    while len(out) < n:
        combo = tuple(sorted(rng.sample(nodes, t)))
        rest = tuple(rng.choice((1, 2)) for _ in range(t - 1))
        F = CubicField(combo, (1,) + rest)
        if F not in seen:
            seen.add(F)
            out.append(F)
    return out


def _encode(fields, nodes, primes):
    Q, P = len(nodes), len(primes)
    digits = np.zeros((len(fields), Q), dtype=np.int8)
    obs = np.zeros((len(fields), P), dtype=np.int8)
    res = np.zeros((len(fields), P, 3), dtype=np.int16)
    ident = np.zeros(len(fields), dtype=bool)
    cond = np.zeros(len(fields), dtype=np.int64)
    pos = {q: i for i, q in enumerate(nodes)}
    for n, F in enumerate(fields):
        for q, e in zip(F.nodes, F.digits):
            digits[n, pos[q]] = e
        obs[n] = signature(F, primes)
        b, c, d = F.period_polynomial()
        for j, p in enumerate(primes):
            res[n, j] = (b % p, c % p, d % p)
        ident[n] = identifiable(F, nodes, primes)
        cond[n] = F.conductor
    return dict(digits=digits, obs=obs, res=res, identifiable=ident, conductor=cond)


def build(qmax, pmax, seed, frac_train, frac_val, n_t4, n_t5):
    nodes = node_set(qmax)
    primes = primes_upto(pmax)
    assert all((3 if q == 9 else q) in primes for q in nodes), "every node prime must be observed"
    rng = random.Random(seed)

    small = []
    for t in (1, 2, 3):
        small.extend(enumerate_fields(nodes, t))
    rng.shuffle(small)
    n_tr = int(frac_train * len(small))
    n_va = int(frac_val * len(small))
    splits = {
        "train": small[:n_tr],
        "val": small[n_tr:n_tr + n_va],
        "test_id": small[n_tr + n_va:],
        "test_t4": _sample_fields(nodes, 4, n_t4, rng),
        "test_t5": _sample_fields(nodes, 5, n_t5, rng),
    }
    arrays = {
        "nodes": np.array(nodes, dtype=np.int64),
        "primes": np.array(primes, dtype=np.int64),
        "char_table": char_table(nodes, primes),
    }
    for name, fs in splits.items():
        for k, v in _encode(fs, nodes, primes).items():
            arrays[f"{name}/{k}"] = v
    return arrays


def content_sha256(arrays) -> str:
    """Hash of array names, dtypes, shapes and bytes (not the zip container,
    which carries timestamps). Reproducible across machines."""
    h = hashlib.sha256()
    for k in sorted(arrays.keys()):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode())
        h.update(str(a.dtype.str).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/stella_v1.npz")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    a = ap.parse_args()
    cfg = {k: getattr(a, k) for k in DEFAULTS}
    arrays = build(**cfg)
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, **arrays)
    summary = {"config": cfg, "content_sha256": content_sha256(arrays)}
    for s in ("train", "val", "test_id", "test_t4", "test_t5"):
        summary[s] = {"n": int(len(arrays[f"{s}/digits"])),
                      "identifiable": float(arrays[f"{s}/identifiable"].mean())}
    print(json.dumps(summary, indent=2))
    with open(a.out + ".json", "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
