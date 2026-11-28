"""Metrics for the recovery benchmark. The success criterion is exact recovery
of the pair {Psi, Psi-bar}, not a loss value (design note section 5).

The symbolic check is the referee: the model's decoded digits are assembled
exactly (multiplicatively, from the theorem-given alphabet table) and compared
with the observations. Where the oracle says a field is identifiable, a
decoded pair that passes the check is guaranteed correct ("certified"). This
check stands outside the model and is never trained on.
"""

from __future__ import annotations

import numpy as np


def assemble(digits: np.ndarray, char_table: np.ndarray) -> np.ndarray:
    """Exact readout a_p for digit vectors. digits (N, Q) in {0,1,2};
    char_table (Q, P). Returns (N, P) in {0, 1, 3}."""
    D = digits.astype(np.int64)
    T = char_table.astype(np.int64)
    active = D > 0
    zero = (active[:, :, None] & (T < 0)[None]).any(axis=1)
    k = (D[:, :, None] * np.where(T < 0, 0, T)[None]).sum(axis=1) % 3
    return np.where(zero, 1, np.where(k == 0, 3, 0)).astype(np.int8)


def recovery_metrics(pred: np.ndarray, truth: np.ndarray, obs: np.ndarray,
                     ident: np.ndarray, char_table: np.ndarray,
                     probs: np.ndarray | None = None) -> dict:
    pred = pred.astype(np.int64)
    truth = truth.astype(np.int64)
    conj = (-truth) % 3
    exact = (pred == truth).all(1) | (pred == conj).all(1)
    valid = (pred > 0).any(1)
    consistent = valid & (assemble(pred, char_table) == obs).all(1)
    out = {
        "n": int(len(pred)),
        "exact_recovery": float(exact.mean()),
        "grammar_valid": float(valid.mean()),
        "consistent": float(consistent.mean()),
        "certified": float((consistent & ident).mean()),
        "consistent_but_wrong": int((consistent & ~exact).sum()),
        "oracle_ceiling": float(ident.mean()),
    }
    if probs is not None:
        act = truth > 0
        gap = np.abs(probs[..., 1] - probs[..., 2])
        out["collapse_rate_active_nodes"] = float((gap[act] < 0.1).mean()) if act.any() else 0.0
    return out
