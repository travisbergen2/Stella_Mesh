import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from stella_mesh.arith import CubicField, enumerate_fields, node_set, primes_upto
from stella_mesh.mesh import StellaMeshB, alphabet_phases, cmul, leave_one_out_product, pair_loss
from stella_mesh.oracle import char_table, signature

NODES = node_set(200)
PRIMES = primes_upto(200)
T = torch.as_tensor(char_table(NODES, PRIMES))


def _digits(F):
    d = np.zeros(len(NODES), dtype=np.int64)
    for q, e in zip(F.nodes, F.digits):
        d[NODES.index(q)] = e
    return d


def test_leave_one_out_product_matches_brute_force():
    g = torch.Generator().manual_seed(0)
    v = torch.randn(3, 5, 4, 2, generator=g)
    v[0, 2, 1] = 0.0  # an exact zero (ramified prime) must not break it
    excl, total = leave_one_out_product(v, dim=1)
    for i in range(5):
        acc = torch.zeros(3, 4, 2)
        acc[..., 0] = 1
        for j in range(5):
            if j != i:
                acc = cmul(acc, v[:, j])
        assert torch.allclose(excl[:, i], acc, atol=1e-5)
    assert torch.allclose(total, cmul(excl[:, 0], v[:, 0]), atol=1e-5)


def test_relaxation_is_exact_at_the_vertices():
    """At one-hot digits the soft mesh reproduces the exact codec: the
    factorizing readout 1 + 2 Re Psi(p) equals a_p at every observed prime."""
    model = StellaMeshB("splitting", T)
    fs = enumerate_fields(NODES, 3)[::97] + [CubicField((7, 9, 199), (1, 2, 1))]
    D = torch.as_tensor(np.stack([_digits(F) for F in fs]))
    pi = torch.nn.functional.one_hot(D, 3).float()
    _, psi = leave_one_out_product(model.node_values(pi), dim=1)
    a_hat = 1 + 2 * psi[..., 0]
    S = torch.as_tensor(np.stack([signature(F, PRIMES) for F in fs])).float()
    assert torch.allclose(a_hat, S, atol=1e-4)


def test_alphabet_phases():
    ph = alphabet_phases(T)
    i, j = NODES.index(7), PRIMES.index(7)
    assert torch.all(ph[i, j] == 0)  # chi_7(7) = 0
    assert torch.allclose(ph.norm(dim=-1)[T >= 0], torch.ones(int((T >= 0).sum())), atol=1e-6)


def test_pair_loss_is_orientation_free():
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(4, len(NODES), 3, generator=g)
    d = torch.as_tensor(np.stack([_digits(F) for F in enumerate_fields(NODES, 2)[:4]]))
    assert torch.allclose(pair_loss(logits, d), pair_loss(logits, (-d) % 3))


@pytest.mark.parametrize("task", ["splitting", "polynomial"])
def test_forward_shapes_and_gradients(task):
    model = StellaMeshB(task, T, d=16, rounds=2)
    fs = enumerate_fields(NODES, 2)[:8]
    primes = torch.as_tensor(PRIMES)
    if task == "splitting":
        x = torch.as_tensor(np.stack([signature(F, PRIMES) for F in fs]))
    else:
        x = torch.as_tensor(np.stack([[[c % p for c in F.period_polynomial()] for p in PRIMES] for F in fs]))
    logits, a_hat = model(x, primes)
    assert logits.shape == (8, len(NODES), 3) and a_hat.shape == (8, len(PRIMES))
    d = torch.as_tensor(np.stack([_digits(F) for F in fs]))
    pair_loss(logits, d).backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_node_permutation_equivariance():
    """Peers: permuting the node universe permutes the outputs (no node is privileged)."""
    torch.manual_seed(0)
    model = StellaMeshB("splitting", T, d=16, rounds=2, init_noise=0.0)
    perm = torch.randperm(len(NODES))
    model_p = StellaMeshB("splitting", T[perm], d=16, rounds=2, init_noise=0.0)
    model_p.load_state_dict({k: v for k, v in model.state_dict().items()
                             if k not in ("chi", "is_zero")}, strict=False)
    fs = enumerate_fields(NODES, 3)[:5]
    x = torch.as_tensor(np.stack([signature(F, PRIMES) for F in fs]))
    primes = torch.as_tensor(PRIMES)
    l1, a1 = model(x, primes)
    l2, a2 = model_p(x, primes)
    assert torch.allclose(l1[:, perm], l2, atol=1e-4)
    assert torch.allclose(a1, a2, atol=1e-4)


def test_registered_training_refuses_without_approval():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    from stella_mesh.train import protocol_status
    if protocol_status()[0]:
        pytest.skip("protocol approved; guard not exercised")
    r = subprocess.run([sys.executable, "-m", "stella_mesh.train", "--task", "splitting"],
                       cwd=root, capture_output=True, text=True)
    assert r.returncode == 2 and "REFUSED" in r.stderr
