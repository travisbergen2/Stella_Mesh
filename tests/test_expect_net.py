import random
from fractions import Fraction as F

import numpy as np
import torch

from honeycomb import coords as Q
from honeycomb.cycle import Cycle, Labelling
from honeycomb.expect_net import CellLocator, NetExpectation
from honeycomb.lattice import Honeycomb, core_corners, tet_corners

F64 = torch.float64


def test_locator_matches_exact_cells():
    H = Honeycomb(4)
    loc = CellLocator(H)
    rng = random.Random(0)
    pts = [tuple(F(rng.randint(0, 4 * 997 - 1), 997) for _ in range(3)) for _ in range(2000)]
    idx = loc(torch.tensor([[float(c) for c in p] for p in pts], dtype=F64)).tolist()
    for p, i in zip(pts, idx):
        m, k = Q.cell_of(Q.to_quad(p))
        corners = {Q.from_quad(c) for c in Q.cell_corners(m, k)}
        if i >= H.n_tets:
            cell = core_corners(H.core_pts[i - H.n_tets])
        else:
            cell = tet_corners(H.tet_base[i], bool(H.tet_up[i]))
        want = {tuple(int(c) % 4 for c in q) for q in corners}
        got = {tuple(int(c) % 4 for c in q) for q in cell}
        assert want == got, (p, m, k, i)


def climb(T=300, B=8):
    t = torch.arange(T, dtype=F64)[:, None, None]
    return torch.cat([t * 3.0, torch.zeros(T, 1, 1, dtype=F64)], 2).expand(T, B, 2).clone()


def test_net_expectation_learns_a_steady_pattern():
    z = climb()
    ne = NetExpectation(8, seed=0)
    w, e, sp = Cycle(expect=ne).run(z, scale0=torch.full((8,), 3.0, dtype=F64))
    late = e[-100:]
    assert ((late[..., 0] == 3.0) & (late[..., 1] == 2.0)).double().mean() > 0.9
    assert sp[-100:].abs().mean() < 0.1 * sp[:20].abs().mean()


def test_net_expectation_is_label_invariant():
    g = torch.Generator().manual_seed(3)
    z = torch.cumsum(torch.randn(120, 4, 2, generator=g, dtype=F64), 0)
    seqs = []
    for L in (Labelling(), Labelling(centre=0.0, half_width=1.0, decimals=4), Labelling(centre=-9.0, half_width=300.0)):
        ne = NetExpectation(4, seed=5)
        cyc = Cycle(expect=ne, labels=L)
        st = cyc.start(z[0], torch.ones(4, dtype=F64))
        ch = []
        for t in range(1, 120):
            st, *_ = cyc.step(st, z[t])
            ch.append(ne.choice.clone())
        seqs.append(torch.stack(ch))
    assert torch.equal(seqs[0], seqs[1]) and torch.equal(seqs[0], seqs[2])


def test_tries_every_option_first_in_a_new_context():
    z = torch.zeros(12, 1, 2, dtype=F64)
    ne = NetExpectation(1, seed=2)
    Cycle(expect=ne).run(z)
    assert torch.all(ne.N[0, 4] >= 1)
