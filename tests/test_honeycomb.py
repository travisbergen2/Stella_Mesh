"""The finite periodic honeycomb against the Lean facts in
IMM_HoneycombAlternation.lean / IMM_TetraOctaRecursion.lean, cell by cell,
and the network's structural properties."""

import itertools

import numpy as np
import pytest
import torch

from honeycomb.lattice import (OCTA_OFFS, SIGNS, Honeycomb, core_corners, orient, refinement,
                               tet_centers, tet_corners)
from honeycomb.net import HoneycombNet, HoneycombPyramid

BOXES = [Honeycomb(4), Honeycomb(6)]


def d2(a, b):
    return int(((np.asarray(a) - np.asarray(b)) ** 2).sum())


@pytest.mark.parametrize("H", BOXES, ids=lambda H: f"L{H.L}")
def test_every_tet_wrapped_by_4_cores(H):
    for t in range(H.n_tets):
        v, up = H.tet_base[t], bool(H.tet_up[t])
        cs, cen = tet_corners(v, up), tet_centers(v, up)
        assert all(d2(a, b) == 2 for a, b in itertools.combinations(cs, 2))        # *_regular
        assert all(c.sum() % 2 == 1 for c in cen)                                  # *Centers_are_cores
        assert len(set(H.tet_core[t])) == 4                                        # four_distinct_cores
        for i in range(4):
            face = np.delete(cs, i, axis=0)
            octa = {tuple(p) for p in core_corners(cen[i])}
            assert all(tuple(p) in octa for p in face)                             # *_faces_on_cores
            assert orient(*face, cs[i]) * orient(*face, cen[i]) < 0                # *_core_opposite_side
            assert H.tet_core[t, i] == H.core_index(cen[i])


@pytest.mark.parametrize("H", BOXES, ids=lambda H: f"L{H.L}")
def test_every_core_wrapped_by_8_tets(H):
    for c in range(H.n_cores):
        cp = H.core_pts[c]
        assert len(set(H.core_tet[c])) == 8                                        # eight_distinct_tets
        for s, sg in enumerate(SIGNS):
            face = np.array([cp + sg[k] * np.eye(3, dtype=int)[k] for k in range(3)])
            apex = cp + sg
            assert all(d2(a, b) == 2 for a, b in itertools.combinations([apex, *face], 2))
            assert orient(*face, apex) * orient(*face, cp) < 0                     # opposite side
            assert apex.sum() % 2 == 0                                              # tip_even
            t = H.core_tet[c, s]
            assert {tuple(p % H.L) for p in tet_corners(H.tet_base[t], bool(H.tet_up[t]))} == \
                   {tuple(p % H.L) for p in [apex, *face]}


@pytest.mark.parametrize("H", BOXES, ids=lambda H: f"L{H.L}")
def test_contacts_are_mutual_and_alternating(H):
    # every face is one tet-against-core contact, seen identically from both sides
    assert H.n_tets == 2 * H.n_cores and 4 * H.n_tets == 8 * H.n_cores
    assert (H.core_slot >= 0).all()
    for t in range(H.n_tets):
        for i in range(4):
            assert H.core_tet[H.tet_core[t, i], H.core_slot[t, i]] == t
    pairs = {(int(t), int(c)) for t in range(H.n_tets) for c in H.tet_core[t]}
    assert len(pairs) == 4 * H.n_tets


def test_stella_spikes_are_cube_corners():
    H = Honeycomb(4)
    c = H.core_index((1, 1, 1))
    tips = {tuple(np.asarray((1, 1, 1)) + s) for s in SIGNS}
    assert tips == set(itertools.product((0, 2), repeat=3))                       # stella_tips_are_cube_corners
    assert len(set(H.core_tet[c])) == 8


@pytest.mark.parametrize("H", BOXES, ids=lambda H: f"L{H.L}")
def test_inversion_is_the_mirror(H):
    tp, cp = H.inversion()
    assert (tp[tp] == np.arange(H.n_tets)).all() and (cp[cp] == np.arange(H.n_cores)).all()
    assert (H.tet_up[tp] != H.tet_up).all()                                        # swaps the polar pair
    for t in range(H.n_tets):
        assert (H.tet_core[tp[t]] == cp[H.tet_core[t]]).all()                     # contacts preserved, slot by slot


def test_refinement_is_exact_partition_conserving_volume():
    coarse, fine = Honeycomb(4), Honeycomb(8)
    tc, cc = refinement(coarse, fine)
    for ch in tc:
        kinds = sorted(k for k, _ in ch)
        assert kinds.count("tet") == 4 and kinds.count("core") == 1                # tet -> 4 tets + 1 core
        assert 4 * 1 + 1 * 4 == 8 * 1                                               # volume x8 at half scale
    for ch in cc:
        kinds = sorted(k for k, _ in ch)
        assert kinds.count("core") == 6 and kinds.count("tet") == 8                # core -> 6 cores + 8 tets
        assert 6 * 4 + 8 * 1 == 8 * 4
    flat = [x for ch in tc + cc for x in ch]
    assert len(flat) == len(set(flat)) == fine.n_tets + fine.n_cores               # every fine cell exactly once


def _rand_inputs(H, B=2, d=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, H.n_tets, d, generator=g), torch.randn(B, H.n_cores, d, generator=g)


def test_mirror_tied_net_commutes_with_inversion():
    H = Honeycomb(4)
    torch.manual_seed(0)
    net = HoneycombNet(H, 3, 16, 2, rounds=2, mirror_tied=True).double()
    tp, cp = H.inversion()
    xt, xc = (x.double() for x in _rand_inputs(H))
    yt, yc = net(xt, xc)
    yt2, yc2 = net(xt[:, tp], xc[:, cp])
    assert torch.allclose(yt2, yt[:, tp], atol=1e-10) and torch.allclose(yc2, yc[:, cp], atol=1e-10)


def test_untied_net_can_tell_the_mirror_pair_apart():
    H = Honeycomb(4)
    torch.manual_seed(0)
    net = HoneycombNet(H, 3, 16, 2, rounds=2, mirror_tied=False).double()
    tp, cp = H.inversion()
    xt, xc = (x.double() for x in _rand_inputs(H))
    yt, _ = net(xt, xc)
    yt2, _ = net(xt[:, tp], xc[:, cp])
    assert not torch.allclose(yt2, yt[:, tp], atol=1e-6)


def test_translation_equivariance():
    H = Honeycomb(6)
    shift = np.array([1, 1, 0])  # even shift: corners->corners, cores->cores
    tperm = np.array([H.tet_index(H.tet_base[t] + shift, bool(H.tet_up[t])) for t in range(H.n_tets)])
    cperm = np.array([H.core_index(p + shift) for p in H.core_pts])
    torch.manual_seed(1)
    net = HoneycombNet(H, 3, 8, 2, rounds=2).double()
    xt, xc = (x.double() for x in _rand_inputs(H))
    yt, yc = net(xt, xc)
    # moving the input moves the output: out'[perm[j]] = out[j] when in'[perm[j]] = in[j]
    xt2, xc2 = torch.empty_like(xt), torch.empty_like(xc)
    xt2[:, tperm], xc2[:, cperm] = xt, xc
    yt2, yc2 = net(xt2, xc2)
    assert torch.allclose(yt2[:, tperm], yt, atol=1e-10) and torch.allclose(yc2[:, cperm], yc, atol=1e-10)


def _dependency(H, rounds, t_out):
    torch.manual_seed(2)
    net = HoneycombNet(H, 1, 8, 1, rounds=rounds).double()
    xt = torch.zeros(1, H.n_tets, 1, dtype=torch.double, requires_grad=True)
    xc = torch.zeros(1, H.n_cores, 1, dtype=torch.double)
    yt, _ = net(xt, xc)
    yt[0, t_out, 0].backward()
    return set(np.nonzero(xt.grad[0, :, 0].abs().numpy() > 1e-12)[0].tolist())


def _ball(H, t, r):
    seen, frontier = {t}, {t}
    for _ in range(r):
        nxt = set()
        for u in frontier:
            for c in H.tet_core[u]:
                nxt.update(int(x) for x in H.core_tet[c])
        frontier = nxt - seen
        seen |= nxt
    return seen


def test_wiring_is_exactly_the_face_contacts():
    """After r rounds a tet depends on exactly the tets within r tet-core-tet hops."""
    H = Honeycomb(6)
    for r in (1, 2):
        assert _dependency(H, r, 0) == _ball(H, 0, r)


def test_full_reach_at_diameter_and_not_before():
    H = Honeycomb(4)
    D = H.diameter_rounds()
    # translation symmetry: every up tet looks like tet 0, every down tet like tet 1
    for t in (0, 1):
        assert len(_dependency(H, D, t)) == H.n_tets
    assert min(len(_dependency(H, D - 1, t)) for t in (0, 1)) < H.n_tets


def test_pyramid_pool_unpool():
    coarse, fine = Honeycomb(4), Honeycomb(8)
    pyr = HoneycombPyramid(coarse, fine)
    assert torch.allclose(pyr.pool.sum(1), torch.ones(pyr.pool.shape[0]))
    assert torch.allclose(pyr.unpool.sum(1), torch.ones(pyr.unpool.shape[0]))   # one parent each
    # a constant field pools and unpools to itself
    t, c = torch.ones(1, fine.n_tets, 2), torch.ones(1, fine.n_cores, 2)
    ct, cc = pyr.down(t, c)
    assert torch.allclose(ct, torch.ones_like(ct)) and torch.allclose(cc, torch.ones_like(cc))
    ft, fc = pyr.up(ct, cc)
    assert torch.allclose(ft, t) and torch.allclose(fc, c)
