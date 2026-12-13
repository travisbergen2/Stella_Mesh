"""Checks of the four-coordinate digit system against the Lean cell definitions."""
import itertools
import random
from fractions import Fraction as F

import numpy as np
import pytest

from honeycomb import coords as Q
from honeycomb.lattice import core_corners, tet_corners

BOX = range(-3, 4)


def as_set(points):
    return {tuple(F(int(c)) for c in p) for p in points}


def quad_set(points):
    return {Q.to_quad(p) for p in points}


def test_isometry_and_inverse():
    rng = random.Random(0)
    for _ in range(200):
        p = tuple(F(rng.randint(-40, 40), rng.randint(1, 9)) for _ in range(3))
        x = Q.to_quad(p)
        assert sum(x) == 0
        assert Q.from_quad(x) == p
        assert sum(c * c for c in x) == sum(c * c for c in p)


def test_corners_are_exactly_the_integer_points():
    for p in itertools.product(BOX, repeat=3):
        x = Q.to_quad(p)
        integral = all(c.denominator == 1 for c in x)
        assert integral == (sum(p) % 2 == 0)
    for m in itertools.product(BOX, repeat=3):
        x = (*m, -sum(m))
        p = Q.from_quad(x)
        assert all(c.denominator == 1 for c in p) and sum(p) % 2 == 0


@pytest.mark.parametrize("up,level", [(True, 3), (False, 1)])
def test_every_tet_is_a_level_cell(up, level):
    for v in itertools.product(BOX, repeat=3):
        if sum(v) % 2:
            continue
        corners = tet_corners(np.array(v), up)
        centre = tuple(F(int(c)) for c in corners.sum(0))
        centre = tuple(c / 4 for c in centre)
        m, k = Q.cell_of(Q.to_quad(centre))
        assert k == level
        assert set(Q.cell_corners(m, k)) == quad_set(as_set(corners))
        assert Q.cell_center(m, k) == Q.to_quad(centre)


def test_every_core_is_a_level_two_cell():
    for c in itertools.product(BOX, repeat=3):
        if sum(c) % 2 == 0:
            continue
        m, k = Q.cell_of(Q.to_quad(c))
        assert k == 2
        assert set(Q.cell_corners(m, k)) == quad_set(as_set(core_corners(np.array(c))))
        assert Q.cell_center(m, k) == Q.to_quad(c)


def test_every_digit_vector_names_a_lattice_cell():
    """Bijection: (m, k) with k in {1,2,3} <-> a tet or core of the packing."""
    for m3 in itertools.product(range(-2, 3), repeat=3):
        for k in (1, 2, 3):
            m = (*m3, -k - sum(m3))
            centre = Q.from_quad(Q.cell_center(m, k))
            if k == 2:
                assert all(c.denominator == 1 for c in centre) and sum(centre) % 2 == 1
            else:
                v = tuple(c - F(1, 2) if k == 3 else c + F(1, 2) for c in centre)
                assert all(c.denominator == 1 for c in v) and sum(v) % 2 == 0
                corners = tet_corners(np.array([int(c) for c in v]), k == 3)
                assert set(Q.cell_corners(m, k)) == quad_set(as_set(corners))


def test_random_points_lie_in_their_cell():
    rng = random.Random(1)
    for _ in range(2000):
        p = tuple(F(rng.randint(-300, 300), 97) for _ in range(3))
        m, k = Q.cell_of(Q.to_quad(p))
        f = [xi - mi for xi, mi in zip(Q.to_quad(p), m)]
        assert all(0 <= fi < 1 for fi in f) and sum(f) == k
        corners = [Q.from_quad(c) for c in Q.cell_corners(m, k)]
        if k == 2:
            c = Q.from_quad(Q.cell_center(m, k))
            assert sum(abs(a - b) for a, b in zip(p, c)) <= 1
        else:  # barycentric coordinates in the tetrahedron are nonnegative
            M = np.array([[float(a - b) for a, b in zip(ci, corners[0])] for ci in corners[1:]]).T
            lam = np.linalg.solve(M, np.array([float(a - b) for a, b in zip(p, corners[0])]))
            assert lam.min() >= -1e-12 and lam.sum() <= 1 + 1e-12


def test_mirror_swaps_up_and_down_and_fixes_cores():
    for m3 in itertools.product(range(-2, 3), repeat=3):
        for k in (1, 2, 3):
            m = (*m3, -k - sum(m3))
            mm, kk = Q.mirror(m, k)
            assert kk == 4 - k
            want = {tuple(-c for c in Q.from_quad(x)) for x in Q.cell_corners(m, k)}
            got = {Q.from_quad(x) for x in Q.cell_corners(mm, kk)}
            assert got == want


@pytest.mark.parametrize("k,expect", [(1, {"down_tet": 4, "core": 1, "up_tet": 0}),
                                      (3, {"down_tet": 0, "core": 1, "up_tet": 4}),
                                      (2, {"down_tet": 4, "core": 6, "up_tet": 4})])
def test_binary_digit_refinement(k, expect):
    m = (0, 0, 0, -k)
    kids = Q.children(m, k)
    assert Q.kind_counts((c, kc) for c, kc, _ in kids) == expect
    vol = {1: 1, 2: 4, 3: 1}
    assert sum(vol[kc] for _, kc, _ in kids) == 8 * vol[k]
    # every child's corners lie in the closed parent cell (scaled by 2)
    for c, kc, _ in kids:
        for x in Q.cell_corners(c, kc):
            f = [F(xi, 2) - mi for xi, mi in zip(x, m)]
            assert all(0 <= fi <= 1 for fi in f) and sum(f) == k


def test_address_digits_are_binary_expansion_and_follow_children():
    rng = random.Random(2)
    for _ in range(500):
        p = tuple(F(rng.randint(-4000, 4000), 1024) for _ in range(3))
        x = Q.to_quad(p)
        m, k, digits = Q.address(x, depth=6)
        cell = (m, k)
        for n, b in enumerate(digits, start=1):
            assert all(d in (0, 1) for d in b)
            nxt = {(c, kc) for c, kc, bb in Q.children(*cell) if bb == b}
            assert len(nxt) == 1
            cell = nxt.pop()
            assert cell == Q.cell_of([c * 2 ** n for c in x])


def test_edges_and_opposite_pairs():
    vecs = {e: Q.edge_vector(*e) for e in Q.EDGES}
    for v in vecs.values():
        assert sum(c * c for c in v) == 2
    for e1, e2 in Q.OPPOSITE_EDGE_PAIRS:
        u, w = vecs[e1], vecs[e2]
        assert sum(a * b for a, b in zip(u, w)) == 0
        axis = [i for i in range(3) if u[i] == 0 and w[i] == 0]
        assert len(axis) == 1
    axes = {[i for i in range(3) if vecs[e1][i] == 0][0] for e1, _ in Q.OPPOSITE_EDGE_PAIRS}
    assert axes == {0, 1, 2}
