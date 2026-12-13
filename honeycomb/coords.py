"""Four-coordinate digit system for the tetra-octa honeycomb.

The idea
--------
Give every point four coordinates (x0, x1, x2, x3), one per corner of the
reference tetrahedron, held to the slice x0 + x1 + x2 + x3 = 0.  Then:

* lattice corners are exactly the integer points of the slice (the A3 lattice);
* writing x = m + f with m = floor(x) (the "digit vector") and f in [0,1)^4,
  the cell containing x is named by m, and its kind is the level
        k = f0 + f1 + f2 + f3 = -(m0 + m1 + m2 + m3)   in {0, 1, 2, 3}
  k = 0 a corner, k = 1 a down-tetrahedron, k = 2 a core (octahedron),
  k = 3 an up-tetrahedron (Lean `upTet` / `downTet` naming);
* the cell (m, k) has corners m + 1_S for every set S of k coordinates, so a
  tetrahedron has 4 corners and a core has C(4,2) = 6;
* the mirror p -> -p (central inversion) sends (m, k) to (-m - 1, 4 - k): it
  swaps up and down tetrahedra and fixes the core level 2;
* refinement is binary digits: at the next scale the child digit vector is
  b = floor(2 f) in {0,1}^4 and the child level is 2k - |b|, which gives a
  tetrahedron = 4 tetrahedra + 1 core and a core = 6 cores + 8 tetrahedra.
  So the binary expansions of the four coordinates are, digit by digit, the
  address of the point down the scale pyramid.  Any base B works the same way
  (child level B k - |b|).  Base 3 adds a centre digit: a tetrahedron's
  centre child is a tetrahedron of the opposite orientation, and in balanced
  ternary {-1, 0, 1} the mirror acts on every digit as negation.

This is the diagonal slice of the 4-cube grid (the cells are the hypersimplices
Delta(4,k)); every statement above is checked in tests/test_coords.py against
the Lean cell definitions in honeycomb.lattice, not assumed.

The map to the Lean Cartesian coordinates (edge length sqrt 2, corners at even
coordinate sum) is the isometry
        x_i = (a_i . p) / 2,     p = (1/2) sum_i x_i a_i,
with a_0 = (1,1,1), a_1 = (1,-1,-1), a_2 = (-1,1,-1), a_3 = (-1,-1,1), the
corners of a cube-inscribed tetrahedron.  Each of the 6 edge directions of the
lattice is e_i - e_j (one per pair of coordinates, 12 with sign); the three
pairs of opposite edges {01,23}, {02,13}, {03,12} are the three Cartesian axes.
"""
from __future__ import annotations

import itertools
from fractions import Fraction
from typing import Iterable, Sequence

A = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))

LEVEL_NAME = {0: "corner", 1: "down_tet", 2: "core", 3: "up_tet"}

# Edge pairs (i, j) of the reference tetrahedron and the opposite-edge pairs.
EDGES = tuple(itertools.combinations(range(4), 2))           # 6 edges
OPPOSITE_EDGE_PAIRS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def _frac(v) -> Fraction:
    return v if isinstance(v, Fraction) else Fraction(v)


def to_quad(p: Sequence) -> tuple[Fraction, ...]:
    """Lean Cartesian point -> four coordinates (exact, sum 0)."""
    p = [_frac(c) for c in p]
    return tuple(sum(a * c for a, c in zip(ai, p)) / 2 for ai in A)


def from_quad(x: Sequence) -> tuple[Fraction, ...]:
    """Four coordinates (sum 0) -> Lean Cartesian point (exact)."""
    x = [_frac(c) for c in x]
    if sum(x) != 0:
        raise ValueError("four coordinates must sum to 0")
    return tuple(sum(xi * ai[d] for xi, ai in zip(x, A)) / 2 for d in range(3))


def floor_vec(x: Sequence) -> tuple[int, ...]:
    return tuple(int(_frac(c).__floor__()) for c in x)


def cell_of(x: Sequence) -> tuple[tuple[int, ...], int]:
    """Digit vector m = floor(x) and level k = sum(x - m) of the cell holding x.

    On a face shared by two cells the half-open rule (floor) picks one of them.
    """
    x = [_frac(c) for c in x]
    if sum(x) != 0:
        raise ValueError("four coordinates must sum to 0")
    m = floor_vec(x)
    return m, -sum(m)


def cell_corners(m: Sequence[int], k: int) -> list[tuple[int, ...]]:
    """Corners of cell (m, k): m + 1_S for every k-subset S of {0,1,2,3}."""
    out = []
    for S in itertools.combinations(range(4), k):
        out.append(tuple(m[i] + (1 if i in S else 0) for i in range(4)))
    return out


def cell_center(m: Sequence[int], k: int) -> tuple[Fraction, ...]:
    """Centroid of the cell, as four coordinates: m + k/4."""
    return tuple(Fraction(mi) + Fraction(k, 4) for mi in m)


def mirror(m: Sequence[int], k: int) -> tuple[tuple[int, ...], int]:
    """Cell of the centrally inverted cell: (m, k) -> (-m - 1, 4 - k)."""
    return tuple(-mi - 1 for mi in m), 4 - k


def children(m: Sequence[int], k: int, base: int = 2) -> list[tuple[tuple[int, ...], int, tuple[int, ...]]]:
    """Cells at the next (base times finer) scale inside cell (m, k).

    Returns (child digit vector base*m + b, child level base*k - |b|, b) for
    every digit b in {0..base-1}^4 whose child level is a solid cell (1, 2, 3).
    """
    out = []
    for b in itertools.product(range(base), repeat=4):
        kc = base * k - sum(b)
        if 1 <= kc <= 3:
            out.append((tuple(base * mi + bi for mi, bi in zip(m, b)), kc, b))
    return out


def address(x: Sequence, depth: int, base: int = 2,
            balanced: bool = False) -> tuple[tuple[int, ...], int, list[tuple[int, ...]]]:
    """Hierarchical address of point x: top cell (m, k) and `depth` digits.

    Digit n is floor(base^n x) - base * floor(base^(n-1) x), the n-th base-`base`
    digit of each of the four coordinates; the cell at scale base^-n is
    (floor(base^n x), -sum(floor(base^n x))).  With balanced=True (odd base
    only) each digit is shifted by (base-1)/2, e.g. {0,1,2} -> {-1,0,1}.
    """
    if balanced and base % 2 == 0:
        raise ValueError("balanced digits need an odd base")
    shift = (base - 1) // 2 if balanced else 0
    x = [_frac(c) for c in x]
    m, k = cell_of(x)
    digits = []
    prev = m
    for n in range(1, depth + 1):
        cur = floor_vec([c * base ** n for c in x])
        digits.append(tuple(c - base * p - shift for c, p in zip(cur, prev)))
        prev = cur
    return m, k, digits


def unbalance(b: Sequence[int], base: int) -> tuple[int, ...]:
    """Balanced digit -> ordinary digit {0..base-1}."""
    return tuple(d + (base - 1) // 2 for d in b)


def edge_vector(i: int, j: int) -> tuple[Fraction, ...]:
    """Cartesian direction of lattice edge e_i - e_j."""
    e = [0, 0, 0, 0]
    e[i], e[j] = 1, -1
    return from_quad(e)


def kind_counts(cells: Iterable[tuple[tuple[int, ...], int]]) -> dict[str, int]:
    out = {"down_tet": 0, "core": 0, "up_tet": 0}
    for _, k in cells:
        out[LEVEL_NAME[k]] += 1
    return out
