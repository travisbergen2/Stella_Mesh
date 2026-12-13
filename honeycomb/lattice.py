"""The tetra-core honeycomb as an exact finite cell complex.

Follows IMM_HoneycombAlternation.lean (namespace IMM.HoneycombAlternation)
exactly, on a periodic box (torus) of even side L so every cell has its full
set of contacts:

  * corners  : lattice points with even coordinate sum
  * cores    : octahedra centred at every point c with odd coordinate sum,
               corners c +- e1, c +- e2, c +- e3                       (octa)
  * tets     : at every even point v, an up and a down tetrahedron
               up(v)   = {v, v+(1,1,0), v+(1,0,1), v+(0,1,1)}         (upTet)
               down(v) = {v, v-(1,1,0), v-(1,0,1), v-(0,1,1)}         (downTet)
  * contacts : tet face i (all corners but corner i) is a face of the core at
               upCenters(v)[i] / downCenters(v)[i]; core face s (a sign triple)
               is a face of the tet with apex c + s.

Every one of those facts is re-checked cell by cell in tests/test_honeycomb.py
(the Lean file proves them for every cell of the infinite packing; the tests
check that this finite periodic construction inherits them).

The recursion maps realise IMM_TetraOctaRecursion.lean between a coarse box of
side L and a fine box of side 2L (coarse point P -> fine point 2P):
  coarse tet  = 4 fine tets (corner pieces) + 1 fine core
  coarse core = 6 fine cores + 8 fine tets
both at half scale, volumes conserved (tet = 1 unit, core = 4 units).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

UP_OFFS = np.array([(0, 0, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1)])
UP_CENTERS = np.array([(1, 1, 1), (0, 0, 1), (0, 1, 0), (1, 0, 0)])  # Lean upCenters, same order
# Lean allSigns order: (T,T,T),(T,T,F),(T,F,T),(T,F,F),(F,T,T),(F,T,F),(F,F,T),(F,F,F)
SIGNS = np.array([[1 if b else -1 for b in s] for s in itertools.product((True, False), repeat=3)])
OCTA_OFFS = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])

TET_VOLUME, CORE_VOLUME = 1, 4  # in tetrahedron units (cube_volume_count)


def tet_corners(v: np.ndarray, up: bool) -> np.ndarray:
    return v + (UP_OFFS if up else -UP_OFFS)


def tet_centers(v: np.ndarray, up: bool) -> np.ndarray:
    return v + (UP_CENTERS if up else -UP_CENTERS)


def core_corners(c: np.ndarray) -> np.ndarray:
    return c + OCTA_OFFS


def orient(a, b, c, p) -> int:
    """Lean `orient`: sign of p relative to plane abc, times 6 * volume."""
    return int(np.linalg.det(np.array([b - a, c - a, p - a], dtype=float)).round())


@dataclass
class Honeycomb:
    """Finite periodic honeycomb of even side L >= 4.

    tets are indexed t = 2 * (even point index) + (0 for up, 1 for down).
    tet_core[t, i]   : the core behind face i of tet t
    core_tet[c, s]   : the tet on face s (SIGNS[s]) of core c
    core_slot[t, i]  : the face index s of that core which tet t touches with face i
    """

    L: int
    even_pts: np.ndarray = field(init=False)
    core_pts: np.ndarray = field(init=False)
    tet_base: np.ndarray = field(init=False)
    tet_up: np.ndarray = field(init=False)
    tet_core: np.ndarray = field(init=False)
    core_tet: np.ndarray = field(init=False)
    core_slot: np.ndarray = field(init=False)

    def __post_init__(self):
        L = self.L
        if L < 4 or L % 2:
            raise ValueError("L must be even and >= 4 (smaller boxes make a cell touch itself)")
        pts = np.array(list(itertools.product(range(L), repeat=3)))
        par = pts.sum(1) % 2
        self.even_pts, self.core_pts = pts[par == 0], pts[par == 1]
        self._core_idx = {tuple(p): i for i, p in enumerate(self.core_pts)}
        self._even_idx = {tuple(p): i for i, p in enumerate(self.even_pts)}
        n_even = len(self.even_pts)
        self.tet_base = np.repeat(self.even_pts, 2, axis=0)
        self.tet_up = np.tile(np.array([True, False]), n_even)
        T, C = 2 * n_even, len(self.core_pts)
        self.tet_core = np.empty((T, 4), dtype=np.int64)
        for t in range(T):
            for i, c in enumerate(tet_centers(self.tet_base[t], bool(self.tet_up[t]))):
                self.tet_core[t, i] = self._core_idx[tuple(c % L)]
        self.core_tet = np.empty((C, 8), dtype=np.int64)
        for c, cp in enumerate(self.core_pts):
            for s, sg in enumerate(SIGNS):
                self.core_tet[c, s] = self.tet_at_core_face(cp, sg)
        self.core_slot = np.full((T, 4), -1, dtype=np.int64)
        for c in range(C):
            for s in range(8):
                t = self.core_tet[c, s]
                i = int(np.nonzero(self.tet_core[t] == c)[0][0])
                self.core_slot[t, i] = s

    # -- lookups ---------------------------------------------------------------
    @property
    def n_tets(self) -> int:
        return len(self.tet_base)

    @property
    def n_cores(self) -> int:
        return len(self.core_pts)

    def tet_index(self, v, up: bool) -> int:
        return 2 * self._even_idx[tuple(np.asarray(v) % self.L)] + (0 if up else 1)

    def core_index(self, c) -> int:
        return self._core_idx[tuple(np.asarray(c) % self.L)]

    def tet_at_core_face(self, c: np.ndarray, sign: np.ndarray) -> int:
        """The tet whose corners are the core face (c + s_k e_k) plus the apex c + s
        (Lean octaFace / apex). Found by matching corner sets."""
        corners = {tuple(c + sign)} | {tuple(c + sign[k] * np.eye(3, dtype=int)[k]) for k in range(3)}
        for v in corners:
            for up in (True, False):
                if {tuple(p) for p in tet_corners(np.array(v), up)} == corners:
                    return self.tet_index(v, up)
        raise AssertionError("core face tet is not a cell of the packing")

    # -- the mirror: central inversion x -> -x ---------------------------------
    def inversion(self) -> tuple[np.ndarray, np.ndarray]:
        """(tet_perm, core_perm): up(v) <-> down(-v), core c <-> core -c.
        The 3D counterpart of conjugation (IMM.TetraOctaRecursion.mirror)."""
        tp = np.array([self.tet_index(-self.tet_base[t], not self.tet_up[t]) for t in range(self.n_tets)])
        cp = np.array([self.core_index(-p) for p in self.core_pts])
        return tp, cp

    # -- graph distances (for the receptive-field argument) ---------------------
    def diameter_rounds(self) -> int:
        """Rounds of (tet->core, core->tet) needed so every tet hears every tet.
        One round moves information tet -> core -> tet (2 face crossings)."""
        T = self.n_tets
        adj = [set() for _ in range(T)]
        for c in range(self.n_cores):
            ts = self.core_tet[c]
            for t in ts:
                adj[t].update(int(x) for x in ts)
        worst = 0
        for src in range(T):
            dist = {src: 0}
            frontier = [src]
            while frontier:
                nxt = []
                for u in frontier:
                    for w in adj[u]:
                        if w not in dist:
                            dist[w] = dist[u] + 1
                            nxt.append(w)
                frontier = nxt
            worst = max(worst, max(dist.values()))
        return worst


def _in_closed_tet(p, corners) -> bool:
    a, b, c, d = corners
    for (x, y, z, w) in ((a, b, c, d), (a, b, d, c), (a, c, d, b), (b, c, d, a)):
        s_ref, s_p = orient(x, y, z, w), orient(x, y, z, p)
        if s_p * s_ref < 0:
            return False
    return True


def _in_closed_octa(p, c, half) -> bool:
    return int(np.abs(np.asarray(p) - c).sum()) <= half


def refinement(coarse: Honeycomb, fine: Honeycomb) -> tuple[list[list[tuple[str, int]]], list[list[tuple[str, int]]]]:
    """Children of every coarse cell among the fine cells (fine side = 2 * coarse side).

    A fine cell is a child of a coarse cell when all its corners, in unwrapped
    coordinates, lie in the closed coarse cell scaled by 2. Returns
    (tet_children, core_children): lists of ('tet'|'core', fine index).
    """
    assert fine.L == 2 * coarse.L
    # candidate fine cells near a coarse cell: search a window of offsets
    window = np.array(list(itertools.product(range(-3, 4), repeat=3)))

    def children(corners2, contains):
        centre = np.rint(corners2.mean(0)).astype(int)
        out = []
        for off in window:
            q = centre + off
            if q.sum() % 2 == 0:
                for up in (True, False):
                    cs = tet_corners(q, up)
                    if all(contains(p) for p in cs):
                        out.append(("tet", fine.tet_index(q, up)))
            else:
                if all(contains(p) for p in core_corners(q)):
                    out.append(("core", fine.core_index(q)))
        return sorted(set(out))

    tet_children = []
    for t in range(coarse.n_tets):
        cs2 = 2 * tet_corners(coarse.tet_base[t], bool(coarse.tet_up[t]))
        tet_children.append(children(cs2, lambda p, cs2=cs2: _in_closed_tet(p, cs2)))
    core_children = []
    for c in range(coarse.n_cores):
        c2 = 2 * coarse.core_pts[c]
        core_children.append(children(c2 + 2 * OCTA_OFFS,
                                      lambda p, c2=c2: _in_closed_octa(p, c2, 2)))
    return tet_children, core_children
