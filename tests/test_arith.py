import cmath
import math
import random

import pytest

from stella_mesh.arith import (NINE, CubicField, canonical, cubic_discriminant, enumerate_fields,
                               fields_with_nodes, gauss_cube, ind3_table, is_legal_node, node_set,
                               primes_upto, roots_mod_p, zw_to_complex)

NODES = node_set(200)
W = cmath.exp(2j * cmath.pi / 3)


def chi(m, e, n):
    t = ind3_table(m)[n % m]
    return 0 if t < 0 else W ** (e * t)


@pytest.mark.parametrize("q", [q for q in NODES if q != NINE])
def test_local_character_is_order3_homomorphism(q):
    # section 3.1: an order-3 character mod q, primitive because q is prime
    for a in range(1, q):
        for b in (2, 3, 5, q - 1):
            assert abs(chi(q, 1, a * b) - chi(q, 1, a) * chi(q, 1, b)) < 1e-9
        assert abs(chi(q, 1, a) ** 3 - 1) < 1e-9
    assert any(abs(chi(q, 1, a) - 1) > 1e-9 for a in range(1, q))


def test_chi9_is_paper_character_with_conductor_9():
    # chi_9(2^k) = omega^k, and chi_9(4) = omega^2 != 1 with 4 = 1 mod 3
    for k in range(6):
        assert ind3_table(9)[pow(2, k, 9)] == k % 3
    assert ind3_table(9)[4] == 2
    for a in range(9):
        for b in range(9):
            if math.gcd(a * b, 3) == 1:
                assert abs(chi(9, 1, a * b) - chi(9, 1, a) * chi(9, 1, b)) < 1e-9


def test_conductor_grammar():
    # section 3.3: legal nodes are 9 and primes q = 1 mod 3, nothing else
    assert is_legal_node(9) and is_legal_node(7) and is_legal_node(13)
    for bad in (1, 2, 3, 5, 11, 27, 49, 21, 81, 91):
        assert not is_legal_node(bad)
    with pytest.raises(ValueError):
        CubicField((7, 7), (1, 1))
    with pytest.raises(ValueError):
        CubicField((), ())


@pytest.mark.parametrize("t", [1, 2, 3, 4])
def test_fields_per_conductor_is_2_pow_t_minus_1(t):
    combo = tuple(NODES[:t])
    fs = fields_with_nodes(combo)
    assert len(fs) == 2 ** (t - 1) and len(set(fs)) == len(fs)
    for F in fs:  # pair closure: the conjugate canonicalises back to the same field
        assert canonical(F.nodes, F.conjugate_digits) == F


def test_known_period_polynomials():
    assert CubicField((7,), (1,)).period_polynomial() == (1, -2, -1)   # x^3+x^2-2x-1
    assert CubicField((9,), (1,)).period_polynomial() == (0, -3, 1)    # x^3-3x+1
    assert CubicField((13,), (1,)).period_polynomial() == (1, -4, 1)   # x^3+x^2-4x+1


def _direct_gauss(F):
    f = F.conductor
    z = cmath.exp(2j * cmath.pi / f)
    s = 0
    for a in range(1, f):
        k = F.psi_exponent(a)
        if k >= 0:
            s += W ** k * z ** a
    return s


@pytest.mark.parametrize("nodes", [(7,), (9,), (13,), (7, 9), (7, 13), (9, 13), (7, 19), (9, 7, 13)])
def test_gauss_cube_matches_direct_sum(nodes):
    # g(Psi)^3 assembled from local pieces == brute-force Gauss sum over (Z/f)^x
    for F in fields_with_nodes(nodes):
        g = _direct_gauss(F)
        assert abs(abs(g) ** 2 - F.conductor) < 1e-6
        assert abs(g ** 3 - zw_to_complex(F.gauss_cube())) < 1e-5


def _check_field(F, primes):
    b, c, d = F.period_polynomial()
    D = cubic_discriminant(b, c, d)
    f = F.conductor
    assert D % (f * f) == 0
    m2 = D // (f * f)
    assert m2 > 0 and math.isqrt(m2) ** 2 == m2
    for p in primes:
        if D % p:
            assert roots_mod_p(b, c, d, p) == F.a_p(p), (F, p)
        if p == (3 if 9 in F.nodes else None) or p in F.nodes:
            assert F.a_p(p) == 1


def test_two_constructions_agree_all_t_le_2():
    """Independent cross-check: splitting predicted by the characters equals
    root counts of the period polynomial built from Gauss/Jacobi sums."""
    primes = primes_upto(300)
    for t in (1, 2):
        for F in enumerate_fields(NODES, t):
            _check_field(F, primes)


def test_two_constructions_agree_sample_t3_t4():
    rng = random.Random(7)
    primes = primes_upto(200)
    for t in (3, 4):
        for _ in range(60):
            combo = tuple(sorted(rng.sample(NODES, t)))
            for F in fields_with_nodes(combo):
                _check_field(F, primes)


def test_psi_multiplicative_and_pair_invariance():
    F = CubicField((7, 9, 13), (1, 2, 1))
    for a in range(1, 200):
        for b in (2, 5, 11, 17):
            ka, kb, kab = F.psi_exponent(a), F.psi_exponent(b), F.psi_exponent(a * b)
            if ka >= 0 and kb >= 0:
                assert kab == (ka + kb) % 3
    G = CubicField.__new__(CubicField)
    object.__setattr__(G, "nodes", F.nodes)
    object.__setattr__(G, "digits", F.conjugate_digits)  # the other orientation
    assert G.period_polynomial() == F.period_polynomial()
    assert all(G.a_p(p) == F.a_p(p) for p in primes_upto(300))


def test_mobius():
    assert CubicField((7,), (1,)).mobius() == -1
    assert CubicField((7, 13), (1, 1)).mobius() == 1
    assert CubicField((7, 9), (1, 1)).mobius() == 0
