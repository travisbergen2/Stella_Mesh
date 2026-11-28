"""Exact arithmetic for the Stella Mesh: node alphabets, conductor grammar,
field enumeration, splitting signatures and period polynomials.

Everything in this module is integer / exact arithmetic. It is the answer key
the learned mesh is graded against, so nothing here is learned or approximated
(the single floating-point step, the Gauss sum at 9, is rounded to Z[omega]
and its rounding residual is asserted).

Paper references (Bergen, "Cyclic Cubic Fields and Primitive Cubic
Characters", Nov 26 2026):
  section 3.1  local pieces: an order-3 character at each prime q = 1 (mod 3),
               and the explicit chi_9 with chi_9(2^k) = omega^k
  section 3.2  products of coprime local characters
  section 3.3  conductor grammar f = 9^a * q_1 ... q_r
  section 3.4  K_Psi = fixed field of ker Psi;  zeta_K = zeta L(Psi) L(Psi-bar)
  section 6    fibres of Psi -> K_Psi are exactly the conjugate pairs

Conventions (these are labelling choices, not mathematics):
  * Node alphabet. At node q, digit 0 = node inactive (q does not divide f),
    digit 1 = chi_q, digit 2 = chi_q-bar = chi_q^2, where chi_q(g_q) = omega
    for g_q the smallest primitive root mod q. At the 9-node, g = 2 (as in the
    paper's chi_9).
  * A field is an unordered pair {e, -e mod 3} of digit vectors. Its canonical
    representative has digit 1 at its smallest active node.
"""

from __future__ import annotations

import cmath
import itertools
import math
from dataclasses import dataclass
from functools import lru_cache

NINE = 9  # the special node above 3 (conductor contribution 9)


# ----------------------------------------------------------------------------
# Elementary number theory
# ----------------------------------------------------------------------------

def primes_upto(n: int) -> list[int]:
    if n < 2:
        return []
    sieve = bytearray([1]) * (n + 1)
    sieve[0] = sieve[1] = 0
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i :: i] = bytearray(len(sieve[i * i :: i]))
    return [i for i, v in enumerate(sieve) if v]


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    r = int(n ** 0.5)
    return all(n % d for d in range(3, r + 1, 2))


def _prime_factors(n: int) -> list[int]:
    out, d = [], 2
    while d * d <= n:
        if n % d == 0:
            out.append(d)
            while n % d == 0:
                n //= d
        d += 1
    if n > 1:
        out.append(n)
    return out


def smallest_primitive_root(m: int) -> int:
    """Smallest generator of (Z/m)^x, for m an odd prime or m = 9."""
    phi = m - 1 if is_prime(m) else (6 if m == 9 else None)
    if phi is None:
        raise ValueError(f"no primitive-root table for modulus {m}")
    fs = _prime_factors(phi)
    for g in range(2, m):
        if math.gcd(g, m) == 1 and all(pow(g, phi // r, m) != 1 for r in fs):
            return g
    raise ValueError(m)


@lru_cache(maxsize=None)
def ind3_table(m: int) -> tuple[int, ...]:
    """t[n mod m] = (discrete log of n base g_m) mod 3, or -1 if gcd(n, m) > 1.

    This is the node alphabet: chi_m(n) = omega ** t[n % m] (0 if t = -1).
    """
    g = 2 if m == NINE else smallest_primitive_root(m)
    phi = 6 if m == NINE else m - 1
    t = [-1] * m
    x = 1
    for k in range(phi):
        t[x] = k % 3
        x = (x * g) % m
    return tuple(t)


def node_modulus(node: int) -> int:
    return node  # node 9 has modulus 9, node q has modulus q


def node_prime(node: int) -> int:
    """The rational prime a node sits above (3 for the 9-node)."""
    return 3 if node == NINE else node


# ----------------------------------------------------------------------------
# Z[omega] arithmetic: (x, y) means x + y*omega, omega^2 = -1 - omega
# ----------------------------------------------------------------------------

def zw_mul(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    x1, y1 = a
    x2, y2 = b
    return (x1 * x2 - y1 * y2, x1 * y2 + y1 * x2 - y1 * y2)


def zw_conj(a: tuple[int, int]) -> tuple[int, int]:
    x, y = a
    return (x - y, -y)


def zw_two_re(a: tuple[int, int]) -> int:
    """2 * Re(x + y omega) = 2x - y (exact integer)."""
    x, y = a
    return 2 * x - y


def zw_to_complex(a: tuple[int, int]) -> complex:
    w = cmath.exp(2j * cmath.pi / 3)
    return a[0] + a[1] * w


def zw_round(z: complex, tol: float = 1e-6) -> tuple[int, int]:
    y = z.imag / (math.sqrt(3) / 2)
    x = z.real + y / 2
    xr, yr = round(x), round(y)
    if abs(xr - x) > tol or abs(yr - y) > tol:
        raise ArithmeticError(f"{z} is not within {tol} of Z[omega]")
    return (xr, yr)


# ----------------------------------------------------------------------------
# Local Gauss / Jacobi data:  g(chi_node)^3 as an exact element of Z[omega]
# ----------------------------------------------------------------------------

@lru_cache(maxsize=None)
def jacobi_cubic(q: int) -> tuple[int, int]:
    """J(chi_q, chi_q) = sum_a chi_q(a) chi_q(1 - a), exactly, in Z[omega]."""
    t = ind3_table(q)
    n = [0, 0, 0]
    for a in range(2, q):  # a = 0, 1 give chi(0) = 0 in one factor
        n[(t[a] + t[(1 - a) % q]) % 3] += 1
    # n0 + n1 w + n2 w^2 = (n0 - n2) + (n1 - n2) w
    return (n[0] - n[2], n[1] - n[2])


@lru_cache(maxsize=None)
def gauss_cube(node: int) -> tuple[int, int]:
    """g(chi_node)^3 in Z[omega] (chi_node at digit 1).

    For q = 1 mod 3: g(chi)^3 = q * J(chi, chi)  (paper: CubicGauss.gaussSum_cube_zmod).
    For the 9-node: computed from the 6-term Gauss sum and rounded (asserted).
    """
    if node == NINE:
        t = ind3_table(9)
        w = cmath.exp(2j * cmath.pi / 3)
        z9 = cmath.exp(2j * cmath.pi / 9)
        g = sum(w ** t[a] * z9 ** a for a in range(9) if t[a] >= 0)
        return zw_round(g ** 3)
    j = jacobi_cubic(node)
    return (node * j[0], node * j[1])


# ----------------------------------------------------------------------------
# Fields
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class CubicField:
    """A cyclic cubic field, held as the canonical representative of its
    conjugate character pair {Psi, Psi-bar}.

    nodes  : active nodes, ascending (9 for the 9-node, else primes q = 1 mod 3)
    digits : digit in {1, 2} per active node; digits[0] == 1 (canonical)
    """

    nodes: tuple[int, ...]
    digits: tuple[int, ...]

    def __post_init__(self):
        if not self.nodes:
            raise ValueError("f = 1 is not the conductor of a cubic character")
        if list(self.nodes) != sorted(set(self.nodes)):
            raise ValueError("nodes must be distinct and ascending")
        for q in self.nodes:
            if not is_legal_node(q):
                raise ValueError(f"{q} is not a legal node (section 3.3)")
        if any(d not in (1, 2) for d in self.digits) or len(self.digits) != len(self.nodes):
            raise ValueError("digits must be in {1,2}, one per active node")
        if self.digits[0] != 1:
            raise ValueError("not canonical: first digit must be 1")

    @property
    def conductor(self) -> int:
        return math.prod(self.nodes)

    @property
    def conjugate_digits(self) -> tuple[int, ...]:
        return tuple((-d) % 3 for d in self.digits)

    def psi_exponent(self, n: int) -> int:
        """k with Psi(n) = omega^k, or -1 if gcd(n, f) > 1."""
        k = 0
        for q, e in zip(self.nodes, self.digits):
            t = ind3_table(q)[n % q]
            if t < 0:
                return -1
            k += e * t
        return k % 3

    def a_p(self, p: int) -> int:
        """Number of degree-1 primes of K above the rational prime p:
        1 + Psi(p) + Psi-bar(p)  (Theorem D's Euler factor at p).
        3 = split completely, 0 = inert, 1 = (totally) ramified."""
        k = self.psi_exponent(p)
        if k < 0:
            return 1
        return 3 if k == 0 else 0

    def mobius(self) -> int:
        if NINE in self.nodes:
            return 0
        return (-1) ** len(self.nodes)

    def gauss_cube(self) -> tuple[int, int]:
        """g(Psi)^3 = prod over nodes of g(chi_node^{e})^3, exactly.

        g(chi1 chi2) = chi1(f2) chi2(f1) g(chi1) g(chi2) for coprime conductors;
        the prefactor is a cube root of unity, so cubing removes it.
        g(chi-bar) = chi(-1) conj(g(chi)) = conj(g(chi)) since chi(-1) = 1.
        """
        acc = (1, 0)
        for q, e in zip(self.nodes, self.digits):
            c = gauss_cube(q)
            acc = zw_mul(acc, c if e == 1 else zw_conj(c))
        return acc

    def period_polynomial(self) -> tuple[int, int, int]:
        """(b, c, d) with x^3 + b x^2 + c x + d the minimal polynomial of the
        Gaussian period eta_0 = sum_{a in ker Psi} zeta_f^a, which generates K.

        eta_j = (mu + omega^{-j} A + omega^j A-bar) / 3,  A = g(Psi), |A|^2 = f.
        s1 = mu, s2 = (mu^2 - (mu^2 + 2f)/3)/2, s3 = (mu^3 + 2 Re(A^3) - 3 mu f)/27.
        Depends only on the pair (2 Re is conjugation-invariant).
        """
        f, mu = self.conductor, self.mobius()
        two_re_a3 = zw_two_re(self.gauss_cube())
        num2 = mu * mu + 2 * f
        assert num2 % 3 == 0
        s2_num = mu * mu - num2 // 3
        assert s2_num % 2 == 0
        num3 = mu ** 3 + two_re_a3 - 3 * mu * f
        assert num3 % 27 == 0, (self, num3)
        s1, s2, s3 = mu, s2_num // 2, num3 // 27
        return (-s1, s2, -s3)


def is_legal_node(n: int) -> bool:
    return n == NINE or (is_prime(n) and n % 3 == 1)


def node_set(qmax: int) -> list[int]:
    """All legal nodes: the 9-node and every prime q = 1 mod 3 with q <= qmax."""
    return [NINE] + [q for q in primes_upto(qmax) if q % 3 == 1]


def fields_with_nodes(nodes: tuple[int, ...]) -> list[CubicField]:
    """All 2^(t-1) cyclic cubic fields whose conductor is prod(nodes)."""
    nodes = tuple(sorted(nodes))
    out = []
    for rest in itertools.product((1, 2), repeat=len(nodes) - 1):
        out.append(CubicField(nodes, (1,) + rest))
    return out


def enumerate_fields(nodes: list[int], t: int) -> list[CubicField]:
    out = []
    for combo in itertools.combinations(sorted(nodes), t):
        out.extend(fields_with_nodes(combo))
    return out


def canonical(nodes: tuple[int, ...], digits: tuple[int, ...]) -> CubicField:
    """Canonical pair representative of an arbitrary nonzero digit assignment."""
    pairs = sorted((q, d) for q, d in zip(nodes, digits) if d != 0)
    ns = tuple(q for q, _ in pairs)
    ds = tuple(d for _, d in pairs)
    if ds and ds[0] == 2:
        ds = tuple((-d) % 3 for d in ds)
    return CubicField(ns, ds)


# ----------------------------------------------------------------------------
# Polynomial utilities (used for the independent cross-check and the
# polynomial-input task)
# ----------------------------------------------------------------------------

def roots_mod_p(b: int, c: int, d: int, p: int) -> int:
    """Number of distinct roots of x^3 + b x^2 + c x + d in F_p."""
    b, c, d = b % p, c % p, d % p
    return sum(1 for x in range(p) if (x * x * x + b * x * x + c * x + d) % p == 0)


def cubic_discriminant(b: int, c: int, d: int) -> int:
    # monic x^3 + b x^2 + c x + d
    return b * b * c * c - 4 * c ** 3 - 4 * b ** 3 * d - 27 * d * d + 18 * b * c * d
