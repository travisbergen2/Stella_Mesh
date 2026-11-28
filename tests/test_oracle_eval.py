import numpy as np

from stella_mesh.arith import CubicField, enumerate_fields, node_set, primes_upto
from stella_mesh.evaluate import assemble, recovery_metrics
from stella_mesh.oracle import char_table, decode, identifiable, signature

NODES = node_set(200)
PRIMES = primes_upto(200)


def _digits(F):
    d = np.zeros(len(NODES), dtype=np.int8)
    for q, e in zip(F.nodes, F.digits):
        d[NODES.index(q)] = e
    return d


def test_decode_returns_exactly_the_field():
    for F in enumerate_fields(NODES, 2)[:100] + [CubicField((7, 13, 19), (1, 2, 2))]:
        assert decode(signature(F, PRIMES), NODES, PRIMES) == [F]


def test_sealed_room_unidentifiable_when_budget_too_small():
    # Universe {7, 13}; observe only the ramified primes 7 and 13. There a_p = 1
    # for both fields of conductor 91, so they send identical signals and no
    # decoder can separate them (SealedRoom.no_inside_test). Adding unramified
    # primes separates them.
    nodes, primes = [7, 13], [7, 13]
    F1, F2 = CubicField((7, 13), (1, 1)), CubicField((7, 13), (1, 2))
    assert np.array_equal(signature(F1, primes), signature(F2, primes))
    assert sorted(decode(signature(F1, primes), nodes, primes), key=lambda F: F.digits) == [F1, F2]
    assert not identifiable(F1, nodes, primes)
    assert identifiable(F1, nodes, primes_upto(50))


def test_assemble_matches_field_readout():
    T = char_table(NODES, PRIMES)
    fs = enumerate_fields(NODES, 3)[::50]
    D = np.stack([_digits(F) for F in fs])
    S = np.stack([signature(F, PRIMES) for F in fs])
    assert np.array_equal(assemble(D, T), S)


def test_metrics_carry_the_pair():
    T = char_table(NODES, PRIMES)
    F = CubicField((7, 13, 19), (1, 2, 1))
    d = _digits(F)[None]
    obs = signature(F, PRIMES)[None]
    ident = np.array([True])
    conj = (-d) % 3
    for pred in (d, conj):  # either orientation is exact recovery
        m = recovery_metrics(pred, d, obs, ident, T)
        assert m["exact_recovery"] == 1.0 and m["consistent"] == 1.0 and m["certified"] == 1.0
    wrong = d.copy()
    wrong[0, NODES.index(13)] = 1  # flip one relative orientation
    m = recovery_metrics(wrong, d, obs, ident, T)
    assert m["exact_recovery"] == 0.0 and m["consistent"] == 0.0 and m["consistent_but_wrong"] == 0
    m = recovery_metrics(np.zeros_like(d), d, obs, ident, T)
    assert m["grammar_valid"] == 0.0 and m["consistent"] == 0.0
