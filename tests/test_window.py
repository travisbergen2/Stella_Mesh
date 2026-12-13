import math
import random

import pytest

from honeycomb.window import CENTRE, E, L, Observer, W, W_inv, visible_radius


def test_window_basics():
    assert W(0) == CENTRE
    for x in (-1e300, -5.0, -1e-9, 1e-9, 3.0, 1e300):
        assert 0 < W(x) < 4 or x in (-1e300, 1e300)   # floats saturate at the ends
        assert W(-x) == pytest.approx(4 - W(x), abs=1e-15)
    for w in (0.01, 1.0, 2.0, 3.5, 3.99):
        assert W(W_inv(w)) == pytest.approx(w, abs=1e-12)


def test_today_is_two_two():
    obs = Observer(anchor=137.25 + 4j, scale=3.0)
    r = obs.read(137.25 + 4j)
    assert (r.level, r.w_re, r.w_im) == (0, 2.0, 2.0)
    assert r.label() == "L0 (2.00, 2.00)"


def test_unit_steps_visible_inside_radius():
    R = visible_radius(2)
    assert 11.1 < R < 11.3
    obs = Observer()
    seen = [obs.read(complex(n, 0)).w_re for n in range(-11, 12)]
    assert len(set(seen)) == len(seen)          # every integer -11..11 distinct
    assert all(obs.read(complex(n, 0)).level == 0 for n in range(-11, 12))
    assert obs.read(12 + 0j).level == 1


def test_levels_climb_and_stay_small():
    obs = Observer()
    levels = [obs.read(complex(10.0 ** e, 0)).level for e in range(0, 301, 10)]
    assert levels == sorted(levels)
    assert max(levels) <= 3
    # a value far past float range, given already logged twice
    r = obs.read(complex(1e6, 0), level=2)
    assert r.level == 4 and 0 < r.w_re < 4    # 1e6 -> 13.8 -> 2.69: two more logs


def test_mirror_and_conjugation():
    rng = random.Random(0)
    obs = Observer()
    for _ in range(500):
        z = complex(rng.uniform(-1e6, 1e6), rng.uniform(-50, 50))
        a, m, c = obs.read(z), obs.read(-z), obs.read(z.conjugate())
        assert m.level == a.level == c.level
        assert m.w_re == pytest.approx(4 - a.w_re, abs=1e-9)
        assert m.w_im == pytest.approx(4 - a.w_im, abs=1e-9)
        assert c.w_re == a.w_re and c.w_im == pytest.approx(4 - a.w_im, abs=1e-9)


def test_roundtrip_within_resolution():
    rng = random.Random(1)
    obs = Observer(decimals=6)
    for _ in range(500):
        x = rng.uniform(-30, 30)
        r = obs.read(complex(x, 0))
        assert r.level == 0
        # one window step of 1e-6 at x corresponds to this much x
        tol = 1e-6 * (math.pi / 4) * (1 + x * x)
        assert abs(obs.expand(r).real - x) <= tol
    for _ in range(200):
        y = rng.uniform(-50, 50)
        assert E(L(y)) == pytest.approx(y, rel=1e-12, abs=1e-12)
