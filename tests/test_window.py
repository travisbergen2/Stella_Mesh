import math
import random

import pytest

from honeycomb.window import (CENTRE, Observer, W, W_inv, hidden_scale, s, s_inv, sigma,
                              sigma_inv)

SEAMS = [1.0, math.e, math.e ** math.e, math.exp(math.e ** math.e)]


def test_window_basics():
    assert W(0) == CENTRE
    for x in (-5.0, -1e-9, 1e-9, 3.0):
        assert 0 < W(x) < 4
        assert W(-x) == pytest.approx(4 - W(x), abs=1e-15)
    for w in (0.01, 1.0, 2.0, 3.5, 3.99):
        assert W(W_inv(w)) == pytest.approx(w, abs=1e-12)


def test_today_is_two_two():
    obs = Observer(anchor=137.25 + 4j, scale=3.0)
    r = obs.read(137.25 + 4j)
    assert (r.w_re, r.w_im) == (2.0, 2.0)
    assert r.label() == "(2.00, 2.00)"


def test_abel_equation_one_scale_is_a_shift_of_one():
    rng = random.Random(0)
    for _ in range(2000):
        r = rng.uniform(1e-6, 30.0)
        assert sigma(math.exp(r)) == pytest.approx(sigma(r) + 1, abs=1e-12)


@pytest.mark.parametrize("seam", SEAMS)
def test_no_jump_and_no_kink_at_scale_seams(seam):
    h = 1e-7 * seam
    left, mid, right = sigma(seam - h), sigma(seam), sigma(seam + h)
    assert right - left == pytest.approx(2 * h * (mid - left) / h, rel=1e-3)  # no jump
    sl, sr = (mid - left) / h, (right - mid) / h
    assert sl == pytest.approx(sr, rel=1e-4)                                  # no kink
    assert hidden_scale(seam - h) + 1 == hidden_scale(seam + h)               # scale did change


def test_readings_are_continuous_through_every_seam():
    """Dense sweep across many scales: no step in the reading larger than the
    local slope allows, i.e. no jump where the scale hands over."""
    obs = Observer(decimals=12)
    xs = [math.exp(t / 2000) for t in range(-2000, 2 * 2000 * 6)]   # 1/e .. e^12
    ws = [W(s(x)) for x in xs]
    steps = [b - a for a, b in zip(ws, ws[1:])]
    assert all(st > 0 for st in steps)                       # strictly increasing
    ratios = [b / a for a, b in zip(steps, steps[1:])]
    assert max(ratios) < 1.01 and min(ratios) > 0.99         # smooth, no seam spikes
    assert obs.read(11).w_re < obs.read(12).w_re             # old jump is gone


def test_mirror_and_conjugation():
    rng = random.Random(1)
    obs = Observer()
    for _ in range(500):
        z = complex(rng.uniform(-1e6, 1e6), rng.uniform(-50, 50))
        a, m, c = obs.read(z), obs.read(-z), obs.read(z.conjugate())
        assert m.w_re == pytest.approx(4 - a.w_re, abs=1e-9)
        assert m.w_im == pytest.approx(4 - a.w_im, abs=1e-9)
        assert c.w_re == a.w_re and c.w_im == pytest.approx(4 - a.w_im, abs=1e-9)


def test_inverse_and_roundtrip():
    rng = random.Random(2)
    for _ in range(1000):
        x = rng.uniform(-1e5, 1e5)
        assert s_inv(s(x)) == pytest.approx(x, rel=1e-9, abs=1e-12)
    for t in (0.0, 0.5, 1.0, 1.5, 2.999, 3.2):
        assert sigma(sigma_inv(t)) == pytest.approx(t, abs=1e-12)
    obs = Observer(anchor=5 + 5j, scale=2.0, decimals=9)
    z = 7.5 - 1.25j
    back = obs.expand(obs.read(z))
    assert abs(back - z) < 1e-6


def test_towers_past_float_range_still_read():
    obs = Observer(decimals=6)
    big = obs.read_towered(2.0, height=50)       # exp applied 50 times to 2
    assert 0 < big < 4
    assert obs.read_towered(2.0, 2) == round(W(s(math.exp(math.exp(2.0)))), 6)
    vals = [obs.read_towered(2.0, h) for h in range(0, 60)]
    assert vals == sorted(vals)


def test_observer_labels_are_choices():
    rng = random.Random(9)
    labelled = [Observer(decimals=9), Observer(decimals=9, centre=0.0, half_width=1.0),
                Observer(decimals=9, centre=100.0, half_width=50.0)]
    for _ in range(300):
        z = complex(rng.uniform(-1e4, 1e4), rng.uniform(-10, 10))
        us = [(o.unlabel(o.read(z).w_re), o.unlabel(o.read(z).w_im)) for o in labelled]
        for o, u in zip(labelled[1:], us[1:]):
            tol = 10 ** -9 / min(o.half_width, 2.0)
            assert u[0] == pytest.approx(us[0][0], abs=tol) and u[1] == pytest.approx(us[0][1], abs=tol)
    o = Observer(anchor=5 + 5j, centre=0.0, half_width=1.0)
    assert o.read(5 + 5j).label() == "(0.00, 0.00)"                 # today labelled 0.00
    assert Observer(anchor=5 + 5j).read(5 + 5j).label() == "(2.00, 2.00)"   # same today labelled 2.00
