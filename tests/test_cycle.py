import math
import random

import pytest
import torch

from honeycomb import window
from honeycomb.cycle import Cycle, s_t, sigma_t

F64 = torch.float64


def walk(T=200, B=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.cumsum(torch.randn(T, B, 2, generator=g, dtype=F64), 0) + 100.0


def test_tensor_sigma_matches_reference():
    rng = random.Random(0)
    xs = [0.0, 0.5, 1.0, math.e, 12.0, 1e6, 1e100, 1e300] + [rng.uniform(0, 1e4) for _ in range(500)]
    got = sigma_t(torch.tensor(xs, dtype=F64))
    for x, g in zip(xs, got.tolist()):
        assert g == pytest.approx(window.sigma(x), abs=1e-12)
    assert window.sigma(1.7e308) < 5


def test_constant_series_has_no_surprise():
    z = torch.full((50, 4, 2), 7.0, dtype=F64)
    w, e, sp = Cycle().run(z)
    assert torch.all(w == 2.0) and torch.all(sp == 0.0)


def test_new_today_is_two_two_in_the_new_window():
    z = walk()
    cyc = Cycle()
    st = cyc.start(z[0], torch.ones(z.shape[1], dtype=F64))
    for t in range(1, 20):
        st, *_ = cyc.step(st, z[t])
        d = (z[t] - st.anchor) / st.scale[:, None]
        assert torch.all(d == 0)          # today reads (2,2) in the new perspective


def test_blind_to_level_and_size_of_data():
    z = walk()
    w, _, sp = Cycle().run(z)
    w2, _, sp2 = Cycle().run(z - 12345.0)
    torch.testing.assert_close(w, w2, rtol=0, atol=1e-9)
    c = 3.7e4
    w3, _, sp3 = Cycle().run(z * c, scale0=torch.full((z.shape[1],), c, dtype=F64))
    torch.testing.assert_close(w, w3, rtol=0, atol=1e-9)
    torch.testing.assert_close(sp, sp3, rtol=0, atol=1e-9)


def test_negated_series_reflects_about_two():
    z = walk()
    w, _, _ = Cycle().run(z)
    wn, _, _ = Cycle().run(-z)
    torch.testing.assert_close(wn, 4.0 - w, rtol=0, atol=1e-12)


def test_readings_stay_in_window_through_huge_moves():
    z = walk()
    z[100] += 1e200
    w, _, _ = Cycle().run(z)
    assert torch.all((w > 0) & (w < 4))
