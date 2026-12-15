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


from honeycomb.cycle import OptimisticExpectation


def test_optimism_tries_every_option_before_repeating():
    z = torch.zeros(12, 1, 2, dtype=F64)              # flat: context stays the centre cell
    opt = OptimisticExpectation(1, seed=1)
    Cycle(expect=opt).run(z)
    first9 = opt.N[0, 4]
    assert torch.all(first9 >= 1)                     # all 9 tried within the first 9 cycles in that context
    # once all tried, it settles on the zero-surprise option (stay at (2,2))
    assert first9.argmax().item() == 4


def test_optimism_learns_a_steady_pattern():
    T, B = 600, 16
    t = torch.arange(T, dtype=F64)[:, None, None]
    z = torch.cat([t * 3.0, torch.zeros(T, 1, 1, dtype=F64)], 2).expand(T, B, 2).clone()
    opt = OptimisticExpectation(B, seed=2)
    w, e, sp = Cycle(expect=opt).run(z, scale0=torch.full((B,), 3.0, dtype=F64))
    late = e[-200:]
    hit = ((late[..., 0] == 3.0) & (late[..., 1] == 2.0)).double().mean()
    assert hit > 0.9                                   # expects "up one step" once it has learned
    assert sp[-200:].abs().mean() < sp[:20].abs().mean()


def test_optimism_has_no_direction_lean():
    T, B = 400, 256
    z = walk(T, B, seed=3)
    opt_a = OptimisticExpectation(B, seed=4)
    _, ea, _ = Cycle(expect=opt_a).run(z)
    opt_b = OptimisticExpectation(B, seed=4)
    _, eb, _ = Cycle(expect=opt_b).run(-z)
    assert abs(ea.mean().item() - 2.0) < 0.05          # no lean on symmetric data
    # mirrored data -> mirrored choices, up to random tie-breaks
    up_a = (ea[..., 0] > 2).double().mean(); dn_b = (eb[..., 0] < 2).double().mean()
    assert abs(up_a.item() - dn_b.item()) < 0.03


def test_exploration_fades_with_experience():
    T, B = 800, 64
    z = walk(T, B, seed=5)
    opt = OptimisticExpectation(B, seed=6)
    cyc = Cycle(expect=opt)
    st = cyc.start(z[0], torch.ones(B, dtype=F64))
    greedy = []
    for t in range(1, T):
        b = torch.arange(B)
        N, R = opt.N[b, opt.ctx], opt.R[b, opt.ctx]
        mean = torch.where(N > 0, R / N.clamp_min(1), torch.full_like(R, -1e9))
        best = mean.argmax(1)
        st, *_ = cyc.step(st, z[t])
        greedy.append((opt.choice == best).double().mean().item())
    early, late = sum(greedy[:100]) / 100, sum(greedy[-100:]) / 100
    assert late > early


from honeycomb.cycle import Labelling

LABELLINGS = [Labelling(), Labelling(centre=0.5, half_width=0.5), Labelling(centre=0.0, half_width=1.0),
              Labelling(centre=-7.0, half_width=1000.0, decimals=3), Labelling(centre=2.0, half_width=2.0, decimals=2)]


def test_relabelling_changes_no_internal_choice():
    """Where today is drawn, how wide the window is and how many decimals are
    shown are labels: the observer's every choice and its internal surprise
    are the same under each of them."""
    T, B = 300, 64
    z = walk(T, B, seed=7)
    runs = []
    for L in LABELLINGS:
        opt = OptimisticExpectation(B, seed=8)
        cyc = Cycle(expect=opt, labels=L)
        st = cyc.start(z[0], torch.ones(B, dtype=F64))
        choices, internal = [], []
        for t in range(1, T):
            st, w, e, sp = cyc.step(st, z[t])
            choices.append(opt.choice.clone())
            internal.append((sp / L.half_width).clone())
        runs.append((torch.stack(choices), torch.stack(internal)))
    base_c, base_s = runs[0]
    for c, s_ in runs[1:]:
        assert torch.equal(c, base_c)
        torch.testing.assert_close(s_, base_s, rtol=0, atol=1e-12)


def test_labels_only_move_and_stretch_the_drawing():
    z = walk(100, 8, seed=9)
    A, Bl = Labelling(), Labelling(centre=-3.0, half_width=0.25)
    wa, ea, _ = Cycle(expect=OptimisticExpectation(8, seed=1), labels=A).run(z)
    wb, eb, _ = Cycle(expect=OptimisticExpectation(8, seed=1), labels=Bl).run(z)
    torch.testing.assert_close(A.remove(wa), Bl.remove(wb), rtol=0, atol=1e-12)
    torch.testing.assert_close(A.remove(ea), Bl.remove(eb), rtol=0, atol=1e-12)
    st = Cycle(labels=Bl).start(z[0], torch.ones(8, dtype=F64))
    _, w, _, _ = Cycle(labels=Bl).step(st, z[0])
    assert torch.all(w == -3.0)                                    # "today" carries the chosen label
