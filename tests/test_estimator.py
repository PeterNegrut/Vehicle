import numpy as np
import pytest

from signal_seeker.decision import best_estimate, disk_kernel
from signal_seeker.estimator import GridBelief
from signal_seeker.information import information_gain, sample_cells
from signal_seeker.spec import ACTIONS, STEP, SUCCESS_RADIUS, Scenario, falloff
from signal_seeker.world import World, random_route, stream


def run(seed=0, readings=15, room=10.0, cell=0.2, sigma=2.0):
    sc = Scenario(room=room, sigma=sigma)
    world, route = World.generate(sc, seed), random_route(sc, seed)
    belief = GridBelief(room, cell, sigma)
    data = [(route[i], world.read(route[i], i)) for i in range(readings)]
    for q, z in data:
        belief.update(q, z)
    return belief, data


def test_starts_uniform_and_stays_normalized():
    b = GridBelief(10, 0.2, 2.0)
    assert np.ptp(b.weight) == 0
    b, _ = run(readings=100)
    assert b.weight.sum() == pytest.approx(1)


@pytest.mark.parametrize("sigma", [0.05, 0.5, 8.0])
def test_numerically_stable(sigma):
    b, _ = run(readings=100, sigma=sigma)
    for a in (b.weight, b.strength, b.background, b.var_s, b.var_b, b.cov):
        assert np.isfinite(a).all()
    assert (b.var_s > 0).all() and (b.var_b > 0).all()
    assert (b.var_s * b.var_b - b.cov**2 > 0).all()


def test_matches_batch_regression():
    """Sequential updates equal one Bayesian linear regression per cell."""
    b, data = run(readings=12, cell=1.0)
    q, z = np.array([d[0] for d in data]), np.array([d[1] for d in data])
    evidence = np.empty(b.weight.shape)
    for i in np.ndindex(evidence.shape):
        H = np.c_[falloff(q[:, 0] - b.x[i], q[:, 1] - b.y[i]), np.ones(len(z))]
        S0, m0 = np.diag([900.0, 25.0]), np.array([100.0, 10.0])
        C = H @ S0 @ H.T + 4.0 * np.eye(len(z))
        r = z - H @ m0
        evidence[i] = -0.5 * (np.linalg.slogdet(C)[1] + r @ np.linalg.solve(C, r))
        K = S0 @ H.T @ np.linalg.inv(C)
        np.testing.assert_allclose([b.strength[i], b.background[i]], m0 + K @ r, rtol=1e-6)
        cov = S0 - K @ H @ S0
        np.testing.assert_allclose([b.var_s[i], b.var_b[i], b.cov[i]], [cov[0, 0], cov[1, 1], cov[0, 1]], rtol=1e-5)
    w = np.exp(evidence - evidence.max())
    np.testing.assert_allclose(b.weight, w / w.sum(), atol=1e-9)


def test_mirrored_readings_give_mirrored_belief():
    b, data = run()
    m = GridBelief(10, 0.2, 2.0)
    for q, z in data:
        m.update([10 - q[0], q[1]], z)
    np.testing.assert_allclose(m.weight, b.weight[:, ::-1], atol=1e-12)


def test_repeated_readings_reduce_background_uncertainty():
    b = GridBelief(10, 0.2, 2.0)
    seen = []
    for _ in range(5):
        b.update([5, 5], 12.0)
        seen.append(b.var_b.mean())
    assert all(a > c for a, c in zip(seen, seen[1:]))


def test_disk_kernel_has_the_right_area():
    for cell in (0.2, 0.1, 0.05):
        area = disk_kernel(cell).sum() * cell**2
        assert area == pytest.approx(np.pi * SUCCESS_RADIUS**2, rel=0.01)
    assert disk_kernel(0.2, fractional_area=False).sum() * 0.04 > 1.2 * np.pi * SUCCESS_RADIUS**2


def test_declares_on_the_heavier_of_two_peaks_not_between_them():
    b = GridBelief(10, 0.1, 2.0)
    b.weight = np.zeros_like(b.weight)
    b.weight[20, 20], b.weight[80, 80] = 0.4, 0.6
    e = best_estimate(b)
    assert np.hypot(*(e.location - [8.05, 8.05])) < 0.3
    assert e.confidence == pytest.approx(0.6) and not e.ready


def test_fft_and_direct_declaration_agree():
    b, _ = run(readings=30, cell=0.1)
    f, d = best_estimate(b), best_estimate(b, method="direct")
    assert f.confidence == pytest.approx(d.confidence)


def test_expected_information_is_never_negative():
    for seed in range(5):
        b, data = run(seed, readings=8)
        for a in ACTIONS:
            assert information_gain(b, data[-1][0] + a) > -1e-9


def symmetric_belief():
    b = GridBelief(30, 0.2, 4.0)
    b.update([15, 15], 10.0)
    return b


def test_full_information_gain_has_no_preferred_direction():
    b = symmetric_belief()
    east, north = (information_gain(b, np.array([15, 15]) + ACTIONS[i]) for i in (0, 2))
    assert east == pytest.approx(north, rel=1e-9)


def test_sampler_has_no_preferred_direction():
    """Regression test for the pilot's evenly spaced sampler."""
    b, rng, diffs = symmetric_belief(), np.random.default_rng(0), []
    for _ in range(300):
        cells = sample_cells(b, rng)
        east, north = (information_gain(b, np.array([15, 15]) + ACTIONS[i], cells) for i in (0, 2))
        diffs.append(north - east)
    assert abs(np.mean(diffs)) < 4 * np.std(diffs) / np.sqrt(len(diffs))


def test_moves_are_all_the_same_length():
    np.testing.assert_allclose(np.hypot(*ACTIONS[:8].T), STEP)


def test_world_is_reproducible_and_streams_are_independent():
    sc = Scenario()
    a, b = World.generate(sc, 7), World.generate(sc, 7)
    assert (a.source == b.source).all() and (a.noise == b.noise).all()
    stream(7, "planner").random(1000)
    assert a.read([1, 1], 3) == World.generate(sc, 7).read([1, 1], 3)


def test_route_respects_budget_and_walls():
    for room in (10, 30):
        sc = Scenario(room=room)
        r = random_route(sc, 1)
        assert len(r) == sc.reading_budget and r.min() >= 0 and r.max() <= room
        assert np.hypot(*np.diff(r, axis=0).T).sum() <= sc.travel_budget + 1e-6
