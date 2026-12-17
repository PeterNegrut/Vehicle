import sys
from pathlib import Path

import numpy as np
import pytest

from signal_seeker.decision import Estimate
from signal_seeker.engine import run_episode, valid_actions
from signal_seeker.estimator import BeliefView, GridBelief
from signal_seeker.planners import REGISTRY, ExploreThenApproach, Greedy, InformationGain, PlannerInput, Sweep, Thompson, make_planner
from signal_seeker.spec import ACTIONS, STAY, Scenario

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import runner

SMALL = Scenario(room=4.0, sigma=4.0)


def state(position, room=10.0, travel=40.0, belief=None, estimate=None):
    position = np.array(position, float)
    belief = belief or GridBelief(room, 0.2, 4.0)
    return PlannerInput(position, BeliefView(belief), (), travel, 50, valid_actions(position, travel, room),
                        lambda: estimate or Estimate(np.full(2, room / 2), 0.1))


def ready(planner):
    planner.reset(np.random.default_rng(0), np.random.default_rng(1))
    return planner


def same(a, b):
    a, b = a.as_dict(), b.as_dict()
    a.pop("seconds"); b.pop("seconds")
    return a == b


@pytest.mark.parametrize("name", REGISTRY)
def test_every_planner_obeys_the_rules_and_replays(name):
    for seed in range(3):
        a, b = (run_episode(SMALL, make_planner(name), seed, cell=0.2) for _ in range(2))
        assert same(a, b) and a.planner == name
        assert a.travel <= SMALL.travel_budget and a.readings <= SMALL.reading_budget


@pytest.mark.parametrize("name", REGISTRY)
def test_every_planner_copes_with_no_travel_left(name):
    assert ready(make_planner(name)).choose(state([5, 5], travel=0.0)).action == STAY


def test_unknown_planner_is_rejected():
    with pytest.raises(ValueError, match="unknown planner"):
        make_planner("greddy")


def test_thompson_targets_follow_the_belief():
    b = GridBelief(10, 0.2, 4.0)
    b.weight = np.zeros_like(b.weight)
    b.weight[10, 40], b.weight[40, 10] = 0.25, 0.75  # [row=y, col=x]
    t, hits = ready(Thompson()), []
    for _ in range(2000):
        t.choose(state([5, 5], belief=b))
        hits.append(t.target[1] > 5)
        assert np.hypot(*(t.target - ([2.1, 8.1] if hits[-1] else [8.1, 2.1]))) < 0.15
    assert abs(np.mean(hits) - 0.75) < 0.04


@pytest.mark.parametrize("room,spacing", [(10, 2.5), (20, 5.0), (30, 7.5)])
def test_sweep_covers_the_room(room, spacing):
    s, p, seen = ready(Sweep(spacing)), np.array([1.0, 2.0]), []
    for _ in range(int(3 * room * room / spacing)):
        p = np.clip(p + ACTIONS[s.choose(state(p, room, 1e9)).action], 0, room)
        seen.append(p)
    grid = np.stack(np.meshgrid(np.linspace(0, room, 25), np.linspace(0, room, 25)), -1).reshape(-1, 2)
    nearest = np.hypot(*(grid[:, None] - np.array(seen)).T).min(axis=0)
    assert nearest.max() <= spacing / 2 * np.sqrt(2) + 0.5


def test_wait_limit_and_corner_escape(monkeypatch):
    from signal_seeker import planners
    # Staying always looks slightly better than moving.
    monkeypatch.setattr(planners, "information_gain", lambda b, q, c: 1.0 if np.allclose(q, here) else 0.5)
    here = np.array([0.0, 10.0])
    plain, capped, corner = (ready(InformationGain(stay_limit=l, corner_escape=c)) for l, c in ((None, False), (4, False), (4, True)))
    assert [plain.choose(state(here)).action for _ in range(6)] == [STAY] * 6
    picks = [capped.choose(state(here)).action for _ in range(6)]
    assert picks[:4] == [STAY] * 4 and picks[4] != STAY and picks[5] == STAY
    assert [corner.choose(state(here)).action for _ in range(4)] == [STAY] * 4
    p = here.copy()
    for _ in range(4):
        a = corner.choose(state(p)).action
        assert a == 7  # south-east, into the room
        p = p + ACTIONS[a]
    assert ready(InformationGain(stay_limit=0)).choose(state(here)).action != STAY


def test_explore_then_approach_switches_with_a_gap(monkeypatch):
    from signal_seeker import planners
    h, values = ready(ExploreThenApproach(Sweep())), iter([5.0, 2.0, 1.0, 2.0, 3.0, 2.0])
    monkeypatch.setattr(planners, "spread", lambda b, l: next(values))
    modes = []
    for _ in range(6):
        h.choose(state([5, 5])); modes.append(h.approaching)
    assert modes == [False, False, True, True, False, False]


def test_watched_thresholds_match_separate_runs():
    sc, levels = Scenario(sigma=1.0), (0.85, 0.9, 0.95)
    for seed in range(3):
        full = run_episode(sc, Greedy(), seed, cell=0.2, threshold=0.99, watch=levels)
        for c in full.crossings[:3]:
            alone = run_episode(sc, Greedy(), seed, cell=0.2, threshold=c["threshold"])
            assert (alone.readings, alone.travel, alone.error) == (c["readings"], c["travel"], c["error"])


class Inline:
    imap = staticmethod(lambda f, jobs, chunksize=1: map(f, jobs))


def test_saved_batches_are_never_reused_after_a_change(tmp_path, monkeypatch):
    jobs = [dict(room=4.0, sigma=4.0, planner="wander", seed=s, cell=0.2) for s in range(3)]
    first = runner.batch(Inline, "x", jobs, root=tmp_path)
    assert runner.batch(None, "x", jobs, root=tmp_path) == first  # no pool needed, read from disk
    with pytest.raises(SystemExit):
        runner.batch(Inline, "x", jobs[:2], root=tmp_path)
    before = runner.fingerprint(jobs, runner.one)
    monkeypatch.setitem(REGISTRY, "wander", lambda: __import__("signal_seeker.planners", fromlist=["Wander"]).Wander(0.5))
    assert runner.fingerprint(jobs, runner.one) != before
    with pytest.raises(SystemExit):
        runner.batch(Inline, "x", jobs, root=tmp_path)


def test_interrupted_batches_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "CHUNK", 2)
    jobs = [dict(room=4.0, sigma=4.0, planner="wander", seed=s, cell=0.2) for s in range(5)]
    ran = []

    class Dies:
        def imap(self, f, some, chunksize=1):
            if len(ran) >= 4:
                raise KeyboardInterrupt
            ran.extend(some)
            return map(f, some)

    with pytest.raises(KeyboardInterrupt):
        runner.batch(Dies(), "y", jobs, root=tmp_path)
    ran.clear()
    again = runner.batch(Dies(), "y", jobs, root=tmp_path)
    assert len(ran) == 1 and [e["seed"] for e in again] == list(range(5))


def always_stay(monkeypatch, spreads):
    """Information gain always prefers to wait, and the spread follows a script."""
    from signal_seeker import planners
    monkeypatch.setattr(planners, "information_gain", lambda b, q, c: 0.0)
    monkeypatch.setattr(planners, "best_action", lambda s, rng: STAY if s.maximize and not np.isnan(s.values[STAY]) else int(
        np.nanargmax(s.values if s.maximize else -s.values)))
    values = iter(spreads)
    monkeypatch.setattr(planners, "spread", lambda b, l: next(values))


def test_approaching_clears_the_escape_queue_and_the_wait_count(monkeypatch):
    # Four waits, one escape move, two approach moves, then exploring again.
    always_stay(monkeypatch, [5.0] * 5 + [1.0, 1.0] + [5.0] * 5)
    h = ready(make_planner("info_gain_corner_approach"))
    corner = state([0, 10])
    reasons = [h.choose(corner).reason for _ in range(12)]
    assert reasons[4] == "leaving the corner" and reasons[5:7] == ["approach"] * 2
    # A leftover queue would give "leaving the corner" at once, a leftover count would cut the waits short.
    assert reasons[7:] == ["explore"] * 4 + ["leaving the corner"]


def test_a_wait_count_does_not_survive_an_approach(monkeypatch):
    always_stay(monkeypatch, [5.0] * 3 + [1.0] + [5.0] * 5)
    h = ready(make_planner("info_gain_corner_approach"))
    assert [h.choose(state([0, 10])).reason for _ in range(9)] == ["explore"] * 3 + ["approach"] + ["explore"] * 4 + ["leaving the corner"]


def test_recovery_approaches_a_known_spot_and_otherwise_leaves_the_corner(monkeypatch):
    always_stay(monkeypatch, [2.4, 2.4, 2.5])  # read only when a fifth wait is proposed, and while approaching
    r = ready(make_planner("info_gain_recover"))
    reasons = [r.choose(state([0, 10])).reason for _ in range(10)]
    assert reasons == ["explore"] * 4 + ["approach"] * 2 + ["explore"] * 4
    always_stay(monkeypatch, [2.5])
    r = ready(make_planner("info_gain_recover"))
    reasons = [r.choose(state([0, 10])).reason for _ in range(8)]
    assert reasons == ["explore"] * 4 + ["leaving the corner"] * 4
    always_stay(monkeypatch, [2.5])
    r = ready(make_planner("info_gain_recover"))
    assert [r.choose(state([5, 5])).reason for _ in range(5)][-1] == "waited long enough"


def test_recovery_is_plain_information_gain_until_it_triggers():
    sc = Scenario(room=10.0, sigma=8.0)
    triggered = 0
    for seed in range(12):
        seen = []
        a = run_episode(sc, make_planner("info_gain"), seed, cell=0.2, threshold=0.99)
        b = run_episode(sc, make_planner("info_gain_recover"), seed, cell=0.2, threshold=0.99,
                        observer=lambda s, d: seen.append(d.reason if d else None))
        k = next((i for i, r in enumerate(seen) if r not in ("explore", "no travel left", None)), None)
        triggered += k is not None
        assert a.actions[:k] == b.actions[:k] if k is not None else same(a, b) or a.actions == b.actions
    assert triggered


def test_sample_count_changes_the_named_planner_and_nothing_else():
    job = dict(room=4.0, sigma=4.0, seed=0, samples=50)
    p = runner.planner_for(dict(job, planner="info_gain_corner_approach"))
    assert p.name == "info_gain_corner_approach" and p.explorer.samples == 50 and p.explorer.corner_escape
    assert runner.planner_for(dict(job, planner="info_gain_recover")).approach_below == 2.5
    assert runner.one(dict(job, planner="info_gain_approach", cell=0.2))["planner"] == "info_gain_approach"
    for name in ("greedy", "thompson_hold20", "sweep_7.5_approach"):
        with pytest.raises(ValueError, match="samples"):
            runner.planner_for(dict(job, planner=name))
    with pytest.raises(ValueError, match="unknown job settings"):
        runner.planner_for(dict(room=4.0, sigma=4.0, seed=0, planner="info_gain", sample=50))


def test_bootstrap_keeps_seeds_paired_across_conditions():
    from stats import seed_bootstrap
    column = np.random.default_rng(0).normal(size=200)
    one = seed_bootstrap(column)
    # The same seeds repeated in five conditions are not five times the evidence.
    assert seed_bootstrap(np.repeat(column[:, None], 5, axis=1)) == pytest.approx(one)
    low, high = one[1:]
    assert 0.8 < (high - low) / (2 * 1.96 * column.std() / np.sqrt(200)) < 1.2
