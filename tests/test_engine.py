import dataclasses

import numpy as np
import pytest

from signal_seeker import engine
from signal_seeker.decision import Estimate, best_estimate, could_declare
from signal_seeker.engine import Outcome, run_episode, valid_actions
from signal_seeker.estimator import BeliefView, GridBelief
from signal_seeker.information import information_gain, sample_cells
from signal_seeker.planners import ActionScores, Decision, Greedy, InformationGain
from signal_seeker.spec import ACTIONS, STAY, STEP, Prior, Scenario
from signal_seeker.world import World, start_position, stream

SMALL = Scenario(room=4.0, sigma=4.0)
PLANNERS = [Greedy, InformationGain]


class Script:
    name = "script"

    def __init__(self, actions, burn=0):
        self.script, self.burn = list(actions), burn

    def reset(self, planner_rng, sampler_rng):
        self.todo, self.rng = list(self.script), planner_rng

    def choose(self, state):
        self.rng.random(self.burn)
        a = self.todo.pop(0) if self.todo else STAY
        return Decision(a, ActionScores(np.zeros(9), "none", "", True), "script")


def without_time(episode):
    d = episode.as_dict()
    d.pop("seconds")
    return d


def never_declare(monkeypatch):
    monkeypatch.setattr(engine, "could_declare", lambda *a, **k: False)


def test_script_gives_exactly_the_expected_readings(monkeypatch):
    never_declare(monkeypatch)
    sc, seen = Scenario(room=10), []
    world = World.generate(sc, 3)
    e = run_episode(sc, Script([0, 2, STAY]), 3, world=world, start=[5, 5], cell=0.5,
                    observer=lambda s, d: seen.append(s.position.copy()))
    np.testing.assert_allclose(seen[:4], [[5, 5], [5.5, 5], [5.5, 5.5], [5.5, 5.5]])
    assert e.observations[:4] == [world.read(p, i) for i, p in enumerate(seen[:4])]
    assert e.travel == 2 * STEP and e.outcome == Outcome.BUDGET_EXHAUSTED


def test_nothing_happens_after_the_last_reading(monkeypatch):
    never_declare(monkeypatch)
    e = run_episode(SMALL, Greedy(), 1, cell=0.2)
    assert e.readings == SMALL.reading_budget == len(e.actions) + 1
    assert e.outcome == Outcome.BUDGET_EXHAUSTED  # forced estimate is never a success


def test_declaring_on_the_last_reading_counts(monkeypatch):
    sc = SMALL
    world = World.generate(sc, 1)
    calls = []

    def rigged(belief, fractional_area=True):
        calls.append(1)
        return Estimate(world.source, 1.0 if len(calls) == sc.reading_budget else 0.0)

    monkeypatch.setattr(engine, "could_declare", lambda *a, **k: True)
    monkeypatch.setattr(engine, "best_estimate", rigged)
    e = run_episode(sc, Script([]), 1, cell=0.2)
    assert e.readings == sc.reading_budget and e.outcome == Outcome.SUCCESS


@pytest.mark.parametrize("make", PLANNERS)
def test_budgets_and_walls_hold_when_travel_runs_out(make, monkeypatch):
    never_declare(monkeypatch)
    for seed in range(4):
        seen = []
        e = run_episode(SMALL, make(), seed, cell=0.2, observer=lambda s, d: seen.append((s.position.copy(), s.travel_left, d)))
        p = np.array([x[0] for x in seen])
        assert p.min() >= 0 and p.max() <= SMALL.room
        assert e.travel <= SMALL.travel_budget + 1e-9
        assert all(d.action == STAY for _, left, d in seen[:-1] if left < STEP - 1e-9)


@pytest.mark.parametrize("spot,blocked", [([0, 0], {3, 4, 5, 6, 7}), ([10, 10], {7, 0, 1, 2, 3}), ([0, 5], {3, 4, 5}), ([5, 10], {1, 2, 3})])
def test_moving_along_a_wall_is_allowed(spot, blocked):
    valid = valid_actions(np.array(spot, float), 10.0, 10.0)
    assert set(np.flatnonzero(~valid)) == blocked


@pytest.mark.parametrize("make", PLANNERS)
def test_episodes_replay_identically(make):
    assert without_time(run_episode(SMALL, make(), 5, cell=0.2)) == without_time(run_episode(SMALL, make(), 5, cell=0.2))


def test_planner_randomness_does_not_touch_the_world():
    a = run_episode(SMALL, Script([0, 1]), 2, cell=0.2, start=[1, 1])
    b = run_episode(SMALL, Script([0, 1], burn=100), 2, cell=0.2, start=[1, 1])
    c = run_episode(SMALL, Script([0, 1]), 2, cell=0.2, start=[1, 1], planner_seed=99)
    assert a.observations == b.observations == c.observations


def test_invalid_actions_are_rejected():
    for bad in (4, 12, -1, None):  # 4 is west, into the wall
        with pytest.raises(ValueError, match="invalid action"):
            run_episode(SMALL, Script([bad]), 1, cell=0.2, start=[0, 2])


def test_planner_cannot_change_the_belief_or_see_the_source():
    states = []
    run_episode(SMALL, Greedy(), 1, cell=0.2, observer=lambda s, d: states.append(s))
    s = states[0]
    with pytest.raises(ValueError):
        s.belief.weight[:] = 0
    with pytest.raises(ValueError):
        s.position[0] = 0
    assert not hasattr(s.belief, "update")
    source = World.generate(SMALL, 1).source
    for f in dataclasses.fields(s):
        v = getattr(s, f.name)
        assert not isinstance(v, World)
        if isinstance(v, np.ndarray) and v.shape == (2,):
            assert not np.allclose(v, source)


def test_greedy_escapes_only_when_it_can_move():
    belief = GridBelief(10, 0.1, 2.0)
    here = np.array([5.05, 5.05])
    def choose(valid, **kw):
        g = Greedy(**kw); g.reset(np.random.default_rng(0), None)
        from signal_seeker.planners import PlannerInput
        return g.choose(PlannerInput(here, BeliefView(belief), (), 1, 1, valid, lambda: Estimate(here, 0.5)))
    everything, only_stay = np.ones(9, bool), np.arange(9) == STAY
    assert choose(everything).action != STAY
    assert choose(everything, parked="stay").action == STAY
    assert choose(only_stay).action == STAY


def test_skipping_the_declaration_search_never_misses_one():
    sc = Scenario(sigma=1.0)
    for seed in range(4):
        world, b, p = World.generate(sc, seed), GridBelief(10, 0.1, 1.0), start_position(sc, seed)
        for i in range(60):
            q = p + (world.source - p) * min(1, i / 30)
            b.update(q, world.read(q, i))
            if best_estimate(b).ready:
                assert could_declare(b)


@pytest.mark.parametrize("room,cell", [(10, 0.1), (10, 0.05), (20, 0.1), (30, 0.1)])
def test_equivalent_moves_win_equally_often(room, cell):
    """The planner takes the maximum, so equal averages are not enough."""
    b, here = GridBelief(room, cell, 4.0), np.full(2, room / 2)
    b.update(here, 10.0)
    rng, wins, gains = np.random.default_rng(0), np.zeros(4), []
    for _ in range(1500):
        cells = sample_cells(b, rng)
        g = [information_gain(b, here + ACTIONS[a], cells) for a in (0, 2, 4, 6)]
        gains.append(g)
        wins[np.argmax(g)] += 1
    horizontal = (wins[0] + wins[2]) / wins.sum()
    assert abs(horizontal - 0.5) < 4 * 0.5 / np.sqrt(wins.sum())
    sd = np.std(gains, axis=0)
    assert sd.max() / sd.min() < 1.15


@pytest.mark.parametrize("bad", [dict(room=0), dict(room=np.nan), dict(sigma=0), dict(sigma=-1),
                                 dict(prior=Prior(strength_mean=10, strength_sd=0)), dict(min_strength=500)])
def test_impossible_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        Scenario(**bad)
