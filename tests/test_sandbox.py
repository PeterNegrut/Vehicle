import http.client
import json
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import runner
from sandbox.jobs import Jobs
from sandbox.server import Server
from sandbox.simulate import LEVELS, STRATEGIES, Cancelled, Setup, reach, simulate
from signal_seeker.engine import run_episode
from signal_seeker.planners import make_planner
from signal_seeker.spec import Scenario
from signal_seeker.world import World, start_position

GOOD = dict(room=10, sigma=4, strength=100, light=[7, 8], start=[2, 2], seed=5)


def direct(setup, planner, threshold):
    """The engine called the way the research code calls it, with nothing from the sandbox."""
    sc = Scenario(room=setup.room, sigma=setup.sigma)
    noise = World.generate(sc, setup.seed).noise
    world = World(np.array(setup.light), setup.strength, setup.background, noise, setup.sigma)
    return run_episode(sc, make_planner(planner), setup.seed, world=world, start=setup.start, threshold=threshold)


@pytest.mark.parametrize("planner", [s[0] for s in STRATEGIES])
def test_every_strategy_matches_the_engine_at_every_threshold(planner):
    setup = Setup.parse(GOOD)
    run = simulate(setup, planner)
    for stop in run["stops"]:
        e = direct(setup, planner, stop["level"])
        outcome = {"success": "success", "wrong_declaration": "wrong", "budget_exhausted": "timeout"}[e.outcome]
        assert (stop["readings"], stop["travel"], stop["outcome"]) == (e.readings, e.travel, outcome)
        steps = run["steps"][: e.readings]
        assert [s["action"] for s in steps[:-1]] == e.actions
        assert [s["reading"] for s in steps] == [round(z, 3) for z in e.observations]
        assert steps[-1]["guess"] == pytest.approx(e.estimate, abs=1e-4) and steps[-1]["confidence"] == pytest.approx(e.confidence, abs=1e-6)


@pytest.mark.parametrize("where", ["10m_s0.5", "20m_s8"])
@pytest.mark.parametrize("planner", ["greedy", "info_gain", "info_gain_recover", "thompson_hold20"])
def test_benchmark_rooms_replay_exactly(where, planner):
    saved = runner.read(ROOT / f"results/step4b/main_{planner}_{where}.json.gz")
    for job, old in list(zip(saved["jobs"], saved["episodes"]))[:2]:
        sc = Scenario(room=job["room"], sigma=job["sigma"])
        w = World.generate(sc, job["seed"])
        setup = Setup(sc.room, sc.sigma, w.strength, tuple(w.source), tuple(start_position(sc, job["seed"])), job["seed"], w.background)
        run = simulate(setup, planner)
        assert "".join(str(s["action"]) for s in run["steps"][:-1]) == old["actions"]
        assert run["stops"][-1]["readings"] == old["readings"]


def test_belief_frames_decode_to_the_belief():
    import base64, zlib
    from sandbox.simulate import shrink
    run = simulate(Setup.parse(GOOD), "greedy")
    raw = np.frombuffer(zlib.decompress(base64.b64decode(run["frames"])), np.uint8).reshape(-1, run["side"], run["side"])
    frames, seen = np.cumsum(raw, axis=0, dtype=np.uint8), []
    run_episode(Scenario(sigma=4.0), make_planner("greedy"), 5, world=Setup.parse(GOOD).world, start=(2.0, 2.0), threshold=LEVELS[-1],
                observer=lambda s, d: seen.append(shrink(s.belief.weight, 2)))
    assert len(frames) == len(run["steps"]) == len(seen)
    for f, w in zip(frames, seen):
        assert np.abs(f / 255 - np.sqrt(w / w.max())).max() <= 0.5 / 255 + 1e-9
    odd = shrink(np.ones((7, 7)), 3)
    assert odd.shape == (3, 3) and np.allclose(odd, 1)


@pytest.mark.parametrize("light,start", [([0, 0], [0, 0]), ([10, 10], [0, 0]), ([10, 0], [10, 10]), ([5, 5], [5, 5])])
def test_walls_corners_and_starting_on_the_light(light, start):
    run = simulate(Setup.parse(dict(GOOD, sigma=8, light=light, start=start)), "info_gain_recover")
    at = np.array([s["at"] for s in run["steps"]])
    assert at.min() >= 0 and at.max() <= 10 and len(at) <= 100 and run["steps"][-1]["travel"] <= 40


@pytest.mark.parametrize("change,message", [
    (dict(room=9), "Room size"), (dict(room=10.5), "whole"), (dict(room=True), "Room size"), (dict(sigma=0), "noise"), (dict(sigma=float("nan")), "noise"),
    (dict(strength="100"), "strength"), (dict(light=[11, 1]), "Light"), (dict(light=[1]), "Light"), (dict(start=[-0.1, 1]), "Robot"), (dict(seed=1.5), "whole"), (dict(seed=None), "pattern")])
def test_bad_setups_are_refused_in_plain_words(change, message):
    with pytest.raises(ValueError, match=message):
        Setup.parse(dict(GOOD, **change))


def test_reach_is_where_light_equals_noise():
    world = replace(Setup.parse(GOOD).world, source=np.zeros(2))
    assert world.signal_to_noise((reach(100, 4), 0)) == pytest.approx(1)


def wait(jobs, name, states=("done",)):
    end = time.time() + 60
    while time.time() < end:
        if (s := jobs.status(name))["state"] in states:
            return s
        time.sleep(0.02)
    raise AssertionError(jobs.status(name))


@pytest.fixture(scope="module")
def jobs():
    j = Jobs()
    yield j
    j.close()


def test_results_are_cached_and_shared(jobs):
    setup, before = Setup.parse(GOOD), jobs.computed
    a = jobs.race(setup, ["greedy", "info_gain"]); wait(jobs, a)
    b = jobs.race(setup, ["greedy", "info_gain"])
    assert jobs.status(b)["state"] == "done" and jobs.result(a) == jobs.result(b) and jobs.computed == before + 2
    c = jobs.race(setup, ["greedy", "wander"]); wait(jobs, c)
    assert jobs.computed == before + 3  # only the new strategy ran
    d = jobs.race(replace(setup, seed=6), ["greedy", "greedy"]); wait(jobs, d)
    assert jobs.computed == before + 4  # one search serves both sides
    assert json.loads(jobs.result(a))["runs"][0] == simulate(setup, "greedy")


def test_cancel_stops_the_work_and_the_next_run_is_complete(jobs):
    slow = Setup.parse(dict(GOOD, room=30, sigma=0.5, light=[29, 29], start=[1, 1]))
    name = jobs.race(slow, ["wander", "greedy_parks"])
    while min(jobs.status(name)["readings"]) < 2:
        time.sleep(0.02)
    runs = jobs.races[name]
    started = time.time(); jobs.stop(name)
    while any(r.state == "running" for r in runs):
        time.sleep(0.02)
        assert time.time() - started < 5
    assert {r.state for r in runs} == {"cancelled"} and not jobs.active and len(jobs.free) == 64
    with pytest.raises(KeyError):
        jobs.status(name)
    again = jobs.race(Setup.parse(GOOD), ["sweep_5", "wander"]); wait(jobs, again)


def test_cancelling_one_race_leaves_shared_work_alone(jobs):
    setup = Setup.parse(dict(GOOD, seed=77, room=20))
    a, b = (jobs.race(setup, ["wander", "sweep_5"]) for _ in range(2))
    jobs.stop(a)
    wait(jobs, b)


def test_old_results_are_dropped_when_the_cache_is_full(jobs):
    small = jobs.cache_bytes
    try:
        jobs.cache_bytes = 1
        wait(jobs, jobs.race(Setup.parse(dict(GOOD, seed=80)), ["greedy", "wander"]))
        assert len(jobs.cache) == 1
    finally:
        jobs.cache_bytes = small


def _crash(slot, setup, planner):
    import os
    os._exit(1)


def test_a_crashed_worker_is_reported_and_replaced():
    from sandbox.jobs import _work
    j = Jobs(workers=1, work=_crash)
    try:
        wait(j, j.race(Setup.parse(GOOD), ["greedy", "greedy"]), ("failed",))
        j.work = _work
        wait(j, j.race(Setup.parse(GOOD), ["greedy", "greedy"]))
    finally:
        j.close()


@pytest.fixture(scope="module")
def server(jobs):
    s = Server(0, jobs)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown(); s.server_close()


def ask(server, method, path, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
    if body is not None:
        headers.setdefault("Content-Type", "application/json")
    c.request(method, path, body if body is None or isinstance(body, str) else json.dumps(body), headers)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def test_server_runs_a_race_and_refuses_the_rest(server):
    body = dict(setup=GOOD, planners=["greedy", "info_gain"])
    code, data = ask(server, "POST", "/api/races", body)
    name = json.loads(data)["id"]
    wait(server.jobs, name)
    code, data = ask(server, "GET", f"/api/races/{name}/result")
    assert code == 200 and json.loads(data)["runs"][1] == simulate(Setup.parse(GOOD), "info_gain")
    assert ask(server, "DELETE", f"/api/races/{name}")[0] == 200 and ask(server, "GET", f"/api/races/{name}")[0] == 404
    assert ask(server, "POST", "/api/races", body, Origin="http://evil.example")[0] == 403
    assert ask(server, "GET", "/", Host="evil.example")[0] == 403
    assert ask(server, "POST", "/api/races", json.dumps(body), **{"Content-Type": "text/plain"})[0] == 400
    for bad in ("{", "[]", "null", dict(setup=GOOD, planners=["greedy"]), dict(setup=GOOD, planners=["greedy", "nope"]), dict(setup=dict(GOOD, room=99), planners=["greedy", "greedy"])):
        assert ask(server, "POST", "/api/races", bad)[0] == 400
    for path in ("/../pyproject.toml", "/static/app.js", "/api/races/999", "/api/races/1/other"):
        assert ask(server, "GET", path)[0] == 404
