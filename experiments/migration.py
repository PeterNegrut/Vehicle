"""Trace the pilot's results to the package, changing one thing at a time.

A  original pilot (results/pilot_room*.json)
B  package engine, pilot worlds, random draws, whole-cell disk and one-axis sampler
C  B + fractional disk
D  C + random-axis sampler
E  package-generated worlds and separate random streams
"""
import json, os, sys
from multiprocessing import Pool

import numpy as np

from runner import ROOT, batch, compact, make_planner
from signal_seeker.planners import InformationGain
from signal_seeker.engine import run_episode
from signal_seeker.spec import Scenario
from signal_seeker.world import World

CONDITIONS = [(r, s) for r in (10.0, 20.0, 30.0) for s in (2.0, 4.0)]


def pilot_world(sc, seed):
    rng = np.random.default_rng([seed, 1])
    source, strength = rng.uniform(0, sc.room, 2), 0
    while strength < 20:
        strength = rng.normal(100, 30)
    background, start = rng.normal(10, 5), rng.uniform(0, sc.room, 2)
    noise = np.random.default_rng([seed, 2]).standard_normal(sc.reading_budget)
    return World(source, strength, background, noise, sc.sigma), start


def pilot_planner(name, random_axis):
    return make_planner(name) if name == "greedy" else InformationGain(500, random_axis)


def work(job):
    sc, seed, stage = Scenario(room=job["room"], sigma=job["sigma"]), job["seed"], job["stage"]
    planner = pilot_planner(job["planner"], stage in "DE")
    if stage == "E":
        return compact(run_episode(sc, planner, seed, cell=0.1))
    world, start = pilot_world(sc, seed)
    shared = np.random.default_rng([seed, 3])
    return compact(run_episode(sc, planner, seed, cell=0.1, world=world, start=start, rngs=(shared, shared), fractional_area=stage != "B"))


if __name__ == "__main__":
    n, stages = int(sys.argv[1]), sys.argv[2]
    with Pool(int(os.environ.get("WORKERS", 6))) as pool:
        for stage in stages:
            for room, sigma in CONDITIONS:
                pilot = {p["planner"]: p for p in json.loads((ROOT / f"results/pilot_room{room:.0f}.json").read_text()) if p["sigma"] == sigma}
                for planner, old in (("greedy", "greedyjit"), ("info_gain", "ig")):
                    jobs = [dict(room=room, sigma=sigma, planner=planner, seed=5000 + k, stage=stage) for k in range(n)]
                    eps = batch(pool, f"migration_{stage}_{planner}_{room:.0f}m_s{sigma:g}" + ("" if n == 400 else f"_n{n}"), jobs, work)
                    line = f"{stage} {room:.0f} {sigma:g} {planner:9} success {np.mean([e['outcome'] == 'success' for e in eps]):.3f}"
                    if stage == "B":
                        a = pilot[old]
                        same = np.mean([e["readings"] == a["readings"][k] and (e["outcome"] == "success") == a["success"][k] for k, e in enumerate(eps)])
                        line += f"  pilot {np.mean(a['success'][:n]):.3f}  same readings and result {same:.4f}  extra pilot travel {np.mean(np.array(a['distance'][:n]) - [e['travel'] for e in eps]):.3f} m"
                    print(line, flush=True)
