"""Run several planners in the same world and save compact replays for the browser.

Usage: export_race.py [--threshold=0.9] [--out=races.json] label:room:sigma:seed[:planner,planner...] ...
"""
import base64, json, sys, zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from signal_seeker.engine import run_episode
from signal_seeker.planners import make_planner
from signal_seeker.spec import STAY, STEP, Scenario
from signal_seeker.world import World

GRID = 50
RACERS = ["greedy", "info_gain", "info_gain_approach", "thompson_hold20", "sweep_7.5_approach", "wander_approach"]


def record(sc, name, seed, threshold=0.9):
    steps, frames = [], []

    def watch(state, decision):
        e, b = state.estimate, state.belief
        k = b.n // GRID
        w = b.weight.reshape(GRID, k, GRID, k).sum(axis=(1, 3))
        frames.append((np.sqrt(w / w.max()) * 31).round().astype(np.uint8))
        kind = 3 if decision is None else 0 if decision.action != STAY else 1 if state.travel_left >= STEP - 1e-9 else 2
        steps.append([*np.round(state.position, 2).tolist(), *np.round(e.location, 2).tolist(), round(e.confidence, 3), kind,
                      "" if decision is None else decision.reason])

    ep = run_episode(sc, make_planner(name), seed, observer=watch, threshold=threshold)
    raw = np.array(frames)
    raw[1:] -= raw[:-1].copy()
    return dict(planner=name, outcome=ep.outcome, error=round(ep.error, 3), travel=ep.travel, steps=steps,
                frames=base64.b64encode(zlib.compress(raw.tobytes(), 9)).decode())


if __name__ == "__main__":
    options = dict(a[2:].split("=") for a in sys.argv[1:] if a.startswith("--"))
    threshold, out = float(options.get("threshold", 0.9)), []
    for a in (a for a in sys.argv[1:] if not a.startswith("--")):
        label, room, sigma, seed, *names = a.split(":")
        sc = Scenario(room=float(room), sigma=float(sigma))
        runs = [record(sc, n, int(seed), threshold) for n in (names[0].split(",") if names else RACERS)]
        out.append(dict(label=label.replace("_", " "), room=sc.room, sigma=sc.sigma, seed=int(seed),
                        source=World.generate(sc, int(seed)).source.round(3).tolist(), runs=runs))
        print(label, [(r["planner"], r["outcome"][:7], len(r["steps"]), len(r["frames"]) // 1000) for r in runs], flush=True)
    (ROOT / "results" / options.get("out", "races.json")).write_text(json.dumps(out), encoding="utf-8")
