"""Replay pairs of episodes (greedy and information gain, same world) for the browser."""
import base64, json, sys, zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from signal_seeker.decision import spread
from signal_seeker.engine import run_episode
from signal_seeker.planners import Greedy, InformationGain
from signal_seeker.spec import Scenario
from signal_seeker.world import World

GRID = 100


def record(scenario, planner, seed):
    steps, frames = [], []

    def watch(state, decision):
        e, b = state.estimate, state.belief
        k = b.n // GRID
        w = b.weight.reshape(GRID, k, GRID, k).sum(axis=(1, 3))
        frames.append((np.sqrt(w / w.max()) * 31).round().astype(np.uint8))
        scores = None if decision is None else [None if np.isnan(v) else float(f"{v:.3g}") for v in decision.scores.values]
        steps.append([*np.round(state.position, 2).tolist(), round(state.history[-1][1], 2), *np.round(e.location, 2).tolist(),
                      round(e.confidence, 4), round(spread(b, e.location), 2), round(scenario.travel_budget - state.travel_left, 1),
                      None if decision is None else int(decision.action), None if decision is None else decision.reason, scores])

    ep = run_episode(scenario, planner, seed, observer=watch)
    raw = np.array(frames)
    raw[1:] -= raw[:-1].copy()  # frame differences, modulo 256, compress far better
    return dict(planner=planner.name, outcome=ep.outcome, error=ep.error, steps=steps,
                frames=base64.b64encode(zlib.compress(raw.tobytes(), 9)).decode())


if __name__ == "__main__":  # label:room:sigma:seed ...
    out = []
    for a in sys.argv[1:]:
        label, room, sigma, seed = a.split(":")
        sc = Scenario(room=float(room), sigma=float(sigma))
        w = World.generate(sc, int(seed))
        runs = [record(sc, p, int(seed)) for p in (Greedy(), InformationGain())]
        out.append(dict(label=label.replace("_", " "), room=sc.room, sigma=sc.sigma, seed=int(seed), cap=sc.reading_budget, travel=sc.travel_budget,
                        source=w.source.round(3).tolist(), strength=w.strength, background=w.background, runs=runs))
        print(label, [(r["outcome"], len(r["steps"]), round(r["error"], 2), len(r["frames"]) // 1000) for r in runs], flush=True)
    (ROOT / "results" / "duels.json").write_text(json.dumps(out), encoding="utf-8")
