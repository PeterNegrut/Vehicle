"""Replay chosen episodes through the estimator and save belief frames for the page."""
import base64, json, sys, zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from signal_seeker.decision import best_estimate
from signal_seeker.estimator import GridBelief
from signal_seeker.spec import DECLARE_CONFIDENCE, SUCCESS_RADIUS, Scenario
from signal_seeker.world import World, random_route


def replay(seed, sigma, frames=False):
    sc = Scenario(sigma=sigma)
    world, route = World.generate(sc, seed), random_route(sc, seed)
    belief, steps, images, stop = GridBelief(sc.room, 0.1, sigma), [], [], None
    for i, q in enumerate(route):
        z = world.read(q, i)
        belief.update(q, z)
        e = best_estimate(belief)
        d = np.hypot(belief.x - e.location[0], belief.y - e.location[1]).ravel()
        order = np.argsort(d)
        spread = d[order][np.searchsorted(np.cumsum(belief.weight.ravel()[order]), 0.5)]
        steps.append([*q, z, *e.location, e.confidence, spread])
        if frames:
            images.append(np.sqrt(belief.weight / belief.weight.max()) * 255)
        if e.confidence >= DECLARE_CONFIDENCE:
            stop = i
            break
    error = float(np.hypot(*(e.location - world.source)))
    out = dict(seed=seed, sigma=sigma, declared=stop is not None, error=error, correct=error <= SUCCESS_RADIUS,
               source=world.source.round(3).tolist(), strength=world.strength, background=world.background,
               steps=[[round(float(v), 3) for v in s] for s in steps])
    if frames:
        raw = np.round(images).astype(np.uint8).tobytes()
        out.update(grid=belief.n, frames=base64.b64encode(zlib.compress(raw, 9)).decode())
    return out


if __name__ == "__main__":
    if sys.argv[1] == "scan":
        for sigma in (1.0, 2.0, 4.0):
            for seed in range(60):
                r = replay(seed, sigma)
                if r["declared"] and 15 <= len(r["steps"]) <= 70:
                    print(sigma, seed, len(r["steps"]), "ok" if r["correct"] else "WRONG", round(r["error"], 2),
                          "src", r["source"], "max spread after 8:", max(s[6] for s in r["steps"][8:]))
    else:  # name:seed:sigma ...
        out = []
        for a in sys.argv[1:]:
            name, seed, sigma = a.split(":")
            out.append(dict(name=name, **replay(int(seed), float(sigma), True)))
            print(name, len(out[-1]["steps"]), out[-1]["correct"], len(out[-1]["frames"]) // 1000, "kB")
        (ROOT / "results" / "replays.json").write_text(json.dumps(out))
