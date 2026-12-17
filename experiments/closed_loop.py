"""Do the numerical shortcuts change what the robot achieves? Usage: closed_loop.py STUDY N

map    both planners in all 15 room and noise conditions, default settings
fine   same seeds, cells half the size
s2000  same seeds, 2,000 samples instead of 500
luck   60 worlds, 12 repeats each with the world and sensor noise fixed. Greedy is nearly
       deterministic here, so this cannot tell a bad room from bad noise
noise  60 worlds, 12 repeats each with fresh sensor noise and planner luck
"""
import os, sys
from multiprocessing import Pool

import numpy as np

from runner import batch, one
from signal_seeker.spec import Scenario

ROOMS, SIGMAS = (10.0, 20.0, 30.0), (0.5, 1.0, 2.0, 4.0, 8.0)
CHECKS = [(10.0, 0.5), (10.0, 1.0), (20.0, 2.0), (20.0, 4.0), (30.0, 2.0), (30.0, 4.0), (30.0, 8.0)]
FIRST_SEED = 2000  # development range


def report(name, eps):
    share = lambda o: np.mean([e["outcome"] == o for e in eps])
    print(f"{name:34} success {share('success'):.3f} wrong {share('wrong_declaration'):.3f} timeout {share('budget_exhausted'):.3f} "
          f"travel {np.mean([e['travel'] for e in eps]):.1f} readings {np.mean([e['readings'] for e in eps]):.0f}", flush=True)


if __name__ == "__main__":
    study, n = sys.argv[1], int(sys.argv[2])
    with Pool(int(os.environ.get("WORKERS", 6))) as pool:
        conditions = [(r, s) for r in ROOMS for s in SIGMAS] if study == "map" else CHECKS
        if study in ("luck", "noise"):
            conditions = [(20.0, 2.0), (30.0, 4.0)]
        for room, sigma in conditions:
            for planner in ("greedy", "info_gain"):
                if study == "s2000" and planner == "greedy":
                    continue
                base = dict(room=room, sigma=sigma, planner=planner)
                if study == "fine":
                    base["cell"] = Scenario(room=room, sigma=sigma).default_cell / 2
                if study == "s2000":
                    base["samples"] = 2000
                if study == "luck":
                    jobs = [dict(base, seed=FIRST_SEED + k, planner_seed=10_000_000 + 1000 * k + j) for k in range(60) for j in range(12)]
                elif study == "noise":
                    repeat = lambda k, j: 20_000_000 + 1000 * k + j
                    jobs = [dict(base, seed=FIRST_SEED + k, planner_seed=repeat(k, j), noise_seed=repeat(k, j)) for k in range(60) for j in range(12)]
                else:
                    jobs = [dict(base, seed=FIRST_SEED + k) for k in range(n)]
                name = f"{study}_{planner}_{room:.0f}m_s{sigma:g}"
                report(name, batch(pool, name, jobs, one))
