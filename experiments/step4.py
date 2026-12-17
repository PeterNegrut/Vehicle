"""Step 4: cheap competitors, corner fixes and the declaration threshold.

tune       sweep spacing and Thompson hold, on their own seeds
controls   every planner in seven conditions, 200 shared worlds each
threshold  greedy and information gain run to 99%, recording lower thresholds on the way
"""
import os, sys
from multiprocessing import Pool

import numpy as np

from runner import ROOT, batch, one

RUNS = ROOT / "results" / "step4"
SEVEN = [(10.0, 0.5), (20.0, 1.0), (30.0, 1.0), (20.0, 4.0), (30.0, 4.0), (20.0, 8.0), (30.0, 8.0)]
TUNE = ["thompson", "thompson_hold5", "thompson_hold20", "sweep_2.5", "sweep_5", "sweep_7.5",
        "sweep_2.5_approach", "sweep_5_approach", "sweep_7.5_approach",
        "thompson_hold40", "thompson_arrive", "sweep_10_approach", "sweep_15_approach"]
CONTROLS = ["greedy", "greedy_parks", "greedy_nearest", "info_gain", "info_gain_no_stay", "info_gain_wait4", "info_gain_corner",
            "wander", "wander_approach", "info_gain_approach"]
LEVELS = [0.85, 0.9, 0.95, 0.975]


def report(name, eps):
    share = lambda o: 100 * np.mean([e["outcome"] == o for e in eps])
    ms = 1000 * sum(sum(e["seconds"].values()) for e in eps) / sum(e["readings"] for e in eps)
    print(f"{name:42} success {share('success'):5.1f} wrong {share('wrong_declaration'):4.1f} timeout {share('budget_exhausted'):4.1f} "
          f"travel {np.mean([e['travel'] for e in eps]):5.1f} readings {np.mean([e['readings'] for e in eps]):4.0f} ms/reading {ms:5.1f}", flush=True)


if __name__ == "__main__":
    study, extra = sys.argv[1], sys.argv[2:]  # extra: more planner names for controls, chosen by tuning
    plan = dict(tune=(TUNE, [(10.0, 2.0), (20.0, 4.0), (30.0, 4.0)], 7000, 100, {}),
                controls=(CONTROLS + extra, SEVEN, 6000, 200, {}),
                threshold=(["greedy", "info_gain"], SEVEN, 8000, 300, dict(threshold=0.99, watch=LEVELS)))
    names, conditions, first, n, options = plan[study]
    with Pool(int(os.environ.get("WORKERS", 6))) as pool:
        for room, sigma in conditions:
            for planner in names:
                jobs = [dict(room=room, sigma=sigma, planner=planner, seed=first + k, **options) for k in range(n)]
                name = f"{study}_{planner}_{room:.0f}m_s{sigma:g}"
                report(name, batch(pool, name, jobs, one, RUNS))
