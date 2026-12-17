"""Step 4b: do hybrids beat a simple lookup? Protocol frozen in docs/STEP4B_PROTOCOL.md.

main    7 planners, 10 conditions, 400 shared development seeds. Runs to 99.9% and records
        lower thresholds on the way, so 99% (primary) is read from the same run
timing  one process, real 99% stops, planners interleaved. Run alone, after main
"""
import os, sys
from multiprocessing import Pool

from runner import ROOT, batch, one
from step4 import report

RUNS = ROOT / "results" / "step4b"
CONDITIONS = [(10.0, 0.5), (20.0, 1.0), (30.0, 1.0), (10.0, 2.0), (20.0, 2.0), (30.0, 2.0),
              (20.0, 4.0), (30.0, 4.0), (20.0, 8.0), (30.0, 8.0)]
PLANNERS = ["greedy", "info_gain", "thompson_hold20", "sweep_7.5_approach",
            "info_gain_approach", "info_gain_corner_approach", "info_gain_recover"]
FIRST_SEED, EPISODES, TIMED = 9000, 400, 30
PRIMARY, WATCH, LAST = 0.99, [0.9, 0.95, 0.975, 0.99], 0.999


def lookup(room: float, sigma: float) -> str:
    """The frozen selector. Uses only what the robot is told before it starts."""
    if sigma <= 1:
        return "thompson_hold20"
    return "greedy" if sigma <= 2 else "info_gain"


if __name__ == "__main__":
    study = sys.argv[1] if len(sys.argv) > 1 else ""
    if study not in ("main", "timing"):
        raise SystemExit(__doc__)
    with Pool(1 if study == "timing" else int(os.environ.get("WORKERS", 6))) as pool:
        for room, sigma in CONDITIONS:
            where = f"{room:.0f}m_s{sigma:g}"
            if study == "timing":
                jobs = [dict(room=room, sigma=sigma, planner=p, seed=FIRST_SEED + k, threshold=PRIMARY) for k in range(TIMED) for p in PLANNERS]
                report(f"timing_{where}", batch(pool, f"timing_{where}", jobs, one, RUNS))
                continue
            for p in PLANNERS:
                jobs = [dict(room=room, sigma=sigma, planner=p, seed=FIRST_SEED + k, threshold=LAST, watch=WATCH) for k in range(EPISODES)]
                report(f"main_{p}_{where}", batch(pool, f"main_{p}_{where}", jobs, one, RUNS))
