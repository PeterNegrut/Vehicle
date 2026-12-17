"""Replay every Step 4b episode where the recovery rule fired, and record what it did first."""
import json, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
from runner import read
from step4b import CONDITIONS, PRIMARY, RUNS
from signal_seeker.engine import run_episode
from signal_seeker.planners import make_planner
from signal_seeker.spec import STAY, Scenario


def trace(job):
    room, sigma, seed, ig_ok = job
    seen = []
    e = run_episode(Scenario(room=room, sigma=sigma), make_planner("info_gain_recover"), seed, threshold=PRIMARY,
                    observer=lambda s, d: seen.append((d.reason if d else "end", tuple(s.position))))
    k = next((i for i, (r, _) in enumerate(seen) if r not in ("explore", "no travel left", "end")), None)
    if k is None:
        return None
    return dict(room=room, sigma=sigma, seed=seed, step=k, first="approach" if seen[k][0] in ("approach", "random escape") else seen[k][0],
                ig_ok=ig_ok, ok=e.outcome == "success", outcome=e.outcome, readings=e.readings)


if __name__ == "__main__":
    jobs = []
    for r, s in CONDITIONS:
        a, b = (read(RUNS / f"main_{p}_{r:.0f}m_s{s:g}.json.gz")["episodes"] for p in ("info_gain", "info_gain_recover"))
        for x, y in zip(a, b):
            if x["actions"] != y["actions"]:
                jobs.append((r, s, x["seed"], any(c["threshold"] == PRIMARY and c["error"] <= .3 for c in x["crossings"])))
    with Pool(4) as pool:
        rows = [t for t in pool.map(trace, jobs, chunksize=2) if t]
    (ROOT / "results/step4b_triggers.json").write_text(json.dumps(rows, indent=0) + "\n", encoding="utf-8")
    print(len(jobs), "fired in the 99.9% run,", len(rows), "by 99%")
    for (f, i, o), n in sorted(Counter((t["first"], t["ig_ok"], t["ok"]) for t in rows).items()): print(f"{f:22} info gain {'ok ' if i else 'fail'} recovery {'ok ' if o else 'fail'} {n}")
    print([t for t in rows if t["ig_ok"] != t["ok"]])
