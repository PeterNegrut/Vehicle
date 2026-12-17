"""Run batches of episodes in parallel. Finished batches are saved and skipped next time."""
import gzip, json, os, platform, subprocess, sys
from dataclasses import replace
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from signal_seeker.engine import run_episode
from signal_seeker.planners import Greedy, InformationGain
from signal_seeker.spec import Scenario
from signal_seeker.world import World

RUNS = ROOT / "results" / "runs"


def versions() -> dict:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return dict(commit=git("rev-parse", "HEAD"), uncommitted_code=bool(git("status", "--porcelain", "src", "experiments")),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)


def make_planner(name, samples=500, random_axis=True):
    return Greedy() if name == "greedy" else InformationGain(samples, random_axis)


def one(job: dict) -> dict:
    """Job: room, sigma, planner, seed and optional cell, samples, planner_seed, noise_seed."""
    scenario, world = Scenario(room=job["room"], sigma=job["sigma"]), None
    if "noise_seed" in job:  # same room and start, fresh sensor noise
        fresh = World.generate(scenario, job["noise_seed"]).noise
        world = replace(World.generate(scenario, job["seed"]), noise=fresh)
    e = run_episode(scenario, make_planner(job["planner"], job.get("samples", 500)),
                    job["seed"], world=world, cell=job.get("cell"), planner_seed=job.get("planner_seed"))
    return compact(e)


def compact(e) -> dict:
    """Everything needed to score or replay. Readings are regenerated from the seed."""
    d = e.as_dict()
    d.pop("observations"); d.pop("scenario")
    d["actions"] = "".join(map(str, d["actions"]))
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in d.items()}


def batch(pool, name: str, jobs: list, work=one) -> list:
    path = RUNS / f"{name}.json.gz"
    if path.exists():
        saved = json.loads(gzip.decompress(path.read_bytes()))
        if saved["jobs"] == jobs:
            return saved["episodes"]
        raise SystemExit(f"{path} holds a different experiment. Rename one of them.")
    episodes = list(pool.imap(work, jobs, chunksize=2))
    RUNS.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_bytes(gzip.compress(json.dumps(dict(versions=versions(), jobs=jobs, episodes=episodes)).encode()))
    temp.replace(path)
    return episodes
