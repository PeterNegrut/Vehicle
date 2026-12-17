"""Run batches of episodes in parallel, safely resumable.

Each batch is tied to a fingerprint of the code that produced it. A saved batch is
reused only if the jobs and the fingerprint both match. Work is saved every 40
episodes, so an interruption loses little.
"""
import gzip, hashlib, inspect, json, os, platform, subprocess, sys
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from dataclasses import replace
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from signal_seeker import planners
from signal_seeker.engine import run_episode
from signal_seeker.planners import InformationGain, make_planner
from signal_seeker.spec import DECLARE_CONFIDENCE, Scenario
from signal_seeker.world import World

RUNS = ROOT / "results" / "runs"
CORE = ("spec", "world", "estimator", "decision", "information", "engine")
CHUNK = 40


def versions() -> dict:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return dict(commit=git("rev-parse", "HEAD"), uncommitted_code=bool(git("status", "--porcelain", "src", "experiments")),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)


def planner_source(name: str) -> str:
    """The code of one planner: its classes, what they wrap, shared helpers and settings."""
    parts, queue, seen = [inspect.getsource(f) for f in (planners.best_action, planners.head_for)], [make_planner(name)], set()
    while queue:
        p = queue.pop()
        if type(p) not in seen:
            seen.add(type(p)); parts.append(inspect.getsource(type(p)))
        settings = {k: v for k, v in vars(p).items() if not hasattr(v, "choose")}
        parts.append(json.dumps(settings, sort_keys=True, default=str))
        queue += [v for v in vars(p).values() if hasattr(v, "choose")]
    return "\n".join(parts)


def fingerprint(jobs: list, work) -> str:
    """Changes whenever the code or libraries behind these jobs change."""
    h = hashlib.sha256()
    for name in CORE:
        h.update((ROOT / "src/signal_seeker" / f"{name}.py").read_text(encoding="utf-8").encode())
    for name in sorted({j["planner"] for j in jobs}):
        h.update(planner_source(name).encode())
    h.update((inspect.getsource(work) + inspect.getsource(planner_for) + inspect.getsource(compact) + np.__version__ + scipy.__version__).encode())
    return h.hexdigest()[:16]


JOB_KEYS = {"room", "sigma", "planner", "seed", "cell", "samples", "planner_seed", "noise_seed", "threshold", "watch"}


def planner_for(job: dict):
    """The planner a job names. `samples` changes its information-gain part and is refused if it has none."""
    if unknown := set(job) - JOB_KEYS:
        raise ValueError(f"unknown job settings {sorted(unknown)}")
    planner = make_planner(job["planner"])
    if "samples" in job:
        part = next((p for p in (planner, getattr(planner, "explorer", None)) if isinstance(p, InformationGain)), None)
        if part is None:
            raise ValueError(f"{job['planner']} does not sample information gain, so `samples` means nothing for it")
        part.samples = job["samples"]
    return planner


def one(job: dict) -> dict:
    """Run one job: room, sigma, planner, seed, and optionally the rest of JOB_KEYS."""
    scenario, world = Scenario(room=job["room"], sigma=job["sigma"]), None
    if "noise_seed" in job:  # same room and start, fresh sensor noise
        fresh = World.generate(scenario, job["noise_seed"]).noise
        world = replace(World.generate(scenario, job["seed"]), noise=fresh)
    return compact(run_episode(scenario, planner_for(job), job["seed"], world=world, cell=job.get("cell"), planner_seed=job.get("planner_seed"),
                               threshold=job.get("threshold", DECLARE_CONFIDENCE), watch=tuple(job.get("watch", ()))))


def compact(e) -> dict:
    d = e.as_dict()
    d.pop("scenario")
    d["actions"] = "".join(map(str, d["actions"]))
    d["observations"] = [round(z, 4) for z in d["observations"]]
    tidy = lambda v: round(v, 5) if isinstance(v, float) else [round(x, 5) for x in v] if isinstance(v, tuple) else v
    return {k: tidy(v) for k, v in d.items()}


def read(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()))


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_bytes(gzip.compress(json.dumps(data).encode()))
    temp.replace(path)


def batch(pool, name: str, jobs: list, work=one, root: Path = RUNS) -> list:
    path, mark = root / f"{name}.json.gz", fingerprint(jobs, work)
    if path.exists():
        saved = read(path)
        if saved["jobs"] != jobs or saved.get("fingerprint") != mark:
            raise SystemExit(f"{path} came from different jobs or older code. Delete it to rerun, or use a new name.")
        return saved["episodes"]
    parts, episodes = root / ".partial" / f"{name}-{mark}", []
    for i in range(0, len(jobs), CHUNK):
        part = parts / f"{i:05d}.json.gz"
        done = read(part) if part.exists() else None
        if done is None or done["jobs"] != jobs[i : i + CHUNK]:
            done = dict(jobs=jobs[i : i + CHUNK], episodes=list(pool.imap(work, jobs[i : i + CHUNK], chunksize=1)))
            write(part, done)
        episodes += done["episodes"]
    if [(e["seed"], e["planner"]) for e in episodes] != [(j["seed"], j["planner"]) for j in jobs]:
        raise RuntimeError(f"{name}: saved episodes do not match the requested seeds and planners")
    write(path, dict(versions=versions(), fingerprint=mark, jobs=jobs, episodes=episodes))
    for part in parts.glob("*"):
        part.unlink()
    parts.rmdir()
    return episodes
