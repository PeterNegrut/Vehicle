"""Can we trust the belief? Writes results/estimator.json, sampler.json, timing.json.

grid     same readings, full budget, replayed on every grid (nothing stops early)
sampler  fast sampled information gain against the full calculation
timing   cost of each stage of one step
"""
import json, os, sys, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from signal_seeker.decision import best_estimate
from signal_seeker.estimator import GridBelief
from signal_seeker.information import information_gain, sample_cells
from signal_seeker.spec import ACTIONS, DECLARE_CONFIDENCE, SUCCESS_RADIUS, Scenario
from signal_seeker.world import World, random_route, stream

VARIANTS = [(0.2, False), (0.2, True), (0.1, False), (0.1, True), (0.05, True)]


def grid_episode(job):
    seed, sigma = job
    sc = Scenario(sigma=sigma, min_strength=None)  # world drawn exactly from the prior
    world, route = World.generate(sc, seed), random_route(sc, seed)
    readings = [world.read(q, i) for i, q in enumerate(route)]
    out = []
    for cell in sorted({c for c, _ in VARIANTS}, reverse=True):
        belief = GridBelief(sc.room, cell, sigma)
        exacts = [e for c, e in VARIANTS if c == cell]
        tracks = {e: [] for e in exacts}
        for q, z in zip(route, readings):
            belief.update(q, z)
            for e in exacts:
                est = best_estimate(belief, fractional_area=e)
                tracks[e].append((est.confidence, np.hypot(*(est.location - world.source)) <= SUCCESS_RADIUS))
        out += [((cell, e), t) for e, t in tracks.items()]
    return out


def grid(pool, n):
    edges = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99, 1.0001])
    rows = []
    for sigma in (0.5, 1.0, 2.0, 4.0):
        episodes = [dict(e) for e in pool.imap_unordered(grid_episode, [(s, sigma) for s in range(n)])]
        for key in VARIANTS:
            first, conf, right, bins = [], [], [], np.zeros((len(edges) - 1, 3))
            for ep in episodes:
                t = np.array(ep[key], float)
                b = np.digitize(t[:, 0], edges) - 1
                for j in range(3):
                    bins[:, j] += np.bincount(b, [np.ones(len(t)), t[:, 0], t[:, 1]][j], len(edges) - 1)
                k = np.flatnonzero(t[:, 0] >= DECLARE_CONFIDENCE)
                first.append(int(k[0]) + 1 if len(k) else None)
                if len(k):
                    conf.append(t[k[0], 0]); right.append(t[k[0], 1])
            rows.append(dict(sigma=sigma, cell=key[0], fractional_area=key[1], episodes=n, declared=len(conf),
                             claimed=float(np.mean(conf)), correct=float(np.mean(right)),
                             first_reading=first, bins=bins.tolist()))
            r = rows[-1]
            print(f"sigma {sigma} cell {key[0]:<5} fractional={key[1]!s:5} declared {r['declared']}/{n} claimed {r['claimed']:.3f} correct {r['correct']:.3f}", flush=True)
    return rows


COUNTS = (128, 256, 500, 1000, 2000)


def sampler_state(job):
    """Loss from choosing with samples, judged by the full calculation."""
    room, sigma, seed = job
    sc = Scenario(room=room, sigma=sigma)
    world, route, rng = World.generate(sc, seed), random_route(sc, seed), stream(seed, "sampler")
    belief, rows = GridBelief(room, 0.1, sigma), []
    stages = {3: "early", sc.reading_budget // 4: "middle", int(sc.reading_budget * 0.6): "late"}
    for i in range(max(stages)):
        belief.update(route[i], world.read(route[i], i))
        if i + 1 in stages:
            full = np.array([information_gain(belief, route[i] + a) for a in ACTIONS])
            conf = best_estimate(belief).confidence
            for count in COUNTS:
                for _ in range(4):
                    cells = sample_cells(belief, rng, count)
                    pick = int(np.argmax([information_gain(belief, route[i] + a, cells) for a in ACTIONS]))
                    rows.append(dict(room=room, sigma=sigma, stage=stages[i + 1], confidence=conf, count=count,
                                     best=float(full.max()), loss=float(full.max() - full[pick]),
                                     random_loss=float(full.max() - full.mean()), same=bool(pick == full.argmax())))
    return rows


def direction_bias(room, draws=400):
    """North minus east gain on a perfectly symmetric belief. Should be zero."""
    belief, here = GridBelief(room, 0.1, 4.0), np.full(2, room / 2)
    belief.update(here, 10.0)
    gain = lambda cells: [information_gain(belief, here + ACTIONS[i], cells) for i in (0, 2)]
    full = information_gain(belief, here + ACTIONS[0])
    even = np.minimum(np.searchsorted(np.cumsum(belief.weight), (np.arange(500) + .5) / 500), belief.weight.size - 1)
    e, n = gain(even)
    rng = np.random.default_rng(1)
    d = np.array([(lambda g: g[1] - g[0])(gain(sample_cells(belief, rng))) for _ in range(draws)]) / full
    return dict(room=room, full=full, old=float((n - e) / full), new_mean=float(d.mean()),
                new_se=float(d.std() / np.sqrt(draws)), new_sd=float(d.std()), draws=d[:200].round(4).tolist())


def timing():
    rows = []
    for room in (10.0, 20.0, 30.0):
        for cell in (0.1, 0.05):
            belief, rng, here = GridBelief(room, cell, 2.0), np.random.default_rng(0), np.full(2, room / 2)
            t = {k: [] for k in ("update", "declare_fft", "declare_direct", "sample", "score")}
            for _ in range(25):
                marks = [time.perf_counter()]
                belief.update(here, 12.0); marks.append(time.perf_counter())
                best_estimate(belief); marks.append(time.perf_counter())
                best_estimate(belief, method="direct"); marks.append(time.perf_counter())
                cells = sample_cells(belief, rng); marks.append(time.perf_counter())
                for a in ACTIONS:
                    information_gain(belief, here + a, cells)
                marks.append(time.perf_counter())
                for k, dt in zip(t, np.diff(marks)):
                    t[k].append(1000 * dt)
            rows.append(dict(room=room, cell=cell, **{k: [float(np.median(v)), float(np.quantile(v, .95))] for k, v in t.items()}))
            print(room, cell, {k: round(float(np.median(v)), 2) for k, v in t.items()}, flush=True)
    return rows


if __name__ == "__main__":
    what = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    save = lambda name, data: (ROOT / "results" / name).write_text(json.dumps(data))
    if what == "timing":
        save("timing.json", timing())
    else:
        with Pool(int(os.environ.get("WORKERS", 12))) as pool:
            if what == "grid":
                save("estimator.json", grid(pool, n))
            elif what == "sampler":
                jobs = [(r, s, 900 + k) for k in range(n) for r in (10., 20., 30.) for s in (.5, 1., 2., 4., 8.)]
                rows = sum(pool.imap_unordered(sampler_state, jobs), [])
                bias = pool.map(direction_bias, (10., 20., 30.))
                save("sampler.json", dict(bias=bias, states=rows))
                for b in bias:
                    print({k: v for k, v in b.items() if k != "draws"})
                for c in COUNTS:
                    r = [x for x in rows if x["count"] == c]
                    rel = np.array([x["loss"] / max(x["best"], 1e-12) for x in r]); ab = np.array([x["loss"] for x in r])
                    print(c, "same %.2f  pooled loss %.4f  rel p95 %.3f p99 %.3f  abs p99 %.4f nats  random-move loss %.3f" % (
                        np.mean([x["same"] for x in r]), ab.sum() / sum(x["best"] for x in r), *np.quantile(rel, [.95, .99]),
                        np.quantile(ab, .99), sum(x["random_loss"] for x in r) / sum(x["best"] for x in r)))
