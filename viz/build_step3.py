"""Analyze results/runs and build docs/progress/step3.html."""
import gzip, json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(0)
MARGIN = 2.0  # points of success that matter
ROOMS, SIGMAS = (10, 20, 30), (0.5, 1, 2, 4, 8)
CHECKS = [(10, .5), (10, 1), (20, 2), (20, 4), (30, 2), (30, 4), (30, 8)]


def load(name):
    eps = json.loads(gzip.decompress((ROOT / "results/runs" / f"{name}.json.gz").read_bytes()))["episodes"]
    get = lambda k: np.array([e[k] for e in eps], float)
    out = np.array([e["outcome"] for e in eps])
    plan = np.array([e["seconds"]["plan"] for e in eps]); total = np.array([sum(e["seconds"].values()) for e in eps])
    return dict(ok=(out == "success") * 100.0, wrong=(out == "wrong_declaration") * 100.0, timeout=(out == "budget_exhausted") * 100.0,
                travel=get("travel"), readings=get("readings"), error=get("error"), confidence=get("confidence"),
                seconds=total, plan=plan, seed=get("seed"))


def ci(d):
    means = np.concatenate([d[RNG.integers(len(d), size=(1000, len(d)))].mean(1) for _ in range(5)])
    return [round(float(v), 2) for v in (d.mean(), *np.quantile(means, [.025, .975]))]


def verdict(success, distance, cap):
    """Success first, then penalized distance, using the margins in docs/SPEC.md."""
    m, lo, hi = success
    if lo > MARGIN: return "ig"
    if hi < -MARGIN: return "greedy"
    if lo > -MARGIN and hi < MARGIN:
        d = 0.05 * cap
        if distance[2] < -d: return "ig"
        if distance[1] > d: return "greedy"
        return "same" if distance[1] > -d and distance[2] < d else "unclear"
    return "lean_ig" if lo > 0 else "lean_greedy" if hi < 0 else "unclear"


def compare(a, b, cap):
    """b minus a."""
    pen = lambda x: np.where(x["ok"] > 0, x["travel"], cap)
    s, d = ci(b["ok"] - a["ok"]), ci(pen(b) - pen(a))
    return dict(success=s, penalized=d, travel=ci(b["travel"] - a["travel"]), verdict=verdict(s, d, cap))


def summary(x):
    dec = x["timeout"] == 0
    return {**{k: round(float(x[k].mean()), 2) for k in ("ok", "wrong", "timeout", "travel", "readings")},
            "claimed_wrong": round(100 * float(1 - x["confidence"][dec].mean()), 1), "actual_wrong": round(float(x["wrong"][dec].mean()), 1),
            "ms_step": round(1000 * float(x["seconds"].sum() / x["readings"].sum()), 2), "ms_plan": round(1000 * float(x["plan"].sum() / x["readings"].sum()), 2),
            "s_episode": round(float(x["seconds"].mean()), 3)}


def luck(room, sigma):
    g, i = (load(f"noise_{p}_{room}m_s{sigma:g}")["ok"].reshape(60, 12) / 100 for p in ("greedy", "info_gain"))
    picks = []
    for _ in range(400):  # choose a planner per world on half the repeats, score on the other half
        o = RNG.permutation(12); a, b = o[:6], o[6:]
        d = i[:, a].mean(1) - g[:, a].mean(1)
        picks.append(np.where(d > 0, i[:, b].mean(1), np.where(d < 0, g[:, b].mean(1), (g[:, b].mean(1) + i[:, b].mean(1)) / 2)).mean())
    d = i.mean(1) - g.mean(1)
    return dict(room=room, sigma=sigma, greedy=(12 * g.mean(1)).round().astype(int).tolist(), ig=(12 * i.mean(1)).round().astype(int).tolist(),
                greedy_mean=round(100 * g.mean(), 1), ig_mean=round(100 * i.mean(), 1), selector=round(100 * float(np.mean(picks)), 1),
                naive_best=round(100 * float(np.maximum(g, i).mean()), 1), favours_ig=int((d >= .25).sum()), favours_greedy=int((d <= -.25).sum()))


def migration():
    rows = []
    for room in ROOMS:
        for s in (2, 4):
            r = dict(room=room, sigma=s)
            for st in "BCDE":
                g, i = (load(f"migration_{st}_{p}_{room}m_s{s}") for p in ("greedy", "info_gain"))
                r[st] = ci(i["ok"] - g["ok"]); r[st + "_rates"] = [round(float(g["ok"].mean()), 1), round(float(i["ok"].mean()), 1)]
            rows.append(r)
    return rows


def analyze():
    grid, checks = [], []
    for room in ROOMS:
        for s in SIGMAS:
            g, i = (load(f"map_{p}_{room}m_s{s:g}") for p in ("greedy", "info_gain"))
            grid.append(dict(room=room, sigma=s, n=len(g["ok"]), greedy=summary(g), ig=summary(i), **compare(g, i, 4 * room)))
    for room, s in CHECKS:
        row = dict(room=room, sigma=s)
        for p, k in (("greedy", "greedy"), ("info_gain", "ig")):
            base, fine = load(f"map_{p}_{room}m_s{s:g}"), load(f"fine_{p}_{room}m_s{s:g}")
            row["fine_" + k] = ci(fine["ok"] - base["ok"]); row["fine_sum_" + k] = summary(fine)
        row["s2000"] = ci(load(f"s2000_info_gain_{room}m_s{s:g}")["ok"] - load(f"map_info_gain_{room}m_s{s:g}")["ok"])
        checks.append(row)
    return dict(map=grid, checks=checks, luck=[luck(20, 2), luck(30, 4)], migration=migration())


if __name__ == "__main__":
    a = analyze()
    (ROOT / "results/step3_summary.json").write_text(json.dumps(a, indent=1), encoding="utf-8")
    for r in a["map"]:
        print(r["room"], r["sigma"], r["verdict"], "succ", r["success"], "pen", r["penalized"], "| G", r["greedy"], "| I", r["ig"])
    for r in a["checks"]: print({k: v for k, v in r.items() if "sum" not in k}, r["fine_sum_ig"]["ms_step"], r["fine_sum_ig"]["claimed_wrong"], r["fine_sum_ig"]["actual_wrong"], r["fine_sum_greedy"]["claimed_wrong"], r["fine_sum_greedy"]["actual_wrong"])
    for r in a["luck"]: print({k: v for k, v in r.items() if not isinstance(v, list)})
    for r in a["migration"]: print(r)
    t = ROOT / "viz/template_step3.html"
    if t.exists():
        data = dict(a, duels=json.loads((ROOT / "results/duels.json").read_text()))
        (ROOT / "docs/progress/step3.html").write_text(t.read_text(encoding="utf-8").replace("/*DATA*/", json.dumps(data)), encoding="utf-8")
