"""Analyze results/step4b as frozen in docs/STEP4B_PROTOCOL.md and build docs/progress/step4b.html."""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src"), str(ROOT / "viz")]
from runner import read
from stats import seed_bootstrap
from step4b import CONDITIONS, LAST, PLANNERS, PRIMARY, RUNS, TIMED, WATCH, lookup
from signal_seeker.spec import SUCCESS_RADIUS, Scenario

LEVELS = [*WATCH, LAST]
HYBRIDS = PLANNERS[4:]
NAMES = [*PLANNERS, "lookup"]


def at(episode, level, budget, limit):
    """What this run would have scored had it stopped at `level`."""
    c = next((c for c in episode["crossings"] if c["threshold"] == level), None)
    if c is None:
        return dict(ok=0, wrong=0, timeout=1, pen=100, travel=episode["travel"], readings=episode["readings"], reached=False)
    ok = c["error"] <= SUCCESS_RADIUS
    return dict(ok=100 * ok, wrong=100 * (not ok), timeout=0, pen=100 * c["travel"] / budget if ok else 100,
                travel=c["travel"], readings=c["readings"], reached=True)


def tables():
    """T[name][level][measure] is a [seed, condition] array. The lookup borrows its planner's columns."""
    raw = {}
    for p in PLANNERS:
        cols = []
        for room, sigma in CONDITIONS:
            d, sc = read(RUNS / f"main_{p}_{room:.0f}m_s{sigma:g}.json.gz"), Scenario(room=room, sigma=sigma)
            assert not d["versions"]["uncommitted_code"] and [e["seed"] for e in d["episodes"]] == list(range(9000, 9400))
            cols.append([{l: at(e, l, sc.travel_budget, sc.reading_budget) for l in LEVELS} for e in d["episodes"]])
        raw[p] = cols
    raw["lookup"] = [raw[lookup(*c)][i] for i, c in enumerate(CONDITIONS)]
    keys = ("ok", "wrong", "timeout", "pen", "travel", "readings", "reached")
    return {n: {l: {k: np.array([[e[l][k] * (100 if k == "timeout" else 1) for e in col] for col in cols], float).T for k in keys}
                for l in LEVELS} for n, cols in raw.items()}


def confirmation(T, n, a, b):
    """Extra cost from level a to b, over runs that reached a. Runs that never reach b count up to the end."""
    A, B = T[n][a], T[n][b]
    m = A["reached"] == 1
    q = lambda k: [float(v) for v in np.quantile((B[k] - A[k])[m], [.5, .9, .95])]
    return dict(readings=q("readings"), mean=float((B["readings"] - A["readings"])[m].mean()), travel=q("travel"),
                never=100 * float((B["reached"][m] == 0).mean()))


def timing(T):
    """Seconds per episode [seed, condition], checked against the main run's 99% crossings."""
    S, checked = {p: np.zeros((TIMED, len(CONDITIONS))) for p in PLANNERS}, 0
    for i, (room, sigma) in enumerate(CONDITIONS):
        for e in read(RUNS / f"timing_{room:.0f}m_s{sigma:g}.json.gz")["episodes"]:
            k, t = e["seed"] - 9000, T[e["planner"]][PRIMARY]
            S[e["planner"]][k, i] = sum(e["seconds"].values())
            assert e["readings"] == t["readings"][k, i] and (e["outcome"] == "success") == (t["ok"][k, i] == 100), (e["planner"], k)
            checked += 1
    S["lookup"] = np.array([S[lookup(*c)][:, i] for i, c in enumerate(CONDITIONS)]).T
    return S, checked


def verdict(d):
    s, p, r = d["success"], d["pen"], d["compute_ratio"]
    inside = lambda v, m: -m < v[1] and v[2] < m
    if s[1] > 2 and r <= 2: return "promoted: success"
    if inside(s, 2) and p[2] < -5 and r <= 2: return "promoted: travel"
    if inside(s, 2) and inside(p, 5) and r <= .8: return "promoted: computation"
    return "practically equivalent" if inside(s, 2) and inside(p, 5) else "not enough evidence" if s[2] > 2 or s[1] < -2 < s[2] else "not promoted"


def main():
    T = tables()
    S, checked = timing(T)
    P = {n: T[n][PRIMARY] for n in NAMES}
    diff = lambda a, b, k, level=.95, l=PRIMARY, cols=slice(None): seed_bootstrap((T[a][l][k] - T[b][l][k])[:, cols], level)
    out = dict(conditions=CONDITIONS, planners=NAMES, levels=LEVELS, lookup=[lookup(*c) for c in CONDITIONS], timing_checked=checked)
    out["table"] = {n: dict({k: seed_bootstrap(P[n][k]) for k in ("ok", "wrong", "timeout", "pen", "readings", "travel")},
                            by_condition={k: P[n][k].mean(0).round(2).tolist() for k in ("ok", "wrong", "timeout", "pen", "readings")},
                            seconds=dict(mean=float(S[n].mean()), median=float(np.median(S[n])), p95=float(np.quantile(S[n], .95)), by_condition=S[n].mean(0).round(4).tolist()))
                    for n in NAMES}
    lvl = 1 - .05 / 3
    out["promotion"] = {}
    for h in HYBRIDS:
        d = dict(success=diff(h, "lookup", "ok", lvl), pen=diff(h, "lookup", "pen", lvl), compute_ratio=float(S[h].mean() / S["lookup"].mean()))
        out["promotion"][h] = dict(d, verdict=verdict(d))
    pairs = [(n, "lookup") for n in PLANNERS] + [(n, "info_gain") for n in NAMES if n != "info_gain"] + [("info_gain_corner_approach", "info_gain_approach"), ("info_gain_recover", "info_gain_approach")]
    out["pairs"] = {f"{a}-{b}": dict(ok=diff(a, b, "ok"), wrong=diff(a, b, "wrong"), timeout=diff(a, b, "timeout"), pen=diff(a, b, "pen"), readings=diff(a, b, "readings"),
                                   by_condition=[diff(a, b, "ok", cols=slice(i, i + 1)) for i in range(len(CONDITIONS))]) for a, b in pairs}
    groups = {"σ ≤ 1": [0, 1, 2], "σ = 2": [3, 4, 5], "σ = 4": [6, 7], "σ = 8": [8, 9]}
    out["groups"] = {g: {n: dict(ok=float(P[n]["ok"][:, c].mean()), vs_lookup=diff(n, "lookup", "ok", cols=c)) for n in NAMES} for g, c in groups.items()}
    out["by_level"] = {n: [{k: float(T[n][l][k].mean()) for k in ("ok", "wrong", "timeout", "pen", "readings")} for l in LEVELS] for n in NAMES}
    out["level_gain"] = {n: {f"{a}-{b}": {k: seed_bootstrap(T[n][b][k] - T[n][a][k]) for k in ("ok", "wrong", "timeout", "pen")} for a, b in ((.9, .99), (.99, .999))} for n in NAMES}
    out["confirm"] = {n: {f"{a}-{b}": confirmation(T, n, a, b) for a, b in ((.9, .99), (.99, .999))} for n in NAMES}
    # Triggered recovery equals information gain until it triggers, so different routes mean it triggered.
    trig = np.array([[a["actions"] != b["actions"] for a, b in zip(*(read(RUNS / f"main_{p}_{r:.0f}m_s{s:g}.json.gz")["episodes"] for p in ("info_gain", "info_gain_recover")))] for r, s in CONDITIONS]).T
    a, b = P["info_gain"]["ok"][trig], P["info_gain_recover"]["ok"][trig]
    out["trigger"] = dict(rate=100 * float(trig.mean()), by_condition=(100 * trig.mean(0)).round(1).tolist(), n=int(trig.sum()), ig_ok=float(a.mean()), recover_ok=float(b.mean()),
                          rescued=int(((b > a)).sum()), lost=int((a > b).sum()))
    (ROOT / "results/step4b_summary.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    load = lambda f: json.loads((ROOT / "results" / f).read_text(encoding="utf-8"))
    page = (ROOT / "viz/template_step4b.html").read_text(encoding="utf-8")
    data = json.dumps(dict(out, races=load("races4b.json"), triggers=load("step4b_triggers.json")))
    (ROOT / "docs/progress/step4b.html").write_text(page.replace("/*DATA*/", data), encoding="utf-8")
    f = lambda v: f"{v[0]:+.2f} ({v[1]:+.2f} to {v[2]:+.2f})"
    for n in NAMES:
        t = out["table"][n]
        print(f"{n:26} ok {t['ok'][0]:.1f} wrong {t['wrong'][0]:.2f} to {t['timeout'][0]:.2f} pen {t['pen'][0]:.1f} read {t['readings'][0]:.0f} sec {t['seconds']['mean']:.3f} p95 {t['seconds']['p95']:.2f} {t['by_condition']['ok']}")
    for h, d in out["promotion"].items(): print(h, "vs lookup", f(d["success"]), "pen", f(d["pen"]), f"compute x{d['compute_ratio']:.2f}", d["verdict"])
    for k, d in out["pairs"].items(): print(k, "ok", f(d["ok"]), "pen", f(d["pen"]), "to", f(d["timeout"]))
    for g, d in out["groups"].items(): print(g, {n: (round(v["ok"], 1), f(v["vs_lookup"])) for n, v in d.items()})
    for n in NAMES: print(n, [(l, round(r["ok"], 1), round(r["wrong"], 2), round(r["timeout"], 1), round(r["pen"], 1)) for l, r in zip(LEVELS, out["by_level"][n])], {k: f(v["ok"]) for k, v in out["level_gain"][n].items()}, out["confirm"][n])
    print(out["trigger"], "timing episodes matching the main run:", checked)


if __name__ == "__main__":
    main()
