"""Analyze results/step4 and build docs/progress/step4.html."""
import gzip, json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(0)
SEVEN = [(10, .5), (20, 1), (30, 1), (20, 4), (30, 4), (20, 8), (30, 8)]
PLANNERS = ["greedy", "greedy_parks", "greedy_nearest", "info_gain", "info_gain_no_stay", "info_gain_wait4", "info_gain_corner", "info_gain_approach",
            "thompson_hold5", "thompson_hold20", "sweep_2.5", "sweep_7.5_approach", "wander", "wander_approach"]
LEVELS = [.85, .9, .95, .975, .99]


def load(study, p, c):
    return json.loads(gzip.decompress((ROOT / f"results/step4/{study}_{p}_{c[0]}m_s{c[1]:g}.json.gz").read_bytes()))["episodes"]


def ok(eps): return np.array([e["outcome"] == "success" for e in eps]) * 100.0


def ci(rows):
    """Mean over conditions with a paired bootstrap inside each condition."""
    boot = np.mean([r[RNG.integers(len(r), size=(4000, len(r)))].mean(1) for r in rows], axis=0)
    return [round(float(v), 2) for v in (np.mean([r.mean() for r in rows]), *np.quantile(boot, [.025, .975]))]


def controls():
    E = {p: [load("controls", p, c) for c in SEVEN] for p in PLANNERS}
    S = {p: [ok(e) for e in E[p]] for p in PLANNERS}
    out = []
    for p in PLANNERS:
        flat = sum(E[p], [])
        share = lambda o: round(100 * np.mean([e["outcome"] == o for e in flat]), 2)
        sec = lambda i, k=None: float(np.mean([sum(e["seconds"].values()) if k is None else e["seconds"][k] for e in E[p][i]]))
        out.append(dict(planner=p, success=[round(float(s.mean()), 1) for s in S[p]], mean=ci(S[p]),
                        vs_ig=ci([a - b for a, b in zip(S[p], S["info_gain"])]), vs_greedy=ci([a - b for a, b in zip(S[p], S["greedy"])]),
                        cond_vs_ig=[ci([a - b]) for a, b in zip(S[p], S["info_gain"])],
                        wrong=share("wrong_declaration"), timeout=share("budget_exhausted"),
                        unused=round(100 * np.mean([e["outcome"] == "budget_exhausted" and e["travel"] < 4 * c[0] - 1 for c, es in zip(SEVEN, E[p]) for e in es]), 2),
                        travel=round(float(np.mean([e["travel"] for e in flat])), 1), readings=round(float(np.mean([e["readings"] for e in flat])), 1),
                        seconds30=round(sec(4), 3)))
    return out


def thresholds():
    out = []
    for p in ("greedy", "info_gain"):
        for c in SEVEN:
            eps, rows = load("threshold", p, c), []
            for t in LEVELS:
                x = [next((q for q in e["crossings"] if q["threshold"] == t), None) for e in eps]
                good = np.array([q is not None and q["error"] <= .3 for q in x]); wrong = np.array([q is not None and q["error"] > .3 for q in x])
                rows.append(dict(t=t, success=100 * float(good.mean()), wrong=100 * float(wrong.mean()), timeout=100 * float(1 - good.mean() - wrong.mean()),
                                 readings=float(np.mean([q["readings"] if q else e["readings"] for q, e in zip(x, eps)]))))
            out.append(dict(planner=p, room=c[0], sigma=c[1], rows=rows))
    return out


def gap_by_threshold():
    """Information gain minus greedy at each threshold, paired."""
    res = {}
    for t in LEVELS:
        res[t] = {}
        for label, conds in (("quiet", SEVEN[:3]), ("noisy", SEVEN[3:])):
            d = []
            for c in conds:
                g, i = ([next((q["error"] <= .3 for q in e["crossings"] if q["threshold"] == t), False) for e in load("threshold", p, c)] for p in ("greedy", "info_gain"))
                d.append(100.0 * (np.array(i, float) - np.array(g, float)))
            res[t][label] = ci(d)
    return res


if __name__ == "__main__":
    a = dict(conditions=SEVEN, controls=controls(), thresholds=thresholds(), gap=gap_by_threshold())
    (ROOT / "results/step4_summary.json").write_text(json.dumps(a, indent=1), encoding="utf-8")
    for r in sorted(a["controls"], key=lambda r: -r["mean"][0]):
        print(f"{r['planner']:20} {r['mean']} vsIG {r['vs_ig']} vsG {r['vs_greedy']} {r['success']} wrong {r['wrong']} to {r['timeout']} unused {r['unused']} trav {r['travel']} read {r['readings']} s30 {r['seconds30']}")
    for r in a["thresholds"]: print(r["planner"], r["room"], r["sigma"], [(q["t"], round(q["success"], 1), round(q["wrong"], 1), round(q["readings"])) for q in r["rows"]])
    print(a["gap"])
    t = ROOT / "viz/template_step4.html"
    if t.exists():
        data = dict(a, races=json.loads((ROOT / "results/races.json").read_text(encoding="utf-8")))
        (ROOT / "docs/progress/step4.html").write_text(t.read_text(encoding="utf-8").replace("/*DATA*/", json.dumps(data)), encoding="utf-8")
