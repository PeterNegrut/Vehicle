"""Build docs/progress/step2.html from results/*.json."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
load = lambda n: json.loads((ROOT / "results" / n).read_text())


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return m - h, m + h


def grid():
    labels = {(0.2, False): "20 cm, original", (0.1, True): "10 cm, corrected", (0.05, True): "5 cm, corrected"}
    out = {}
    for r in load("estimator.json"):
        key = (r["cell"], r["fractional_area"])
        if key in labels:
            n = r["declared"]; k = round((1 - r["correct"]) * n); lo, hi = wilson(k, n); claim = 1 - r["claimed"]
            out.setdefault(r["sigma"], []).append(dict(label=labels[key], n=n, wrong=100 * k / n, lo=100 * lo, hi=100 * hi, claim=100 * claim, bad=bool(lo > claim)))
    return [dict(sigma=s, rows=rows) for s, rows in out.items()]


def pilot():
    rng, out = np.random.default_rng(0), []
    ci = lambda d: [float(d.mean()), *map(float, np.quantile(d[rng.integers(len(d), size=(5000, len(d)))].mean(1), [.025, .975]))]
    for room in (10, 20, 30):
        data = load(f"pilot_room{room}.json")
        for sigma in (2.0, 4.0):
            r = {x["planner"]: x for x in data if x["sigma"] == sigma}
            cap = r["ig"]["cap"]
            A = {k: (np.array(x["success"], float), np.array(x["distance"])) for k, x in r.items()}
            g = A["greedyjit"]; pen = lambda a: np.where(a[0] > 0, a[1], cap)
            row = dict(room=room, sigma=int(sigma), greedy=100 * g[0].mean(), best=float(100 * np.maximum(g[0], A["ig"][0]).mean()))
            for k in ("ig_biased", "ig"):
                a = A[k]
                row[k] = dict(rate=float(100 * a[0].mean()), success=ci(100 * (a[0] - g[0])), actual=ci(a[1] - g[1]), penalized=ci(pen(a) - pen(g)))
            out.append(row)
            print(room, sigma, json.dumps({k: (v if not isinstance(v, float) else round(v, 1)) for k, v in row.items()}))
    return out


if __name__ == "__main__":
    data = dict(replays=load("replays.json"), grid=grid(), bias=[{**b, "room": int(b["room"])} for b in load("sampler.json")["bias"]], pilot=pilot())
    for g in data["grid"]:
        print(g["sigma"], [(r["label"], round(r["wrong"], 1), round(r["claim"], 1), r["bad"]) for r in g["rows"]])
    html = (ROOT / "viz" / "template_step2.html").read_text(encoding="utf-8").replace("/*DATA*/", json.dumps(data))
    (ROOT / "docs" / "progress" / "step2.html").write_text(html, encoding="utf-8")
