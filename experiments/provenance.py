"""List saved results that came from uncommitted code. They must be rerun before formal reporting."""
import json

from runner import ROOT, read

if __name__ == "__main__":
    rows = []
    for path in sorted((ROOT / "results").glob("*/*.json.gz")):
        v = read(path)["versions"]
        if v["uncommitted_code"]:
            rows.append(dict(file=path.relative_to(ROOT / "results").as_posix(), commit=v["commit"][:7]))
    (ROOT / "results/needs_rerun.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(f"{len(rows)} files need a clean rerun:", *(r["file"] for r in rows), sep="\n  ")
