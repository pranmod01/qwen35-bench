"""Compare trial 0 of two patching runs cell by cell: the largest absolute LD difference over every shared unit.

    python -m interp.phase0.compare_cells results/interp/regress_4b results/interp/phase2_brady_4b
"""
import json
import sys
from pathlib import Path


def cells(run_dir):
    out = {}
    for p in Path(run_dir).glob("*/*.json"):
        r = json.loads(p.read_text())
        if not r.get("error"):
            out[(r["run"]["task"], r["run"]["condition"]["n_images"])] = r["trials"][0]
    return out


def main():
    a, b = cells(sys.argv[1]), cells(sys.argv[2])
    worst = 0.0
    for key in sorted(set(a) & set(b)):
        ta, tb = a[key], b[key]
        diffs = [abs(ta["ld_clean"] - tb["ld_clean"]), abs(ta["ld_corrupt"] - tb["ld_corrupt"])]
        for d in ta["patched"]:
            for s in ta["patched"][d]:
                for u, x in ta["patched"][d][s].items():
                    y = tb["patched"].get(d, {}).get(s, {}).get(u)
                    if y is not None:
                        diffs.append(abs(x - y))
        print(f"{key}: {len(diffs)} values, max |diff| {max(diffs):.4f}")
        worst = max(worst, max(diffs))
    print(f"worst {worst:.4f}")
    sys.exit(0 if worst < 0.05 else 1)


if __name__ == "__main__":
    main()
