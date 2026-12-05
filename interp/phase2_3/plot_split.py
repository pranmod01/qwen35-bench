#!/usr/bin/env python
"""The plot_by_n and plot_patch figures split into one folder per task and, inside it, one per list-size band.

  python -m interp.phase2_3.plot_split results/interp/phase3_brady_4b [--out plots/interp/phase3_brady_4b]

Writes
  <out>/<task>/by_n*.png, by_n_layers*.png             that task's curves against list size (recovery and flip)
  <out>/<task>/<band>/surfaces*.png, layers*.png       plot_patch's per-size panels for the sizes in the band
                                                       (recovery, flip and ld)
The full grids, with every task and size in one figure, stay where plot_by_n and plot_patch write them.
Bands: small = n <= 25 (before decay), mid = 100-500, large = n >= 1000 (the decay zone).
"""
import argparse
from pathlib import Path

from interp.phase2_3 import plot_by_n, plot_patch

BANDS = [("small", lambda n: n <= 25), ("mid", lambda n: 25 < n < 1000), ("large", lambda n: n >= 1000)]


def patch_views(cells, out, metric):
    """plot_patch.main's views for these cells, at one metric."""
    surfaces = set(next(iter(cells.values()))["config"]["surfaces"])
    if {s for s, _ in plot_patch.SURFACES} <= surfaces:
        plot_patch.plot_surfaces(cells, out, metric=metric)
    for d in plot_patch.DIRECTION_STYLE:
        if not any(d in c["metrics"]["recovery"] for c in cells.values()):
            continue
        if surfaces & {"KV_by_layer", "M_by_layer"}:
            plot_patch.plot_layers(cells, out, direction=d, metric=metric)
        if "residual_at_probe" in surfaces and metric == "recovery":
            plot_patch.plot_layer_trials(cells, out, direction=d)
        if "residual_at_study_span" in surfaces:
            plot_patch.plot_study_span(cells, out, direction=d, metric=metric)
            plot_patch.plot_study_span(cells, out, direction=d, metric=metric, split=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.out or f"plots/interp/{Path(args.run_dir).name}")
    cells = plot_patch.load(args.run_dir)
    if not cells:
        raise SystemExit(f"no finished cells under {args.run_dir}")
    for task in sorted({t for t, _ in cells}):
        task_cells = {k: v for k, v in cells.items() if k[0] == task}
        out = root / task
        out.mkdir(parents=True, exist_ok=True)
        for metric in ("recovery", "flip"):
            plot_by_n.plot_by_n(task_cells, out, metric)
            plot_by_n.plot_layers_by_n(task_cells, out, metric)
        for band, keep in BANDS:
            band_cells = {k: v for k, v in task_cells.items() if keep(k[1])}
            if not band_cells:
                continue
            (out / band).mkdir(exist_ok=True)
            for metric in ("recovery", "flip", "ld"):
                patch_views(band_cells, out / band, metric)
            print(f"{task}/{band}: n = {', '.join(str(n) for _, n in sorted(band_cells))}")
    print(f"wrote {root}/<task>/ and {root}/<task>/<band>/")


if __name__ == "__main__":
    main()
