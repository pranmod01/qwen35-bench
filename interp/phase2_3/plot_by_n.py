#!/usr/bin/env python
"""Patching results against list size (the Phase 3 view, INTERP_PLAN.md section 7: recovery by surface x task x n).

  python -m interp.phase2_3.plot_by_n results/interp/phase3_brady_4b [--out plots/interp/phase3_brady_4b] [--metric recovery|flip]

Rows are tasks, the x-axis is the study-list size (log scale). Two figures:
  by_n.png         accuracy of the clean and corrupted runs on the patching trials; their mean logit differences
                   (the gap every patch moves between); recovery from swapping whole cache surfaces, both directions
  by_n_layers.png  recovery by layer x list size for K/V (full-attention layers), M (DeltaNet layers) and the residual
                   at the probe, clean -> corrupted
plot_patch.py draws the same cells one panel per list size; this puts the list sizes on one axis. The metrics are
plot_patch's: recovery averaged over trials as stored by run_patch, or with --metric flip the fraction of trials
whose answer the patch flipped. Recovery is a per-trial ratio, so where the clean-corrupted gap is small (the decay
zone) single trials can push it far from [0, 1]; the logit-difference column is there to read it against.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from interp.phase2_3.plot_patch import DIRECTION_STYLE, METRICS, REF_STYLE, TASK_LABELS, load, style

# Validated with the dataviz palette script (light surface): CVD and normal-vision separation pass. Markers repeat
# the identity so it is not colour alone.
SURFACE_SERIES = [("all_KV", "all K/V", "#2a78d6", "o"), ("all_M", "all M (DeltaNet)", "#1b9e77", "s"),
                  ("all_conv", "all conv", "#7b5ea7", "^")]
CEILING = ("all", "all (ceiling)", "#555555")
DIRECTION_LINE = {"clean_to_corrupt": "-", "corrupt_to_clean": "--"}
LAYER_VIEWS = [("KV_by_layer", "K/V by full-attention layer"), ("M_by_layer", "M by DeltaNet layer"),
               ("residual_at_probe", "residual at the probe, by layer")]


def chance(task, n):
    return 1.0 / n if task == "paired_associates" else 0.5


def by_task(cells):
    tasks = [t for t in TASK_LABELS if any(k[0] == t for k in cells)]
    return tasks, {t: sorted(k[1] for k in cells if k[0] == t) for t in tasks}


def run_label(cells):
    r = next(iter(cells.values()))
    trials = sorted({c["metrics"]["n_trials"] for c in cells.values()})
    return f"{r['run']['model']['name']} on {r['run']['condition']['dataset']} ({'/'.join(map(str, trials))} trials per cell)"


def log_x(ax, ns):
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns], fontsize=7, rotation=45)
    ax.minorticks_off()
    ax.set_xlabel("list size n", fontsize=8)


def plot_by_n(cells, out, metric):
    key, ylabel, word, suffix = METRICS[metric]
    tasks, sizes = by_task(cells)
    fig, axes = plt.subplots(len(tasks), 3, figsize=(15, 3.2 * len(tasks) + 0.8), squeeze=False)
    for i, task in enumerate(tasks):
        ns = sizes[task]
        ms = [cells[(task, n)]["metrics"] for n in ns]
        label = TASK_LABELS[task]

        ax = axes[i][0]
        ax.plot(ns, [m["frac_clean_correct"] for m in ms], marker="o", color=REF_STYLE["mean_ld_clean"][0], linewidth=2, label="clean run")
        ax.plot(ns, [m["frac_corrupt_correct"] for m in ms], marker="s", color=REF_STYLE["mean_ld_corrupt"][0], linewidth=2, label="corrupted run")
        ax.plot(ns, [chance(task, n) for n in ns], color="#999999", linewidth=1, linestyle=":", label="chance")
        ax.set_ylim(-0.02, 1.05)
        ax.set_ylabel("accuracy", fontsize=8)
        ax.set_title(f"{label}: accuracy on the patching trials", fontsize=9)

        ax = axes[i][1]
        ax.plot(ns, [m["mean_ld_clean"] for m in ms], marker="o", color=REF_STYLE["mean_ld_clean"][0], linewidth=2, label="clean run")
        ax.plot(ns, [m["mean_ld_corrupt"] for m in ms], marker="s", color=REF_STYLE["mean_ld_corrupt"][0], linewidth=2, label="corrupted run")
        ax.axhline(0, color="#888888", linewidth=0.8)
        ax.set_ylabel("logit difference\n(clean answer − corrupted)", fontsize=8)
        ax.set_title(f"{label}: unpatched logit difference", fontsize=9)

        ax = axes[i][2]
        for d, ls in DIRECTION_LINE.items():
            if d not in ms[0][key]:
                continue
            for s, name, color, marker in SURFACE_SERIES:
                ax.plot(ns, [m[key][d][s]["all"] for m in ms], color=color, marker=marker, markersize=5, linewidth=2,
                        linestyle=ls, label=f"{name}, {DIRECTION_STYLE[d][1]}")
            ax.plot(ns, [m[key][d][CEILING[0]]["all"] for m in ms], color=CEILING[2], linewidth=1, linestyle=ls,
                    label=f"{CEILING[1]}, {DIRECTION_STYLE[d][1]}")
        ax.axhline(0, color="#888888", linewidth=0.8)
        ax.set_ylim(-0.25, 1.25)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(f"{label}: {word.lower()} from whole-surface swaps", fontsize=9)
        for ax in axes[i]:
            log_x(ax, ns)
            style(ax)
    # The first two columns share one legend, the third its own.
    h0, l0 = axes[0][0].get_legend_handles_labels()
    h2, l2 = axes[0][2].get_legend_handles_labels()
    fig.legend(h0, l0, loc="lower left", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.03, 0.0))
    fig.legend(h2, l2, loc="lower right", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.99, 0.0))
    fig.suptitle(f"Patching against list size, {run_label(cells)}", fontsize=10)
    fig.tight_layout(rect=(0, 0.12, 1, 0.97))
    fig.savefig(out / f"by_n{suffix}.png", dpi=160)
    plt.close(fig)


def plot_layers_by_n(cells, out, metric, direction="clean_to_corrupt"):
    key, ylabel, word, suffix = METRICS[metric]
    tasks, sizes = by_task(cells)
    # K/V has 8 layers, M 24 and the residual 32, so the K/V column is drawn narrower.
    fig, axes = plt.subplots(len(tasks), 3, figsize=(16, 3.8 * len(tasks)), squeeze=False, layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.25, 1.25]})
    # Single-hue sequential scale, clipped to [0, 1]: recovery outside it (negative, or a small gap overshooting) is
    # shown at the end colours; the by_n.png lines carry the exact values.
    cmap = plt.get_cmap("Blues")
    im = None
    for i, task in enumerate(tasks):
        ns = sizes[task]
        for j, (surface, title) in enumerate(LAYER_VIEWS):
            ax = axes[i][j]
            units = list(cells[(task, ns[0])]["metrics"][key][direction][surface])
            grid = np.array([[cells[(task, n)]["metrics"][key][direction][surface][u] for n in ns] for u in units], dtype=float)
            im = ax.imshow(grid, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks(range(len(ns)))
            ax.set_xticklabels([str(n) for n in ns], fontsize=7, rotation=45)
            ax.set_xlabel("list size n", fontsize=8)
            step = 1 if len(units) <= 8 else 2
            ax.set_yticks(range(0, len(units), step))
            ax.set_yticklabels(units[::step], fontsize=6)
            if len(units) <= 8:   # the 8 K/V layers are few enough to print; DeltaNet and residual are not
                for (y, x), v in np.ndenumerate(grid):
                    ax.text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if v > 0.6 else "#333333")
            ax.set_title(f"{TASK_LABELS[task]}: {title}", fontsize=9)
    cbar = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01)
    cbar.set_label(f"{ylabel} (clipped to 0–1)", fontsize=8)
    fig.suptitle(f"{word} by layer against list size, {DIRECTION_STYLE[direction][1]}, {run_label(cells)}", fontsize=10)
    fig.savefig(out / f"by_n_layers{suffix}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--metric", choices=["recovery", "flip"], default="recovery")
    args = ap.parse_args()
    out = Path(args.out or f"plots/interp/{Path(args.run_dir).name}")
    out.mkdir(parents=True, exist_ok=True)
    cells = load(args.run_dir)
    if not cells:
        raise SystemExit(f"no finished cells under {args.run_dir}")
    plot_by_n(cells, out, args.metric)
    plot_layers_by_n(cells, out, args.metric)
    print(f"wrote {out}/by_n{METRICS[args.metric][3]}.png and by_n_layers{METRICS[args.metric][3]}.png from {len(cells)} cells")


if __name__ == "__main__":
    main()
