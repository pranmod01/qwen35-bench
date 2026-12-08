#!/usr/bin/env python
"""Associative inference, final sweep: the cells run from this repo (results/assoc_inf_final, layout cue_turn).

Usage: python -m bench.plot_assoc [--runs results/assoc_inf_final] [--out plots/baseline]

  associative_inference_{Brady2008,things}.png   a row per pair type, a column per probe (direct A-B, direct B-C,
                                                 inference A-C), one line per model size, x = chains studied

Cells imported from the RunPod sweep (top-level `imported` key, written by scripts/import_runpod_assoc.py) are left
out: bench.plot_ported draws them into plots/ported. Seeds pool into one cell; cells still running show the seeds
finished so far, and the trials behind each point go to stdout.
"""
import argparse
from pathlib import Path

from bench.plot_ported import DATASET_LABELS, assoc_models_figure, load_cells


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=["results/assoc_inf_final"])
    parser.add_argument("--out", default="plots/baseline")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = [c for c in load_cells(args.runs, "associative_inference", split_imported=True) if c[1]["source"] == "local"]
    for dataset in sorted({c[1]["dataset"] for c in cells}):
        assoc_models_figure([c for c in cells if c[1]["dataset"] == dataset], out / f"associative_inference_{dataset}.png",
                            f"Associative inference ({DATASET_LABELS.get(dataset, dataset)}, cue in its own turn) by model size")


if __name__ == "__main__":
    main()
