"""Build every clean/corrupted pair of a patching config, with no patching, and fail on any that cannot be built.

Pair building runs before any GPU work in a cell, but one bad trial loses the whole cell (Phase 3 PAM n=500 and
n=1637 did, 2026-11-17: no counterfactual word left in the benchmark pool). This finds those up front. For cells
already on disk it also checks that the rebuilt pairs match the stored ones (same slot and answer, and for PAM the
same counterfactual word), so a change to pairs.py cannot silently change finished cells.

    sbatch --job-name=interp_pairs --time=01:00:00 scripts/interp.sbatch interp.phase0.test_pairs configs/interp/phase3/brady_4b_paired_associates.yaml
"""
import argparse
import json
import sys
from collections import Counter

from bench.models import build_evaluator
from interp import pairs
from interp.phase2_3.run_patch import cell_path, expand_cells, load_config, pair_kwargs


def stored_trials(path):
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return None if d.get("error") else d["trials"]


def same(pair, stored):
    keys = ("slot", "answer", "counterfactual")
    a = {k: list(v) if isinstance(v, tuple) else v for k, v in
         {"slot": pair.slot, "answer": pair.answer, "counterfactual": pair.counterfactual}.items()}
    return all(a[k] == stored[k] for k in keys) and pair.meta.get("counterfactual_word") == stored["meta"].get("counterfactual_word")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    # Only the processor is used; the model is loaded because the evaluator owns _prepare_inputs.
    ev = build_evaluator(cfg["model"])
    failed = 0
    for cell in expand_cells(cfg):
        cond, task, seed = cell["condition"], cell["task"], cell["seed"]
        stored = stored_trials(cell_path(cfg, cell))
        errors, mismatched, pools = [], 0, Counter()
        for i in range(cond["n_trials"]):
            try:
                pair = pairs.make_pair(ev, task, cond["dataset"], cond["n_images"], seed=seed, trial=i, **pair_kwargs(cond))
            except Exception as e:
                errors.append(f"trial {i}: {e}")
                continue
            pools[pair.meta.get("counterfactual_pool", "-")] += 1
            if stored is not None and not same(pair, stored[i]):
                mismatched += 1
        ok = not errors and not mismatched
        failed += not ok
        print(f"[{'ok' if ok else 'FAIL'}] {task} n={cond['n_images']}: {len(errors)} unbuildable, "
              f"{mismatched if stored is not None else 'n/a'} differ from stored, counterfactual pools {dict(pools)}", flush=True)
        for e in errors:
            print(f"    {e}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
