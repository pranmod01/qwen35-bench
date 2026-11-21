"""Copy the RunPod 27B associative-inference sweep into results/assoc_inf_final as its seed-0 Brady cells.

Usage (repo root): python scripts/import_runpod_assoc.py [--src results/runpod_import/assoc_ladder_27b] [--dry-run]

The source is the `aneesh-runpod-results` branch's results/assoc_ladder_27b, extracted with
    git archive origin/aneesh-runpod-results results/assoc_ladder_27b | tar -x -C results/runpod_import --strip-components=1
Those cells ran through runpod/run_bench_ext.py with `counterbalance_sides`, which draws the same sides as this
repo's `balanced_sides` condition key (bench/test_assoc_inf.py replays them trial for trial). Each file gets that
key added to run.condition, is renamed to match configs/assoc_inf_final_brady.yaml, and records the import under
`imported`. Everything else is left as written, including the RunPod config and provenance. Two differences from
cells run here: free text was generated only on the first 5 trials of each cell (`free_text_trials: 5`; later
trials have free_response None), and per-trial prompt_tokens / score_seconds are present. Existing files in the
destination are never overwritten.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.config import Run  # noqa: E402

DEST = Path("results/assoc_inf_final/associative_inference")
SOURCE_BRANCH = "origin/aneesh-runpod-results:results/assoc_ladder_27b"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="results/runpod_import/assoc_ladder_27b")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    copied = kept = 0
    for path in sorted(Path(args.src).glob("associative_inference/*.json")):
        result = json.loads(path.read_text())
        if not result["run"]["model"].get("counterbalance_sides"):
            raise ValueError(f"{path.name} was not run with counterbalance_sides; it is not a balanced_sides cell")
        if result.get("error") or result.get("skipped"):
            raise ValueError(f"{path.name} holds an error or skip; not importing it")
        run = result["run"]
        run["condition"] = {**run["condition"], "balanced_sides": True}
        name = Run(model=run["model"], task=run["task"], condition=run["condition"], seed=run["seed"]).result_name
        out = DEST / name
        if out.exists():
            kept += 1
            continue
        result["imported"] = {"from": f"{SOURCE_BRANCH}/associative_inference/{path.name}",
                              "via": "scripts/import_runpod_assoc.py",
                              "note": "RunPod counterbalance_sides == balanced_sides; free text on trials 0-4 only"}
        if not args.dry_run:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=2))
        copied += 1
    print(f"{'would copy' if args.dry_run else 'copied'} {copied}, kept {kept} already in {DEST}")


if __name__ == "__main__":
    main()
