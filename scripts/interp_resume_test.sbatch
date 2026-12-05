#!/bin/bash
# Usage: sbatch scripts/interp_resume_test.sbatch <config> <seconds before the first run is killed>
# Runs run_patch on a config, kills it after the given time, then runs it again: the second run should print
# "resuming at trial k" for the cell the first was killed in (per-trial checkpoints).
#SBATCH --job-name=interp_resume
#SBATCH --partition=short
#SBATCH --account=zgroup
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=ins037,ins047,ins058,ins081,ins082,ins091,ins092
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -uo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"    # submit (or run) from the repo root
cd "$REPO_DIR"
source scripts/env.sh
timeout --signal=KILL "$2" python -m interp.phase2_3.run_patch "$1"
echo "=== first run ended (exit $?); restarting ==="
python -m interp.phase2_3.run_patch "$1"
