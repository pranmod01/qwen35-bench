#!/bin/bash
# Usage: sbatch scripts/interp.sbatch interp.phase0.test_harness [args]   (runs `python -m <module> [args]` in the bench env)
#SBATCH --job-name=interp
#SBATCH --partition=short
#SBATCH --account=zgroup
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=ins037,ins047,ins058,ins081,ins082,ins091,ins092
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -euo pipefail

MODULE="${1:?usage: sbatch scripts/interp.sbatch <python.module> [args]}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"    # submit (or run) from the repo root


cd "$REPO_DIR"
source scripts/env.sh
python -m "$MODULE" "${@:2}"
