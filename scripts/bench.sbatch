#!/bin/bash
# Usage: sbatch scripts/bench.sbatch configs/qwen35_0.8b.yaml [--overwrite]
#SBATCH --job-name=qwen35_bench
#SBATCH --partition=short
#SBATCH --account=zgroup
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -euo pipefail

CONFIG="${1:?usage: sbatch scripts/bench.sbatch <config.yaml>}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"    # submit (or run) from the repo root

cd "$REPO_DIR"
source scripts/env.sh
python run_bench.py "$CONFIG" "${@:2}"
