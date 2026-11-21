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
REPO_DIR="/insomnia001/home/pm3361/qwen35-bench"
ZROOT="/insomnia001/depts/zgroup/zgroup_burg/zgroup/users/pm3361"
export HF_HOME="$ZROOT/hf_cache" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TRITON_CACHE_DIR="$ZROOT/triton_cache"
cd "$REPO_DIR"
source "$ZROOT/envs/qwen35/bin/activate"
timeout --signal=KILL "$2" python -m interp.phase2_3.run_patch "$1"
echo "=== first run ended (exit $?); restarting ==="
python -m interp.phase2_3.run_patch "$1"
