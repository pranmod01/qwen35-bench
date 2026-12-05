#!/bin/bash
# Launcher for machines without Slurm; the same entry points as bench.sbatch and interp.sbatch. Run from the repo root:
#
#   ZROOT=/path/to/storage CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/run_local.sh configs/<bench>.yaml [run_bench args]
#   ZROOT=/path/to/storage CUDA_VISIBLE_DEVICES=4,5     scripts/run_local.sh -m interp.phase2_3.run_patch <config>
#
# Output goes to logs/local_<timestamp>_<pid>.{out,err}. Use tmux or nohup for long runs; the runners skip finished
# cells, so a killed run is restarted with the same command.
set -euo pipefail
: "${1:?usage: scripts/run_local.sh <config.yaml> [args] | -m <python.module> [args]}"
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to the cards this run may use}"
source scripts/env.sh
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
mkdir -p logs
LOG="logs/local_$(date +%Y%m%d_%H%M%S)_$$"
echo "logging to $LOG.out / $LOG.err"
if [ "$1" = "-m" ]; then
  python -m "${@:2}" >"$LOG.out" 2>"$LOG.err"
else
  python run_bench.py "$@" >"$LOG.out" 2>"$LOG.err"
fi
