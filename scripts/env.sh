# Machine-specific setup, sourced by every launcher (scripts/*.sbatch, scripts/run_local.sh) from the repo root.
# The only machine-dependent value is ZROOT, the storage root holding the venv, the Hugging Face cache, the Triton
# cache and datasets/wikitext103 (tokens/corpus.py). Export ZROOT to run anywhere else; the default is the insomnia
# group storage. VENV and HF_HOME can be overridden separately if they live outside ZROOT.
export ZROOT="${ZROOT:-/insomnia001/depts/zgroup/zgroup_burg/zgroup/users/pm3361}"
export HF_HOME="${HF_HOME:-$ZROOT/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"      # models are pre-downloaded; set 0 to let a run download
export PYTHONUNBUFFERED=1
# Triton's kernel cache defaults to ~/.triton; a full home quota killed a run mid-way (2026-10-09).
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ZROOT/triton_cache}"
source "${VENV:-$ZROOT/envs/qwen35}/bin/activate"
