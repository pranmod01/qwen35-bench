# qwen35-bench

Benchmark of the Qwen3.5 model family (0.8B, 2B, 4B, 9B, 27B, and layer-level variants) on episodic memory
tasks with image and token stimuli, plus activation-patching experiments on the same tasks.

## Setup

The only machine-specific value is `ZROOT`, a storage root that holds the Python env (`$ZROOT/envs/qwen35`),
the Hugging Face cache (`$ZROOT/hf_cache`), the Triton cache and `datasets/wikitext103`. Export it on every
machine; the default in `scripts/env.sh` is the insomnia group storage. `VENV` and `HF_HOME` can be overridden
separately.

```bash
export ZROOT=/path/to/storage
./setup_env.sh                                    # builds the env with uv (see the script for version pins)
source scripts/env.sh                             # activates it and sets the cache paths
HF_HUB_OFFLINE=0 hf download Qwen/Qwen3.5-0.8B    # env.sh sets HF_HUB_OFFLINE=1, so fetch models first
```

`setup_env.sh` rewrites `requirements.lock.txt` at the end. Diff it against git afterwards and keep the pinned
versions, so new result cells pool with old ones.

## Running

Everything about a run lives in one config; `configs/qwen35_<size>.yaml` are the full sweeps and
`configs/smoke.yaml` is a small end-to-end check. The full config is embedded in every result file.

```bash
python run_bench.py configs/smoke.yaml --dry-run        # list runs without loading a model

# with Slurm
sbatch scripts/bench.sbatch configs/qwen35_0.8b.yaml

# without Slurm, from the repo root (use tmux or nohup for long runs)
CUDA_VISIBLE_DEVICES=0,1 scripts/run_local.sh configs/qwen35_0.8b.yaml
```

`run_local.sh` writes to `logs/local_<timestamp>_<pid>.{out,err}`; Slurm jobs write to `logs/<jobid>.{out,err}`.

A run is one (model, task, condition, seed) and writes
`results/<run_name>/<task>/<model>__<condition>__seed<n>.json`, holding every trial's raw response, the
metrics, the config, and provenance (git commit, torch/transformers versions). Existing result files are
skipped, so a job can resume with the same command; pass `--overwrite` to redo them.

**The runners exit 0 on out-of-memory.** A failed cell is caught and written as a JSON with an `"error"` field,
and is redone on the next start. Judge a run by its result files and logs, not by the exit code.

Each model is loaded once and used for all its runs, because startup (imports plus weight loading) costs
2-3 minutes while a warm trial takes well under a second.

Prompts with thousands of images run the vision tower out of memory in one pass; the config key
`vision_images_per_pass` encodes them in chunks.

## Tasks

Registered in `bench/registry.py`: `afc_recognition`, `serial_order`, `paired_associates`,
`associative_inference`, `mst`, `color_memory` and `token_recall`. Continuous recognition and visual haystacks
are not ported (dropped 2026-10-05).

To add one, `bench/tasks/<name>.py` provides `NAME`, `expand_conditions(task_cfg)` and
`run(evaluator, condition, seed)`, and gets added to the registry.

Token-stimulus versions of the tasks are built by `tokens/` (WikiText-103 as the corpus) and configured under
`configs/tokens/`.

## Layer variants

A model entry can override the model's mix of linear and full attention layers:

```yaml
  - name: qwen3.5-0.8b-allfull
    model_id: Qwen/Qwen3.5-0.8B
    layer_variant:
      full_attention_interval: 1   # every layer full attention; 0 = all linear
      # or: layer_types: [linear_attention, full_attention, ...]  (one entry per layer)
```

Stock Qwen3.5-0.8B is 24 layers in a repeating 3 linear (Gated DeltaNet) + 1 full pattern.

**A converted layer has no matching weights in the checkpoint, so transformers initialises it randomly.**
An overridden model is therefore not a trained model, and benchmarking it measures a partly random network.
The override is only meaningful with training on top (for example finetuning a `-Base` checkpoint), so treat
it as the hook for that experiment, not as a result in itself. The runner prints a warning and records the
number of converted layers.

## Interpretability

`interp/` holds the activation-patching harness; sweeps are config-driven like the benchmark and resume the
same way.

```bash
python -m interp.phase2_3.run_patch configs/interp/<phase>/<config>.yaml [--dry-run] [--overwrite]

sbatch scripts/interp.sbatch interp.phase2_3.run_patch <config>                            # with Slurm
CUDA_VISIBLE_DEVICES=0,1 scripts/run_local.sh -m interp.phase2_3.run_patch <config>        # without
```

## Plots

Figures are drawn from result directories by the `bench.plot*` and `interp.phase2_3.plot_*` modules, for
example:

```bash
python -m bench.plot results/qwen35_0.8b results/qwen35_2b --out plots/baseline
```

`plots/baseline`, `plots/tokens` and `plots/thinking` hold this repo's own runs by condition, `plots/interp`
the patching figures, and `plots/ported` only the results imported from the RunPod runs.

## Provenance

`tasks/`, `src/stimuli.py`, `src/metrics.py`, and `evaluators/{base,qwen_evaluator}.py` were copied from
[csiyer/vision-memory](https://github.com/csiyer/vision-memory) (fork `pranmod01/vision-memory`, branch `vlm-test`, commit `a102f4e`).
They are maintained here independently; upstream changes are not tracked.

## Data

Tasks load stimuli from `memory_datasets/` relative to the working directory, so run from the repo root.
`memory_datasets` is a gitignored symlink to a folder on large storage (on insomnia,
`/insomnia001/depts/zgroup/zgroup_burg/zgroup/users/data/memory_datasets`). It holds:

- Brady2008 (Objects/Exemplar/State), Brady2013ColorObjects, MST, and the word pools: unzipped from
  `memory_datasets_brady.zip` and `memory_datasets_mst.zip` in the vision-memory repo.
- `THINGS`: the full THINGS object image set (1854 concepts, 26,107 images, 5.2 G) from the THINGSplus OSF
  project (jum2f). Licensed for research, non-commercial use only, with no redistribution, so never commit it.
- `ImageNet21k_w21_256`: the ImageNet stimuli, built by `scripts/build_imagenet_stimuli.py`.

The older `Brady2008*` folders directly under `users/data/` on insomnia are not compatible with the tasks:
Exemplar/State there use original filenames instead of the renamed `<item>1.jpg`/`<item>2.jpg` pairs the tasks
expect.

`results/` and `logs/` are gitignored too. Plots pool every result directory they are given, so copy `results/`
along when moving to another machine.
