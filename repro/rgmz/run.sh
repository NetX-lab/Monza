#!/usr/bin/env bash
# Run inside a four-node allocation with two visible GPUs and 24 CPUs per node.
set -euo pipefail
ulimit -c 0
source_dir=$(cd "$(dirname "$0")/../.." && pwd)
arm=${1:?baseline, r, rm, rmz or rgmz}
steps=${2:-80}
seed=${3:-137}
case "$seed" in 137|138|139) ;; *) exit 2 ;; esac
case "$arm" in baseline|r|rm|rmz|rgmz) ;; *) exit 2 ;; esac
case "$steps" in 20|80) ;; *) exit 2 ;; esac
: "${MODEL:?Set MODEL to a read-only Qwen3-4B directory}"
: "${DATA:?Set DATA to the frozen 800/200 split directory}"
: "${RUN:?Set RUN to a new shared output path}"
: "${TMPDIR:?Set TMPDIR to a short absolute path}"
[[ "$RUN" = /* && "$TMPDIR" = /* && "$MODEL" = /* && "$DATA" = /* ]]
mkdir "$RUN"
mkdir -p "$TMPDIR" "$RUN/cache" "$RUN/imports"
ln -s "$source_dir" "$RUN/imports/RL_Framework"
export VLLM_RPC_BASE_PATH="$TMPDIR" MONZA_LITE_DATA="$DATA"
export PYTHONPATH="$RUN/imports:$source_dir"
export HF_HOME="$RUN/cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export EVAL_MAX_SAMPLES=200 EVAL_CONCURRENCY=24 EVAL_MAX_NEW_TOKENS=512 EVAL_ACCURACY_THRESHOLD=0.5
unset EVAL_METRICS_FILE EVAL_SAMPLES_FILE GSM8K_EVAL_TASKS RL_INITIAL_MODEL_VERSION RL_TRAIN_START_STEP
unset MONZA_NATIVE_METADATA_BATCH MONZA_GRADIENT_READY MONZA_LITE_SEEDED_RETRY PYTHONOPTIMIZE
cd "$source_dir"
command -v ninja
ninja --version
python -B repro/rgmz/check_env.py "$MODEL"
python - <<'PY'
import os, uuid, importlib.metadata
from RL_Framework.examples.native_lite import load_splits
assert len(os.fsencode(os.environ["VLLM_RPC_BASE_PATH"] + "/" + str(uuid.uuid4()))) <= 107
assert importlib.metadata.version("vllm") == "0.9.2+cu123"
assert list(map(len, load_splits())) == [800, 200]
PY
srun -N4 -n4 --ntasks-per-node=1 --gpus-per-task=2 --kill-on-bad-exit=1 python -B repro/rgmz/check_env.py "$MODEL" --node
args=(--source "$source_dir" --model "$MODEL" --tasks "$DATA/train.jsonl"
      --config "$source_dir/configs/native_lite.yaml" --lite-arm "$arm" --lite-steps "$steps" --lite-seed "$seed")
entry=scripts/run_r2e_qwen3_14b_16gpu.py
python -B "$entry" "${args[@]}" --run-dir "$RUN/plan" --plan-only
python - "$RUN/plan" "$arm" "$steps" "$MODEL" "$seed" <<'PY'
import sys, json, socket
from pathlib import Path
from RL_Framework.config import load_config
path,arm,steps,model,seed = sys.argv[1:]
p = json.loads((Path(path)/"placement.json").read_text())
cfg = load_config(str(Path(path)/"planned.yaml"))
assert cfg.model_path == str(Path(model).resolve()) and cfg.seed == int(seed)
assert cfg.total_steps == cfg.eval_interval == int(steps)
assert cfg.weight_sync_mode == "nccl" and cfg.sync_interval == cfg.ppo_epochs == 1
assert not cfg.save_interval and not cfg.megatron_optimizer_cpu_offload and not cfg.megatron_optimizer_offload_fraction
assert cfg.batch_size == 96 and cfg.n_samples == 4 and cfg.kl_coef == 0
assert cfg.megatron_grouped_forward_anchor == (arm != "baseline")
assert cfg.megatron_skip_zero_advantage_backward == (arm in ("rmz", "rgmz"))
planner = cfg.global_resource_planner
assert planner.tp4_waterlevel_enabled and planner.gradient_transport_backend == "nccl"
assert planner.tp4_borrow_threshold == planner.tp4_retain_threshold == 40
a,b,c,d = p["allocation_hosts"]
assert a.split(".")[0] == socket.gethostname().split(".")[0] and p["train_gpu_ids"] == {a:[0,1]}
assert p["training_world_size"] == 2 and p["n_total_gpus"] == 8 and p["rollout_gpus"] == 6
assert "native_lite" in str(p["core_commands"]) and set(p["rollout_controller_hosts"]) == {b,c,d}
assert [(r["instance_id"], r["host"], r["gpus"]) for r in p["rollout_instances"]] == [
    ("rollout-0",b,[0,1]), ("rollout-1",c,[0,1]), ("rollout-2",d,[0]), ("rollout-3",d,[1])]
PY
if [[ "${PLAN_ONLY:-0}" = 1 ]]; then exit 0; fi
python -B "$entry" "${args[@]}" --run-dir "$RUN/train"
python -B repro/rgmz/audit.py "$RUN/train" "$arm" "$steps" "$seed" --receipt "$RUN/receipt.json" | tee "$RUN/metrics.json"
