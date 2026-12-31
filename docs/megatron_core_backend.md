# Megatron-Core training backend

The `megatron_core` backend is the Qwen3-MoE training path used by the
R2E-Gym experiment. It replaces the former FSDP full-state export boundary
with two collective, bounded-memory operations:

1. `model.sharded_state_dict()` and
   `optimizer.sharded_state_dict(...)` are saved with Megatron-Core
   `torch_dist` distributed checkpointing.
2. Megatron Bridge collectively streams converted Hugging Face tensors.
   All ranks participate in TP/EP conversion. For disk sync, rank 0 writes the
   original safetensors shard layout. With `weight_sync_mode=nccl`, rank 0
   broadcasts each tensor directly from GPU memory to all vLLM workers; no
   rollout checkpoint or safetensors file is created.

MCore 0.14's non-Transformer-Engine `GroupedMLP` stores every local expert in
two expert-major tensors, `weight1` and `weight2`. Megatron Bridge 0.2 does not
map those names. `engine/megatron_core_moe_mapping.py` supplies an explicit
Qwen3 mapping which:

- selects only the experts owned by the local EP rank;
- slices gate/up/down projections directly for the local ETP rank;
- preserves GroupedMLP's expert-major in-memory layout;
- gathers one expert at a time across ETP and EP during HF export.

Conversion task coverage is strict. Initialization fails if any local or
placeholder task has `mapping=None`; an unmapped expert can no longer remain
randomly initialized behind a Bridge warning.

Each synchronized version contains:

```text
vN/
  megatron_dist/                  # restartable model + optimizer shards
  model-*.safetensors             # rollout-compatible streaming export
  model.safetensors.index.json
  megatron_checkpoint_manifest.json
  sync_progress/rank_*.json
```

## Runtime topology

The default four-node job uses eight training GPUs and eight rollout GPUs.
The training topology is `TP=2, PP=1, CP=1, DP=4, EP=4, ETP=2`. Expert
weights are split over EP and expert TP ranks; dense weights and optimizer
state use TP and Megatron distributed optimizer sharding.

The default attention implementation starts from the official MCore local
Qwen3-MoE layer spec and replaces only core attention with PyTorch 2.7 SDPA.
This selects CUDA Flash Attention for supported BF16 shapes and avoids the
quadratic attention-score allocation at a 32768-token model limit.
The local spec also supplies PyTorch RMSNorm modules carrying MCore's
`sequence_parallel` parameter metadata, including the decoder's final norm.
Transformer Engine remains available through
`megatron_use_transformer_engine=true`.

Multi-GPU preflights launch one Slurm task per node and let `torchrun` create
the four local workers. Do not assign `LOCAL_RANK=0` to every Slurm task:
that maps multiple ranks to the same CUDA device and can surface as an NCCL
`invalid device ordinal` error.

## Installation

The cluster login node does not need internet access. Put the pinned MCore,
Bridge, and small Python dependency packages in `vendor/megatron`, then run:

```bash
bash scripts/install_megatron_core.sh
```

The installer validates the Qwen3-MoE bridge, distributed checkpointing, and
the SDPA adapter before a Slurm job is submitted.

## Submission

```bash
sbatch scripts/submit_r2e_gym_cmlfq_megatron_core_qwen3_30b_a3b.slurm
```

The native distributed checkpoint is the source of truth for training
resume. The Hugging Face safetensors files are an interoperability artifact
used only to restart vLLM rollout workers at the configured sync interval.

## Skipping neutral policy gradients

For a dense Megatron-Core policy using decoupled GRPO with no KL penalty,
enable the optimization with the following configuration.

```yaml
megatron_skip_zero_advantage_backward: true
grpo_objective: decoupled
kl_coef: 0.0
```

The default is false. With fixed importance weights, zero advantage at
every active action makes each clipped policy term constant in the logits.
A zero scalar loss alone has no such implication. The check runs with the
existing finite-value checks. The forward, behavior and anchor validation,
loss statistics and global sample count are retained. The first microbatch
on each replica still backpropagates. Even a fully neutral update therefore
materializes gradients, runs finalization and advances the optimizer.

Use this only when the policy objective supplies all gradients and there
are no required per-backward side effects. The built-in guard restricts it
to the base engine on a single dense data replica with optional tensor
parallelism. It bypasses expert models, multi-token prediction, pipeline and
context parallelism, unknown providers and nonzero KL penalties. The
`skipped_zero_advantage_backwards` counter is local to each engine.

For a controlled two-GPU comparison, make the project importable as
`RL_Framework` and run the following from the project root.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 \
TMPDIR=/path/to/run torchrun --standalone --nproc-per-node=2 \
  scripts/bench_zero_advantage.py /path/to/Qwen3-4B
```

Run in a fresh worktree. The check uses
deterministic math SDPA and fixed synthetic sequences. After one warmup
update it compares four passes (off/on/on/off) at each of eight revisions.
Only the final control advances Adam. Each rank appends scalar diagnostics
to `zero-rank<RANK>.jsonl`. Gradients stay on device. This tests pre-update
equality under that backend. It does not measure independent optimizer
trajectories, production throughput or downstream accuracy.

## Direct NCCL rollout refresh

```yaml
train_backend: megatron_core
weight_sync_mode: nccl
rollout_weight_sync_mode: nccl
rollout_weight_sync_control_dir: /path/to/run/rollout_weight_sync
rollout_nccl_host: 10.0.0.10
rollout_nccl_port: 29620
rollout_nccl_chunk_mb: 256
rollout_nccl_rate_limit_gbps: 0.0
```

Both rollout instances enter `/reload_weights_nccl` concurrently. Metadata
uses `StatelessProcessGroup`, while tensors use an isolated
`PyNcclCommunicator`, so this path does not alter Megatron's training process
group. The trainer pauses rollout dispatch and sends bounded chunks outside
gradient collectives. Set a positive `rollout_nccl_rate_limit_gbps` when the
rollout and training jobs share an InfiniBand fabric.

The communicator is cached by transport identity inside the Megatron and vLLM
processes. Keep `rollout_nccl_port` stable across refreshes so later versions
reuse the initialized NCCL/TCPStore connection. A topology change or process
restart creates a new communicator automatically.

Monza defaults the independent communicator to `NCCL_CUMEM_ENABLE=0` to match
vLLM 0.9.x worker communicators. Do not configure different cuMem modes on the
Megatron sender and vLLM receivers; mixed CUMEM/IPC transports fail during
communicator initialization.

Wire volume is approximately `parameter_count * dtype_bytes` per rollout
worker and refresh. Same-node peers normally use NVLink/PCIe; cross-node peers
use InfiniBand. Two rollout instances increase fan-out traffic, but avoid all
model checkpoint I/O. The refresh log reports bytes and elapsed seconds for
effective-bandwidth and congestion monitoring.

## Native Hybrid tensor metadata

Set `MONZA_NATIVE_METADATA_BATCH=32` in the Core process to describe up to
32 consecutive tensors in a single CPU message. Values from 1 through 64 are
supported. The default is 1. A worker that omits the capability uses the
original framing. The installed weight header selects the same batch size for
the reverse gradient transfer on that lane.

This option is for materialized weight shards and gradient buffers. Tensor
order, device broadcasts, chunk size, producer and consumer stream fences,
and the final acknowledgement are unchanged. A larger batch can delay the
first send. Keep the default for lazy generators or buffers that are reused
between yields. Streaming exports to vLLM keep their existing framing.

To compare metadata overhead across two GPUs, run the following command
from the project root with the project importable as `RL_Framework`.

```bash
torchrun --standalone --nproc-per-node=2 scripts/bench_native_metadata.py
```

Use one process per host to measure an inter-node link. The benchmark
interleaves batch sizes 1, 8, 32 and 64 in both directions. It measures the
slower rank through CUDA synchronization and compares every received byte
outside the timed region. Exclude the warm-up records with `rep=-1` when
reporting latency. The synthetic dense profile requires memory for two
copies of a roughly 4 GB shard on the receiver, plus verification scratch.

## Verification

Run the focused CPU-friendly tests before submitting a cluster job:

```bash
pytest -q \
  tests/test_megatron_core_attention.py \
  tests/test_megatron_core_checkpointing.py \
  tests/test_megatron_core_config.py \
  tests/test_megatron_core_moe_mapping.py \
  tests/test_megatron_core_train_engine.py
```

The production launcher performs its NCCL all-gather health check before
starting training. Tune `NCCL_PREFLIGHT_ELEMENTS`,
`NCCL_PREFLIGHT_ITERATIONS`, and `NCCL_PREFLIGHT_WALLTIME` when validating a
new cluster or interconnect.
