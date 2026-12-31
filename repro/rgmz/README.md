# Reproduce streamed R2E-Lite on four two-GPU nodes

Use the R, M, Z and stacked G patches on the pinned Monza base, followed
by this example. A is independent. Keep all peers on exactly the same tree.
The original launcher and trainer remain the defaults without --lite-arm.

## Inputs

Use the existing Qwen3-4B archive and the frozen issue-generation split.
The loader validates both SHA-256 digests in examples/native_lite.py, 800 train
rows, 200 test rows and disjoint (repo_name, commit_hash) keys. The two
JSONL files train.jsonl and test.jsonl must also include prompt_id, prompt
and target_issue. The dataset and model are external prerequisites. This
workload scores generated issues with the repository validator and feedback
loop. It does not run a repository repair sandbox.

Use the project Megatron environment with torch 2.7.0+cu126, vLLM 0.9.2+cu123,
ninja and the native transport. Use a fresh Slurm allocation for each arm.
Request four hosts, one task and two GPUs per host, 24 CPUs and 192 GiB per
task, with visible ordinals 0,1. Use an offline environment with a shared
checkout, shared data and output, and a short unique temporary directory.
No updated weights may be saved. Use NCCL in the allocation and a new load
of the same initial model on the next run.

```bash
export MODEL=/shared/models/Qwen3-4B
export DATA=/shared/data/r2e-issue-frozen-800-200
export TMPDIR=/shared/t/$SLURM_JOB_ID
export RUN=/shared/results/lite-$SLURM_JOB_ID
bash repro/rgmz/run.sh rgmz 80 137
python -B repro/rgmz/audit.py "$RUN/train" rgmz 80 137
```

The results parent must exist and RUN must be new. Use PLAN_ONLY=1 to
check placement without launching training. Repeat with baseline and rmz
on fresh allocations. Use 20 steps for a short comparison or 80 for the
full run. The two lengths use different evaluation revisions.

| Arm | Same-revision anchor | Metadata batch | Skip neutral backward | Early send |
|---|---|---:|---|---|
| baseline | off | 1 | off | off |
| r | on | 1 | off | off |
| rm | on | 32 | off | off |
| rmz | on | 32 | on | off |
| rgmz | on | 32 | on | last grant on Hybrid only |

All five arms use the same one-step optimizer schedule, native waterlevel
and streamed claims, V0 publication, a matched training seed, and the same fresh-connection
fallback for seeded non-KV capture requests. No group order or last owner
is prescribed. Compare RMZ with RGMZ to vary only G. Baseline versus RGMZ
estimates the total configuration effect.

## Read the receipts

The checker verifies both TP lanes, 24 unique groups per step, 96 samples,
Hybrid receipts, publication, final-only evaluation and matching ready keys.
Count G routes even when none fire. Inspect g_steps, g_channels and m_records.
Training time spans rank-zero step_start to before_evaluation. Completed tokens
include speculative episodes finishing in that interval, including unused
ones. Use this denominator only for rollout service throughput. The early
Core count measures a host call returning before full collection. It is
not a device kernel interval. Require matching eval_set_sha256 for paired
comparisons. Report the number of rewards at least 0.5 separately from the
mean. A single seed cannot establish convergence. Compare retries, loan
counts and output lengths before interpreting any elapsed time difference.

## Rebuild and verify

Use the two original R2E-Gym Lite dev_100pr_v1 shards. prepare.py pins
the input bytes by SHA-256, projects the exact fields, orders by the
digest of the split seed (42) and identity, and checks both output files.
Run in an offline environment with the pinned pyarrow version.

```bash
python -B repro/rgmz/prepare.py "$PARQUET_DIR" --output "$DATA"
python -B repro/rgmz/check_env.py "$MODEL"
```

Omit --output for in-memory verification. requirements.lock lists the
installed distribution versions. environment.json also pins the Python,
torch build, CUDA runtime, driver, device type and initial model files.
Use the matching vendor wheels, including vLLM 0.9.2+cu123. The inventory
does not contain wheel archives or guarantee reproducible native builds.
The launcher checks this environment on the lead host and visible device
counts on all hosts. CI runs the receipt tests via scripts/test_cpu_ci.sh.

## Comparison fixed before the runs

Use baseline, rmz and rgmz with the same training seed (137, 138 or 139).
RMZ is the primary candidate. RGMZ is a separate experimental arm. For
each seed report training seconds, completed tokens/s, pass count and
reward. Report G as RGMZ versus RMZ. Compare only equal budgets, retain
failures and do not pool 20 with 80. This design fixes updates, not tokens.
Use receipt.json for paired issue rewards and per-update event summaries.
Preserve original logs privately. Receipt digests identify group lists,
they do not prove token equality or authenticate the original execution.

Predeclare the 80-step primary quality contrast as RMZ pass rate minus
0.95 times baseline pass rate, with a pass threshold of 0.5. Pair by issue
within each seed. Require a positive lower one-sided 95% Student t bound
on the mean paired seed contrast for at least three independent complete
seeds on this fixed set. Treat fewer seeds and all 20-step results as
exploratory. Report a paired issue-level interval separately, conditional
on the trained models. It cannot replace training replication. This small
study does not measure time to a quality target, or establish convergence.

## Component controls

Use baseline, r, rm and rmz in matched runs for the incremental contributions
of anchor reuse, metadata batching and neutral skipping. Use rgmz for G.
The driver checks the software stack and both GPUs on every node. The launcher
also hashes the shared model once. Keep the four node receipts with the run.
The new audit joins task ID, group and rollout index to each consumed group.
Completed throughput includes speculative work. The consumed and extra token
counts separate the two. Review7 logs support the historical completion metric
only. Read them with read_run(..., review7=True) for a labeled legacy check.

## Audit a new triplet

Keep RUN outside the checkout. The two training lanes and the offline
auditor must share the same source fingerprint. It covers the relative
names and contents of visible source, config and lock files listed in
report.py. This checks consistency, not authorship. Use the three receipt
paths from run.sh with the same seed and step count.

```bash
python -B repro/rgmz/report.py "$BASE/receipt.json" "$RMZ/receipt.json" "$RGMZ/receipt.json"
```

The standalone r and rm cells are diagnostic controls. Compare them with
pair() within the same stratum. Use historical=True only for archived
Review7 receipts. The default reader requires the new protocol stamp,
frozen issue IDs, consumed work and per-update group digests.
