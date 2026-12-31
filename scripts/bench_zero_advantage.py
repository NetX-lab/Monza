"""Run a fixed-token ABBA check with torchrun --standalone --nproc-per-node=2.

The only difference across blocks is whether a neutral microbatch can omit backward.
Compare the same revision four times on GPU. Commit only the last control.
"""
from unittest.mock import patch
import json
import math
import os
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist

from RL_Framework.config import load_config
from RL_Framework.engine.train_factory import create_train_engine
from RL_Framework.trainer.async_rl_trainer import AsyncRLTrainer


def compare_gradients(reference, values):
    # Compare before clipping. Only scalar errors and counts leave the device.
    error = torch.zeros(4, device="cuda", dtype=torch.float64)
    first = None
    for i, (expected, actual) in enumerate(zip(reference, values, strict=True)):
        assert expected.shape == actual.shape and expected.dtype == actual.dtype
        assert actual.is_cuda and actual.is_contiguous() and expected.is_contiguous()
        for a, b in zip(expected.view(-1).split(1048576), actual.view(-1).split(1048576), strict=True):
            delta = b.float() - a.float()
            error[0] += delta.square().sum(dtype=torch.float64)
            error[1] += a.float().square().sum(dtype=torch.float64)
            error[2] = torch.maximum(error[2], delta.abs().amax())
            error[3] += torch.count_nonzero(delta)
        if first is None and error[3].item():
            first = i
    d, scale, maximum, count = error.tolist()
    assert math.isfinite(d) and math.isfinite(scale)
    return dict(relative_l2=math.sqrt(d / max(scale, 1e-30)), max_abs=maximum,
                changed=int(count), first_parameter=first)


def tape():
    generator = torch.Generator().manual_seed(5729)
    groups = []
    for i, length in enumerate((384, 384, 768, 768)):
        prompt = torch.randint(1, 10000, (1, 256), generator=generator)
        group = []
        for k in range(4):
            ids = torch.cat((prompt, torch.randint(1, 10000, (1, length), generator=generator)), dim=1)
            mask = torch.ones_like(ids)
            mask[:, :256] = 0
            group.append(dict(input_ids=ids, loss_mask=mask, grpo_group_id=str(i),
                              grpo_rollout_index=k, rewards=torch.tensor([float(k < 2)]),
                              behavior_logprobs=torch.full(ids.shape, -12.0)))
        groups.append(group)
    return groups


def attention_probe():
    # Synthetic TP2 GQA repeats isolate SDPA backward from model and optimizer state.
    from torch.nn.functional import scaled_dot_product_attention
    generator = torch.Generator(device="cuda").manual_seed(117)
    q, k, v, dy = (torch.randn((1, heads, 1024, 128), device="cuda", dtype=torch.bfloat16,
                               generator=generator, requires_grad=True) for heads in (16, 4, 4, 16))
    def run():
        y = scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return type(y.grad_fn).__name__, torch.autograd.grad(y, (q, k, v), dy.detach())
    backend, a = run()
    repeat, b = run()
    assert repeat == backend
    return backend, [int(torch.count_nonzero(x != y)) for x, y in zip(a, b, strict=True)]


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    cfg = load_config("configs/r2e_qwen3_14b_16gpu.yaml")
    cfg.model_path = cfg.tokenizer_path = sys.argv[1]
    cfg.train_tp_size = cfg.train_gpus = cfg.train_gpus_per_node = 2
    cfg.kl_coef = 0.
    cfg.sync_path = os.environ["TMPDIR"]
    cfg.max_seq_length = 4096
    cfg.megatron_skip_zero_advantage_backward = True
    engine = create_train_engine(cfg)
    engine.initialize(max_seq_length=cfg.max_seq_length)
    print("DENSE", rank, engine._dense_policy_only(), type(engine.provider),
          getattr(engine.provider, "num_moe_experts", "missing"), flush=True)
    assert engine.skip_zero_advantage_backward and engine._dense_policy_only()
    assert engine.micro_batch_size == 1 and engine.get_data_parallel_world_size() == 1
    assert len(engine.model) == 1 and engine.train_tp_size == 2
    print("SDPA default", rank, attention_probe(), flush=True)
    # The production run drifted even with skipping disabled in both passes.
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    assert torch.are_deterministic_algorithms_enabled() and torch.backends.cuda.math_sdp_enabled()
    assert not (torch.backends.cuda.flash_sdp_enabled() or torch.backends.cuda.mem_efficient_sdp_enabled()
                or torch.backends.cuda.cudnn_sdp_enabled())
    print("SDPA deterministic math", rank, attention_probe(), flush=True)
    groups = tape()
    rows = sum(groups, [])
    engine.recompute_logprobs(rows)
    for r in rows:
        r["behavior_logprobs"] = r["logprobs"].clone()

    def scores(neutral):
        for i, group in enumerate(groups):
            for k, row in enumerate(group):
                row["rewards"].fill_(float(i not in neutral and k < 2))
            AsyncRLTrainer._compute_advantages(SimpleNamespace(), group)

    scores(())
    engine.skip_zero_advantage_backward = False
    engine.grpo_update_grouped(groups, global_sample_count=len(rows))
    assert engine.optimizer_revision == 1
    commit = engine._commit_optimizer_step
    patterns = ((1,), (2,), (), (1, 2), (0, 1, 2, 3), (3,), (0,), (2,))
    failures = 0
    for step, neutral in enumerate(patterns):
        scores(neutral)
        reference = []
        controls = []
        for block, enabled in enumerate((False, True, True, False)):
            engine.skip_zero_advantage_backward = enabled
            torch.manual_seed(117)
            before = engine.skipped_zero_advantage_backwards
            audit = {}

            def inspect_then_commit():
                gradients = engine._model_main_gradients()
                assert gradients and all(g.is_cuda for g in gradients)
                if not reference:
                    reference.extend(g.detach().contiguous().clone() for g in gradients)
                audit.update(compare_gradients(reference, gradients))
                if block == 3:
                    reference.clear()
                    return commit()
                return 0.

            dist.barrier()
            with patch.object(engine, "_commit_optimizer_step", inspect_then_commit):
                stats, _ = engine.grpo_update_grouped(groups, global_sample_count=len(rows))
            skipped = engine.skipped_zero_advantage_backwards - before
            assert skipped == (4 * len(neutral) - int(0 in neutral) if enabled else 0)
            assert engine.optimizer_revision == step + 1 + int(block == 3)
            anchors = [row["logprobs"] for row in rows]
            if block == 0:
                controls = [x.clone() for x in anchors]
                loss = stats["loss"]
            audit["anchors_equal"] = all(torch.equal(a, b) for a, b in zip(controls, anchors, strict=True))
            audit["loss_equal"] = loss == stats["loss"]
            failures += int(bool(audit["changed"]) or not audit["anchors_equal"] or not audit["loss_equal"])
            record = dict(sdpa="math", deterministic=True, rank=rank, step=step, block=block, enabled=enabled, skipped=skipped,
                          revision=engine.optimizer_revision, peak_bytes=torch.cuda.max_memory_allocated(), **audit)
            with open(f"zero-rank{rank}.jsonl", "a") as out:
                print(json.dumps(record, allow_nan=False), file=out)
            print("AUDIT", record, flush=True)
    dist.barrier()
    dist.destroy_process_group()
    if failures:
        raise AssertionError(f"{failures} non-identical comparisons on rank {rank}")


if __name__ == "__main__":
    main()
