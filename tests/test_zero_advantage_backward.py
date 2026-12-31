"""A neutral microbatch still counts towards loss statistics, Adam and payload size."""
import os
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from RL_Framework.engine.megatron_core_train_engine import MegatronCoreTrainEngine


@pytest.fixture
def finalized(monkeypatch):
    module = ModuleType("megatron.core.distributed")
    module.finalize_model_grads = lambda _: None
    monkeypatch.setitem(sys.modules, module.__name__, module)


def learner(enabled):
    engine = MegatronCoreTrainEngine(
        model_path="unused", grpo_objective="decoupled", kl_coef=0.0,
        skip_zero_advantage_backward=enabled,
    )
    engine.world_size = 1
    engine.provider = SimpleNamespace(num_moe_experts=None)
    engine.tokenizer = SimpleNamespace(pad_token_id=0)
    device = torch.device(os.getenv("MONZA_TEST_DEVICE", "cpu"))
    engine._device = lambda: device
    engine.elastic_gradients_on_device = device.type == "cuda"
    values = torch.full((2,), -1., device=device)
    values[1] = -1.2
    param = torch.nn.Parameter(values)
    opt = torch.optim.AdamW([param], lr=0.01)
    engine.model = []
    engine._forward = lambda batch: param[batch["input_ids"][:, 1:]]
    engine._action_log_probs = lambda logits, ids, positions: logits[positions]
    engine._zero_grad = lambda: opt.zero_grad(set_to_none=True)
    engine._model_main_gradients = lambda: [param.grad]
    engine._apply_elastic_inter_replica_gradients = lambda: None
    engine._reduce_stats = lambda s: s
    engine.get_data_parallel_world_size = lambda: 1
    engine.recompute_logprobs = lambda rows: None
    engine.optimizer = SimpleNamespace(scale_loss=lambda v: v, step=lambda: (opt.step() or True, 0., None))
    return engine, param, opt


def row(revision, index, advantage):
    return dict(
        input_ids=torch.tensor([[0, index, index]]),
        loss_mask=torch.tensor([[0, 1, 1]]),
        logprobs=torch.full((1, 3), -1.1),
        behavior_logprobs=torch.full((1, 3), -1.4),
        anchor_optimizer_revision=revision,
        advantages=torch.tensor([float(advantage)]),
        rewards=torch.tensor([1.]),
    )


@pytest.mark.parametrize("path", ["core", "grouped", "hybrid"])
def test_zero_backward_matches_full_update_including_all_neutral_step(finalized, path):
    def run(enabled):
        e, p, opt = learner(enabled)
        history = []
        hooks = []
        p.register_hook(lambda g: hooks.append(g.clone()))
        cycle = ((1, -1, 0, 0), (0, 0, 0, 0), (0, 1, 0, -1), (-1, 1, -1, 1))
        for step, advantages in enumerate(cycle * 20):
            rows = [row(step, i % 2, a) for i, a in enumerate(advantages)]
            groups = [rows[:2], rows[2:]]
            if path == "core":
                stats = e.grpo_update(rows)
            elif path == "grouped":
                stats, _ = e.grpo_update_grouped(iter(groups), global_sample_count=4)
            else:
                e.optimizer = None
                payload = e.compute_elastic_grouped_gradient_payload(
                    iter(groups), worker_id="hybrid", target_core_id="dp0", step=step,
                    state_version=step, membership_epoch=1, global_sample_count=4,
                )
                assert payload.sample_count == payload.global_sample_count == 4
                assert payload.normalized_by_global_batch
                torch.testing.assert_close(payload.tensors[0], p.grad, atol=0, rtol=0)
                stats = payload.stats
                opt.step()
                e.optimizer_revision += 1
            assert stats["n_samples"] == 4 and stats["n_updates"] == 4
            assert e.optimizer_revision == step + 1
            assert "_zero_gradient" not in stats
            history.append((stats, [v.detach().clone() for v in (p, p.grad, *opt.state[p].values())]))
        assert e.skipped_zero_advantage_backwards == (120 if enabled else 0)
        assert len(hooks) == (200 if enabled else 320)
        return history

    reference = run(False)
    for step, ((stats, values), (expected, tensors)) in enumerate(zip(run(True), reference, strict=True)):
        assert stats == expected, (path, step)
        for index, (actual, target) in enumerate(zip(values, tensors, strict=True)):
            assert torch.equal(actual, target), (path, step, index)


@pytest.mark.parametrize("guard", ["kl", "expert", "mtp", "dp", "unknown", "legacy", "mixed", "tiny"])
def test_skip_requires_exact_zeros_and_dense_policy_only(guard):
    e, p, _ = learner(True)
    e.micro_batch_size = 2
    if guard == "kl":
        e.kl_coef = 0.01
    elif guard == "expert":
        e.provider.num_moe_experts = 8
    elif guard == "mtp":
        e.provider.mtp_num_layers = 1
    elif guard == "dp":
        e.world_size = 2
    elif guard == "unknown":
        e.provider = None
    elif guard == "legacy":
        e.grpo_objective = "legacy"
    advantages = {"mixed": (1, -1), "tiny": (0, 1e-10)}.get(guard, (0, 0))
    batch = e._pad_micro_batch([row(0, i, a) for i, a in enumerate(advantages)])
    e._backward_core_micro_batch(batch, 1., accumulated=True)
    assert p.grad is not None and e.skipped_zero_advantage_backwards == 0


def test_neutral_samples_still_validate_probabilities():
    e, _, _ = learner(True)
    batch = e._pad_micro_batch([row(0, 0, 0)])
    batch["behavior_logprobs"].fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        e._backward_core_micro_batch(batch, 1., accumulated=True)


def test_zero_advantage_switch_preserves_config_constructor():
    from inspect import Parameter, signature
    from RL_Framework.config import AsyncRLConfig

    name = "megatron_skip_zero_advantage_backward"
    option = signature(AsyncRLConfig).parameters[name]
    assert option.kind is Parameter.KEYWORD_ONLY and option.default is False
    assert AsyncRLConfig(model_path="unused", **{name: True}).megatron_skip_zero_advantage_backward


@pytest.mark.parametrize("bad", ["false", "true", "0", 0, 1, None, 0.0])
def test_skip_requires_a_boolean_at_both_entry_points(bad):
    from RL_Framework.config import AsyncRLConfig

    with pytest.raises(ValueError, match="must be a boolean"):
        AsyncRLConfig.from_dict(dict(model_path="unused", megatron_skip_zero_advantage_backward=bad))
    with pytest.raises(ValueError, match="must be a boolean"):
        MegatronCoreTrainEngine(model_path="unused", skip_zero_advantage_backward=bad)
