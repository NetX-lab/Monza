"""Grouped local anchors on a deterministic two-token policy, without CUDA."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from RL_Framework.config import AsyncRLConfig, load_config
from RL_Framework.engine.train_factory import create_train_engine
from RL_Framework.engine.megatron_core_train_engine import MegatronCoreTrainEngine
from RL_Framework.scripts.elastic_hybrid_worker import _check_training_task, _held_groups


def row(index):
    return dict(input_ids=torch.tensor([[0, index, index]]), loss_mask=torch.tensor([[0, 1, 1]]),
                behavior_logprobs=torch.tensor([[0., -1.4, -1.4]]),
                advantages=torch.tensor([1. - 2 * index]), rewards=torch.tensor([1.]))


def learner(reuse):
    e = MegatronCoreTrainEngine(model_path="unused", grpo_objective="decoupled",
                                grouped_forward_anchor=reuse, kl_coef=0.)
    e.model = []
    e.optimizer_revision = 7
    e.tokenizer = NS(pad_token_id=0)
    e._device = lambda: "cpu"
    e.get_data_parallel_world_size = lambda: 1
    e._reduce_stats = lambda stats: stats
    e._apply_elastic_inter_replica_gradients = lambda: []
    p = torch.nn.Parameter(torch.tensor([-1., -1.2]))
    e._model_main_gradients = lambda: [p.grad]
    e._action_log_probs = lambda logits, ids, pos=None: logits if pos is None else logits[pos]
    calls = []

    def forward(batch):
        calls.append(torch.is_grad_enabled())
        return p[batch["input_ids"][:, 1:]]

    e._forward = forward
    return e, p, calls


class TestGroupedAnchor(unittest.TestCase):
    def run_update(self, reuse, hybrid):
        e, p, calls = learner(reuse)
        batch = [row(0), row(1)]
        raw = [x["behavior_logprobs"].clone() for x in batch]
        opt = torch.optim.Adam([p], lr=.01)
        with patch.dict(sys.modules, {"megatron.core.distributed": NS(finalize_model_grads=lambda _: None)}):
            if hybrid:
                channel = NS(request=lambda _: None, wait_for_reply=lambda *_: None)
                stream = _held_groups(e, batch, channel, NS(poll_interval=.01))
                e.optimizer = None
                payload = e.compute_elastic_grouped_gradient_payload(
                    stream, worker_id="H", target_core_id="dp0", step=8,
                    state_version=7, membership_epoch=1, global_sample_count=2)
                self.assertEqual((payload.state_version, payload.step, payload.sample_count), (7, 8, 2))
                stats = payload.stats
                opt.step()
            else:
                e.optimizer = NS(zero_grad=opt.zero_grad, scale_loss=lambda loss: loss,
                                 step=lambda: (opt.step() or True, 0., None))
                stats, elapsed = e.grpo_update_grouped([batch], global_sample_count=2)
                self.assertEqual(e.optimizer_revision, 8)
                if reuse:
                    self.assertEqual(elapsed, 0.)
        self.assertEqual(calls, [True, True] if reuse else [False, False, True, True])
        for x, before in zip(batch, raw, strict=True):
            self.assertTrue(torch.equal(x["behavior_logprobs"], before))
            self.assertEqual("anchor_optimizer_revision" in x, not reuse)
        # Detached anchor and behavior correction leave a nonzero score gradient.
        expected = torch.tensor([-.5, .5]) * torch.exp(torch.tensor([.4, .2]))
        torch.testing.assert_close(p.grad, expected)
        return stats, [p.detach(), p.grad, *opt.state[p].values()]

    def test_same_revision(self):
        for hybrid in (False, True):
            stats, expected = self.run_update(False, hybrid)
            actual, values = self.run_update(True, hybrid)
            self.assertEqual(stats, actual)
            for a, b in zip(values, expected, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_different_anchor_changes_clipping(self):
        e, _, _ = learner(True)
        current = torch.tensor([-1.], requires_grad=True)
        behavior = torch.tensor([-1.4])
        gradients = []
        for anchor in (torch.tensor([-2.]), current.detach()):
            loss, _ = e._loss_from_actions(current, anchor, torch.ones(1),
                                            (anchor - behavior).exp(), torch.ones(1), torch.ones(1))
            gradients.append(torch.autograd.grad(loss, current)[0].item())
        self.assertEqual(gradients[0], 0.)
        self.assertLess(gradients[1], 0.)

    def test_invalid_evidence_and_fixed_anchor(self):
        e, _, _ = learner(True)
        for changes, error in ((dict(anchor_optimizer_revision=6), ValueError),
                               (dict(behavior_logprobs=torch.zeros(1, 2)), ValueError),
                               (dict(behavior_logprobs=torch.tensor([[0., float("nan"), -1.]])), FloatingPointError),
                               (dict(loss_mask=torch.zeros(1, 3)), ValueError)):
            with self.assertRaises(error):
                list(e._group_batches([dict(row(0), **changes)], 7, True))
        with self.assertRaises(RuntimeError):
            list(e._group_batches([row(0)], 6, True))

    def test_configuration_and_worker_contract(self):
        self.assertFalse(AsyncRLConfig(model_path="unused").megatron_grouped_forward_anchor)
        for value in (True, "false"):
            with self.assertRaises(ValueError):
                AsyncRLConfig(model_path="unused", megatron_grouped_forward_anchor=value)
        with self.assertRaises(ValueError):
            MegatronCoreTrainEngine(model_path="unused", grpo_objective="decoupled",
                                     grouped_forward_anchor=True, kl_coef=.1)
        config = load_config(str(Path(__file__).resolve().parents[1] / "configs/r2e_qwen3_14b_16gpu.yaml"))
        config.kl_coef = 0.
        config.megatron_grouped_forward_anchor = True
        self.assertTrue(create_train_engine(config).grouped_forward_anchor)
        e, _, _ = learner(True)
        task = dict(claim_groups=True, grpo_objective="decoupled", state_version=7)
        self.assertRaises(ValueError, _check_training_task, e, task)
        task["grouped_forward_anchor"] = True
        _check_training_task(e, task)
        task["state_version"] = 6
        self.assertRaises(ValueError, _check_training_task, e, task)
