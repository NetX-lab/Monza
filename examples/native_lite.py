"""R2E-Lite issue generation on the official streamed trainer."""
import argparse
import asyncio
import hashlib
import json
import math
import os
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from time import monotonic

import torch.distributed as dist
from transformers import AutoTokenizer
from RL_Framework import load_config
from RL_Framework import AsyncRLTrainer
from datetime import timedelta
from RL_Framework.examples.r2e_gym_1938329 import HeldoutTrainer
from RL_Framework.examples.r2e_gym_1938329 import _EvaluationEngine
from RL_Framework.infra.sync.publication_session import attest_nccl_publication
from RL_Framework.workflow.r2e_gym import R2EGymWorkflow
from RL_Framework.env.r2e_gym_reward import r2e_gym_reward_fn

DATA = Path(os.environ.get("MONZA_LITE_DATA", "."))
HASHES = ("388f45676f43ccfa4bad2d9caa7ffe9f20def30d25ca7d006e07eeaa21b52072",
          "4b3f7e0c19bb998e235d15d78c943a755a33632cd3b6f61ec7782de2a673c1a6")
_trace = ContextVar("r2e_trace")


def load_splits():
    out, keys = [], set()
    for name, count, digest in zip(("train", "test"), (800, 200), HASHES):
        raw = (DATA / (name + ".jsonl")).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        rows = [json.loads(s) for s in raw.splitlines()]
        assert len(rows) == len({x["prompt_id"] for x in rows}) == count
        for x in rows:
            k = x["repo_name"], x["commit_hash"]
            assert k not in keys and x["prompt"] and x["target_issue"]
            keys.add(k)
        out.append(rows)
    return out


def measured(kind, fn, *args, **kwargs):
    t = monotonic()
    try:
        return fn(*args, **kwargs)
    finally:
        _trace.get().append([kind, t, monotonic()])


class TimedEngine:
    def __init__(self, engine):
        self.engine = engine

    def __getattr__(self, name):
        fn = getattr(self.engine, name)
        if name == "begin_cmlfq_request_when_available" and callable(fn):
            async def admission(*args, **kwargs):
                t = monotonic()
                try:
                    return await fn(*args, **kwargs)
                finally:
                    _trace.get().append(["admission", t, monotonic()])
            return admission
        if name in ("record_cmlfq_tool_return", "route_cmlfq_tool_return") and callable(fn):
            return lambda *a, **kw: measured("route", fn, *a, **kw)
        return fn

    async def generate(self, **kwargs):
        t = monotonic()
        try:
            result = await self.engine.generate(**kwargs)
        finally:
            _trace.get().append(["generate", t, monotonic()])
        _trace.get()[-1].append(result.get("sample_revision"))
        return result


class LiteWorkflow(R2EGymWorkflow):
    def __init__(self, config, tokenizer):
        super().__init__(self.reward, tokenizer, max_turns=3, max_new_tokens=512,
                         max_seq_length=4096, max_prompt_tokens=2048, stop_reward=.5,
                         n_samples=4, grpo_objective="decoupled", run_seed=config.seed)
        self.log_dir = Path(config.log_dir)
        self.log_dir.mkdir(exist_ok=True, parents=True)

    @staticmethod
    def reward(**kwargs):
        return measured("validator", r2e_gym_reward_fn, **kwargs)

    async def _score(self, completion, row):
        t = monotonic()
        try:
            return await super()._score(completion, row)
        finally:
            _trace.get().append(["validator", t, monotonic()])

    def _format_feedback(self, metrics):
        return measured("feedback", super()._format_feedback, metrics)

    def _encode(self, text):
        if text.startswith("\n") and "reward=" in text and _trace.get(None) is not None:
            return measured("feedback", super()._encode, text)
        return super()._encode(text)

    async def run_episode(self, engine, data, version=0, rollout_index=0, *, stage="train"):
        row = dict(stage=stage, start=monotonic(), version=version, index=rollout_index,
                   prompt_hash=hashlib.sha256(str(data["prompt_id"]).encode()).hexdigest(), events=[], ok=False)
        if stage == "train":
            row.update(task_id=data["_lite_task"], group_id=data["_lite_group"])
        token = _trace.set(row["events"])
        try:
            trajectory = await super().run_episode(TimedEngine(engine), data, version, rollout_index)
            row.update(turns=trajectory["n_turns"], tokens=trajectory["output_len"],
                       revision=trajectory["sample_revision"], ok=True)
            return trajectory
        finally:
            _trace.reset(token)
            row["end"] = monotonic()
            path = self.log_dir / ("lite-rank" + os.getenv("RANK","0") + ".jsonl")
            with path.open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")

    async def evaluate(self, _rollout, dataset, *, max_samples, concurrency,
                       accuracy_threshold, max_new_tokens):
        cfg, receipt, rev = self.evaluation_context
        assert rev == cfg.total_steps and receipt["optimizer_revision"] == rev and receipt["targets"]
        assert len(dataset) == max_samples == 200 and accuracy_threshold == .5
        assert max_new_tokens == self.max_new_tokens and concurrency > 0
        attest_nccl_publication(cfg, receipt, targets=receipt["targets"])
        engines = [_EvaluationEngine(x["endpoint"], cfg.model_path, revision=rev)
                   for x in receipt["targets"]]
        async def one(i, row):
            item = await self.run_episode(engines[i % len(engines)], row, rev, 0, stage="eval")
            assert item["sample_revision"] == rev
            reward = float(item["rewards"].item())
            assert math.isfinite(reward) and 0 <= reward <= 1
            return dict(prompt_id=row["prompt_id"], optimizer_revision=rev, reward=reward,
                        turns=item["n_turns"], generated_tokens=item["output_len"])
        answers = []
        try:
            for start in range(0, len(dataset), concurrency):
                block = await asyncio.gather(*(one(i, x) for i, x in
                    enumerate(dataset[start:start+concurrency], start)), return_exceptions=True)
                for answer in block:
                    if isinstance(answer, BaseException):
                        raise answer
                    answers.append(answer)
        finally:
            await asyncio.gather(*(e.close() for e in engines))
        rewards = [x["reward"] for x in answers]
        return dict(optimizer_revision=rev, eval_mode="r2elite_issue_sampled", eval_samples=len(answers),
                    eval_failures=0, eval_reward_mean=sum(rewards)/len(rewards),
                    eval_reward_min=min(rewards), eval_reward_max=max(rewards), eval_records=answers,
                    eval_accuracy=sum(r >= accuracy_threshold for r in rewards)/len(rewards))


class NativeLiteTrainer(AsyncRLTrainer):
    _rank_zero = HeldoutTrainer._rank_zero
    _needs_publication = HeldoutTrainer._needs_publication
    _evaluation_interval = HeldoutTrainer._evaluation_interval
    _evaluation_due = HeldoutTrainer._evaluation_due
    _run_periodic_evaluation = HeldoutTrainer._run_periodic_evaluation

    def __init__(self, config, heldout):
        from RL_Framework.repro.rgmz.report import PROTOCOL, source_digest
        self.study_identity = dict(protocol=PROTOCOL, source_sha256=source_digest(Path(__file__).resolve().parents[1]))
        self.events = []
        self.heldout = heldout
        super().__init__(config)

    def setup(self, workflow):
        super().setup(workflow)
        self.control = dist.new_group(backend="gloo", timeout=timedelta(hours=2)) if dist.is_initialized() else None
        self._sync_weights_nccl(0)
        backward = self.train_engine._backward_core_micro_batch
        def timed(*args, **kwargs):
            step = self.global_step
            self.events.append((step, "core_backward_enter", monotonic()))
            result = backward(*args, **kwargs)
            self.events.append((step, "core_backward_exit", monotonic()))
            return result
        self.train_engine._backward_core_micro_batch = timed

    def _create_rollout_task(self, task_input):
        data = dict(task_input.data, _lite_task=task_input.task_id, _lite_group=task_input.group_id)
        return super()._create_rollout_task(replace(task_input, data=data))

    def _trace_train_phase(self, step, phase, **details):
        self.events.append((step, phase, monotonic()))
        return super()._trace_train_phase(step, phase, **details)

    def _record_step_result(self, step, batch, stats, profiled_sequences, resource_config):
        result = super()._record_step_result(step, batch, stats, profiled_sequences, resource_config)
        if self.is_main_process:
            print("[RZ]", step, self.train_engine.grouped_forward_anchor,
                  self.train_engine.skipped_zero_advantage_backwards, flush=True)
            print("[NativeStep]", json.dumps(dict(step=step, adam=self.train_engine.optimizer_revision,
                  n=stats["n_trajectories"], loan=stats.get("experiment_loan"),
                  wait=stats.get("group_supply_wait_s"), train=stats.get("train_time"),
                  sync=stats.get("weight_sync_time")), default=str), flush=True)
        return result

    def _evaluate(self, workflow, revision):
        self.events.append((self.global_step, "before_evaluation", monotonic()))
        path = Path(self.config.log_dir)
        contract = dict(**self.study_identity, rank=self.rank, seed=self.config.seed, steps=revision,
                        R=self.train_engine.grouped_forward_anchor,
                        Z=self.train_engine.skip_zero_advantage_backward,
                        G=os.environ["MONZA_GRADIENT_READY"], M=int(os.environ["MONZA_NATIVE_METADATA_BATCH"]))
        (path / f"lite-contract{self.rank}.json").write_text(json.dumps(contract))
        (path / f"native-rank{self.rank}.json").write_text(json.dumps(self.events))
        def evaluate():
            workflow.evaluation_context = self.config, self.last_publication, revision
            result = asyncio.run(asyncio.wait_for(workflow.evaluate(
                None, self.heldout, max_samples=200, concurrency=24,
                accuracy_threshold=.5, max_new_tokens=512), timeout=3600))
            assert len({r["prompt_id"] for r in result["eval_records"]}) == 200
            self._write_json_atomic(path / "native-eval.json", result)
            print("[NativeEval]", revision, result["eval_reward_mean"], result["eval_accuracy"], flush=True)
        self._rank_zero(evaluate)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use an ordinary Python interpreter with assertions enabled")
    assert Path(args.tasks) == DATA/"train.jsonl"
    cfg = load_config(args.config)
    assert cfg.grpo_objective == "decoupled" and cfg.require_rollout_weight_sync
    assert cfg.seed in (137, 138, 139) and cfg.total_steps == cfg.eval_interval and cfg.total_steps in (20, 80)
    assert cfg.max_seq_length == 4096 and cfg.max_new_tokens == 512
    assert cfg.temperature == cfg.top_p == 1 and cfg.n_samples == 4
    assert cfg.weight_sync_mode == "nccl" and not cfg.save_interval and not cfg.megatron_optimizer_cpu_offload
    assert cfg.batch_size == 96 and cfg.kl_coef == 0 and cfg.ppo_epochs == 1
    assert NativeLiteTrainer.train is AsyncRLTrainer.train
    assert NativeLiteTrainer._run_streamed_core_update is AsyncRLTrainer._run_streamed_core_update
    train, test = load_splits()
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_path or cfg.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        NativeLiteTrainer(cfg, test).train(LiteWorkflow(cfg, tokenizer), train)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
