"""One delayed Hybrid contribution on a single TP2 Core, scaled before Adam."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import torch
import torch.distributed as dist


def decision(votes):
    reference = votes[0][:-1]
    if any(v[:-1] != reference for v in votes):
        raise ValueError("TP lanes disagree on the gradient ledger")
    step, final, local, total, owners, carry = reference
    count = sum(n for _, n, _ in owners)
    if (len(owners) > 1 or local + count != total or local <= 0 or total != 96
            or local % 4 or (owners and count <= 0)):
        raise ValueError("expected a single Hybrid and complete groups")
    if carry is not None and (carry[0] != step-1 or not 0 < carry[1] <= total//2 or carry[1] % 4):
        raise ValueError("expired or invalid carry")
    # A full Hybrid batch is indivisible once its gradients have accumulated.
    later = count if not final and count <= total//2 and not all(v[-1] for v in votes) else 0
    return later, total - later + (carry[1] if carry else 0)


@torch.no_grad()
def combine(buffers, previous, total, effective):
    if previous is not None:
        for dest, src in zip(buffers, previous, strict=True):
            if dest.shape != src.shape or dest.dtype != src.dtype or dest.device != src.device:
                raise ValueError("carry layout changed")
            dest.add_(src)
    if total != effective:
        for dest in buffers:
            dest.mul_(total / effective)


class CrossRound:
    def __init__(self, trainer):
        self.t = trainer
        self.e = trainer.train_engine
        self.pending = self.carry = None
        self.step = -1
        self.samples = 0
        self.rx = None

    def begin(self, step):
        e = self.e
        if (step != self.step+1 or e.optimizer_revision != step or self.pending is not None
                or e.get_data_parallel_world_size() != 1 or dist.get_world_size() != 2
                or len(e.model) != 1 or not e.elastic_gradient_delivery_only
                or getattr(e, "_g_rx", None) is not None):
            raise RuntimeError("cross-round requires sequential TP2 native gradient-only updates")
        self.step = step
        self.info = {}

    def _receive(self, device, stream, dest):
        with torch.cuda.device(device), torch.cuda.stream(stream), torch.no_grad():
            receipts = []
            stats = self.e._merge_elastic_gradients(receipts, buffers=dest)
            stream.synchronize()
            if len(receipts) != 1 or len(stats) != 1:
                raise RuntimeError("missing Hybrid receipt or statistics")
            return receipts[0], stats, monotonic()

    def merge(self):
        e = self.e
        step = self.step
        local, total, counts = e._elastic_batch_partition
        domain = e.elastic_gradient_domain
        epochs = domain.membership_state()["membership_epochs"] if counts else {}
        owners = tuple((k,v,epochs[k]) for k,v in sorted(counts.items()))
        previous = self.carry
        stamp = previous[0] if previous else None
        with e._hybrid_gradient_condition:
            ready = bool(e._pending_hybrid_gradients)
        final = step + 1 == self.t.config.total_steps
        votes = [None, None]
        dist.all_gather_object(votes, (step, final, local, total, owners, stamp, ready), group=self.t.control)
        later, effective = decision(votes)
        if not later:
            stats = e._apply_elastic_inter_replica_gradients()
        else:
            e._materialize_elastic_core_gradients()
            stats = []
        buffers = e._model_main_gradients()
        if not buffers or not all(g.is_cuda for g in buffers):
            raise RuntimeError("missing device gradients")
        if previous:
            for src in previous[1]:
                src.record_stream(torch.cuda.current_stream(src.device))
        combine(buffers, previous[1] if previous else None, total, effective)
        if previous:
            stats.extend(previous[2])
        self.carry = None
        self.info = dict(source=step, previous=stamp, delayed=later, effective=effective,
                         ready=[v[-1] for v in votes], buffer_bytes=0)
        self.samples += effective
        if final and self.samples != total*(step+1):
            raise RuntimeError("sample ledger did not drain")
        if later:
            device = buffers[0].device
            if self.rx is None:
                self.rx = torch.cuda.Stream(device=device)
            # Core has already consumed the old slot. Its reuse waits on that exact stream.
            consumer = torch.cuda.current_stream(device)
            self.rx.wait_stream(consumer)
            with torch.cuda.stream(self.rx):
                dest = previous[1] if previous else [torch.empty_like(b) for b in buffers]
                for g in dest:
                    g.record_stream(consumer)
                    g.zero_()
            self.info["buffer_bytes"] = sum(g.nbytes for g in dest)
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cross-receive")
            self.pending = (pool, pool.submit(self._receive, device, self.rx, dest), dest)
        return stats

    def handoff(self):
        from .in_step_training import _verify_lanes
        if self.pending is None:
            return
        pool, future, dest = self.pending
        self.info["join_at"] = monotonic()
        def accept():
            receipt, stats, arrived = future.result()
            if (receipt.step != self.step or receipt.state_version != self.step
                    or int(stats[0]["n_samples"]) != self.info["delayed"]):
                raise ValueError("mismatched carry")
            self.info["received_at"] = arrived
            self.carry = ((self.step, self.info["delayed"]), dest, stats)
        try:
            _verify_lanes(self.t, accept, "cross-round handoff")
            self.e._elastic_gradient_update_callback(future.result()[0])
            self.info["ack_at"] = monotonic()
        finally:
            pool.shutdown()
            self.pending = None

    def before_post(self, batch, stats):
        from .in_step_training import _broadcast, _verify_lanes
        t = self.t
        if self.pending is None:
            return
        early = False
        def plan():
            nonlocal early
            if not t.is_main_process:
                return
            if t._waterlevel_layout is None and t.global_resource_planner is not None:
                t._run_global_resource_planner(self.step, batch, stats)
            t._cross_planned = self.step
            executor = t.runtime_elastic_executor
            held = executor._lent_rollout
            loan = stats["experiment_loan"]
            unfinished = loan["next_batch_unfinished_trajectories"]
            # New loans enter the publication inventory at POST. Only drain an unchanged loan early.
            owners = {m.instance_id for m in held["engines"]} if held else set()
            early = bool(owners and loan.get("held_from_step") is not None
                         and owners == set(loan["targets"]) == t._rollout_unavailable_ids
                         and not t._restored_rollouts_pending_publication
                         and not executor._rollout_loan_rollback
                         and not held.get("return_after_handoff_error")
                         and t._waterlevel_layout is None and unfinished is not None
                         and unfinished <= t.config.global_resource_planner.tp4_retain_threshold
                         and not t._evaluation_due(self.step))
        try:
            _verify_lanes(t, plan, "cross-round placement")
            if _broadcast(t, early):
                t._start_stream_publication(self.step)
                self.info["drain_at"] = monotonic()
        finally:
            self.handoff()
