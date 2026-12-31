"""CPU checks for the single-update streaming protocol."""
from types import SimpleNamespace as NS

import pytest
import torch

from RL_Framework.infra.elastic import enable_cross_round
from RL_Framework.infra.elastic.cross_round import CrossRound, combine, decision


def vote(step, n, carry=None, ready=False, final=False):
    return step, final, 96 - n, 96, (("H", n, 7),) if n else (), carry, ready


def test_two_lanes_choose_one_destination():
    late = vote(0, 16)
    assert decision([late, vote(0, 16, ready=True)]) == (16, 80)
    assert decision([vote(1, 48, (0, 16))] * 2) == (48, 64)
    assert decision([vote(2, 52, (1, 48))] * 2) == (0, 144)
    assert decision([vote(3, 16, final=True)] * 2) == (0, 96)
    for bad in ([late, vote(0, 12)], [vote(2, 16, (0, 4))] * 2, [vote(0, 5)] * 2):
        with pytest.raises(ValueError):
            decision(bad)


def test_bad_layout():
    with pytest.raises(ValueError):
        combine([torch.zeros(2)], [torch.zeros(3)], 96, 96)


def test_adam_matches_serial_delayed_reference():
    rng = torch.Generator().manual_seed(137)
    x = torch.randn(8, generator=rng, dtype=torch.float64)
    p, q = [torch.nn.Parameter(x.clone()) for _ in range(2)]
    opt, ref = [torch.optim.Adam([v], lr=0.002) for v in (p, q)]
    previous = raw = stamp = None
    applied = 0
    for step, n in enumerate([16, 28, 0, 48, 4, 32]):
        later, count = decision([vote(step, n, stamp, final=step == 5)] * 2)
        rows = torch.randn(96, 8, generator=rng, dtype=x.dtype)
        def grad(v, batch):
            return torch.autograd.grad((batch @ v).square().sum(), v)[0]
        current = grad(p, rows[:96-n]) / 96
        worker = grad(p, rows[96-n:]) / 96
        if not later:
            current.add_(worker)
        combine([current], previous, 96, count)
        serial = grad(q, rows[:96-later])
        if raw is not None:
            serial.add_(raw)
        raw = grad(q, rows[96-later:]) if later else None
        previous = [worker] if later else None
        stamp = (step, later) if later else None
        for param, optimizer, g in ((p, opt, current), (q, ref, serial/count)):
            param.grad = g
            torch.nn.utils.clip_grad_norm_([param], 1.0)
            optimizer.step()
        applied += count
        for a, b in [(p, q)] + [(opt.state[p][k], ref.state[q][k]) for k in ("step", "exp_avg", "exp_avg_sq")]:
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-13)
    assert applied == 576 and previous is None


def test_install_and_reject_conflicting_receiver(monkeypatch):
    cfg = NS(global_resource_planner=NS(tp4_waterlevel_enabled=True, tp4_loan_target="r1",
                                        gradient_transport_backend="nccl"),
             batch_size=96, n_samples=4, sync_interval=1, ppo_epochs=1, train_dp_size=1, train_tp_size=2)
    t = NS(config=cfg, train_engine=NS(optimizer_revision=0), start_step=0, control=object(),
           _bounded_rollout_production=True)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: "gloo")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setenv("MONZA_GRADIENT_READY", "1")
    with pytest.raises(ValueError):
        enable_cross_round(t)
    assert not hasattr(t.train_engine, "_cross_round")
    monkeypatch.delenv("MONZA_GRADIENT_READY")
    enable_cross_round(t)
    assert isinstance(t.train_engine._cross_round, CrossRound)
    with pytest.raises(ValueError):
        enable_cross_round(t)


@pytest.mark.parametrize("case", ["first", "held", "return", "restored", "rollback", "mismatch", "layout", "eval"])
def test_carry_publication_uses_committed_loan(tmp_path, case):
    from concurrent.futures import ThreadPoolExecutor
    from RL_Framework.infra.sync.nccl_publication import NcclPublication
    from RL_Framework.infra.sync.publication_session import publication_inventory

    # The first grant changes the physical owner before POST updates availability.
    services = [NS(instance_id=key, host="127.0.0.1", port=9000+i, tp=2)
                for i, key in enumerate(("live", "loan"))]
    cfg = NS(total_steps=3, global_resource_planner=NS(tp4_retain_threshold=40),
             heterogeneous_rollout=NS(enabled=True, instances=services),
             rollout_weight_sync_control_dir=tmp_path, rollout_nccl_host="127.0.0.1")
    events = []
    executor = NS(_lent_rollout={"engines": [services[1]]},
                  _rollout_loan_rollback={"engines": [services[0]]} if case == "rollback" else None)
    engine = NS(_elastic_gradient_update_callback=lambda receipt: events.append("ack"))
    t = NS(config=cfg, is_main_process=True, control=None, train_engine=engine,
           runtime_elastic_executor=executor, global_resource_planner=None,
           _waterlevel_layout=object() if case == "layout" else None,
           _restored_rollouts_pending_publication={"live"} if case == "restored" else set(),
           _rollout_unavailable_ids=set() if case in ("first", "mismatch") else {"loan"},
           _evaluation_due=lambda step: case == "eval",
           _write_json_atomic=lambda path, request: events.append("drain"))

    def start(step):
        def read(endpoint):
            return dict(server_generation=1, server_instance_id=endpoint,
                        server_generation_verified=True, tp_size=2)
        tx = NcclPublication(t, step + 1, staged=True, read_state=read)
        assert tx.pending_drain == {"live"}

    t._start_stream_publication = start
    state = CrossRound(t)
    step = state.step = 0 if case == "first" else 1
    state.info = {"delayed": 36}
    receipt = NS(step=step, state_version=step)
    loan = dict(targets=["loan"], next_batch_unfinished_trajectories=41 if case == "return" else 0)
    if case != "first":
        loan["held_from_step"] = 0
    if case in ("first", "mismatch"):
        with pytest.raises(RuntimeError, match="loan ownership"):
            publication_inventory(t)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(lambda: (receipt, [{"n_samples": 36}], 0.0))
        state.pending = (pool, future, [torch.ones(1)])
        state.before_post([], {"experiment_loan": loan})
    assert events == (["drain", "ack"] if case == "held" else ["ack"])
    assert ("drain_at" in state.info) == (case == "held")
    assert state.carry[0] == (step, 36) and state.pending is None
    if case == "first":
        assert not t._rollout_unavailable_ids
        t._rollout_unavailable_ids = {"loan"}
        start(step)
        assert events == ["ack", "drain"]
