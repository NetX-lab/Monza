"""Exercise the real streaming coordinator with a deterministic final owner."""
from threading import Event
from types import SimpleNamespace as NS

import pytest

from RL_Framework.infra.elastic import ready_transfer
from RL_Framework.infra.elastic.streamed_groups import held_core_groups, _ready_enabled


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("hybrid", [False, True])
def test_last_grant(monkeypatch, enabled, hybrid, tmp_path):
    monkeypatch.setenv("MONZA_GRADIENT_READY", str(int(enabled)))
    received, batch, groups, evidence = [], [], [], {}
    started, assigned = Event(), Event()

    class Transfer:
        def __init__(self, model, pair, **identity):
            assert identity == dict(epoch=7, source=3, step=3)

        def listen(self):
            received.append(True)

    class Channel:
        task_path = tmp_path / "grant"

        def reply(self, sequence, group):
            assert sequence == len(groups)
            if group is not None:
                groups.append(group)
                if group[-1]["id"] == 95:
                    assigned.set()

        def requested(self, sequence):
            return True

    def dispatch(*args, **kwargs):
        groups.append(trainer._pending_hybrid_training_batches["H"])
        return {"H": Channel()}

    def fill(pending):
        if batch and not started.is_set():
            return
        k = len(batch) // 4
        group = [dict(id=k * 4 + i) for i in range(4)]
        pending[k] = group
        batch.extend(group)

    monkeypatch.setattr(ready_transfer, "ReadyTransfer", Transfer)
    domain = NS(active_hybrid_ids_for_core=lambda c: ["H"],
                membership_state=lambda: dict(membership_epochs={"H": 7}))
    engine = NS(optimizer_revision=3, model=[None], elastic_gradient_domain=domain,
                _native_send_pairs={0: None}, set_elastic_batch_partition=lambda *a: None,
                set_elastic_training_step=lambda *a: None)
    planner = NS(tp4_waterlevel_enabled=True, gradient_transport_backend="nccl", tp4_loan_target="H")
    trainer = NS(_refresh_nonblocking_elastic_membership=lambda: None, train_engine=engine,
                 is_main_process=True, config=NS(batch_size=96, n_samples=4, global_resource_planner=planner),
                 runtime_elastic_executor=NS(ready_in_step_hybrids=lambda s: ["H"]),
                 _poll_stream_publication=lambda: None, _trace_train_phase=lambda *a: None,
                 _dispatch_hybrid_training_batches=dispatch)
    loan = NS(receipt={}, started=hybrid, replicas=1, boundary_due=lambda: False, finish=lambda: None)
    core = []
    for group in held_core_groups(trainer, 3, batch, [], fill, loan, evidence):
        if not core:
            assert len(batch) == 4
            started.set()
            if hybrid:
                assert assigned.wait(5)
        core.extend(group)
    rows = core + [r for g in groups for r in g]
    assert sorted(r["id"] for r in rows) == list(range(96))
    assert not any("_last_native_grant" in r for r in batch)
    assert [r["id"] for r in rows if r.get("_last_native_grant")] == ([95] if enabled and hybrid else [])
    assert len(received) == int(enabled and hybrid)


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("MONZA_GRADIENT_READY", raising=False)
    assert not _ready_enabled(None, None, None)
    for value in ("1", "invalid"):
        monkeypatch.setenv("MONZA_GRADIENT_READY", value)
        with pytest.raises(ValueError):
            _ready_enabled(NS(), NS(), NS())
