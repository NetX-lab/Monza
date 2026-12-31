"""Regression checks for the released audit and offline pairing paths."""
from copy import deepcopy
import hashlib
import json
import pytest

from RL_Framework.repro.rgmz import audit, report


def test_episode_grants_and_speculation():
    def sample(i):
        return dict(stage="train", ok=True, start=1.2, end=1.6, version=0, revision=0,
                    prompt_hash="e"*64, index=i%4, task_id=i, group_id=f"dp0:epoch0:sample{i//4}",
                    tokens=10, turns=1, events=[["generate",1.3,1.55,0]])
    groups = [f"dp0:epoch0:sample{i}" for i in range(24)]
    claims = [(0, dict(core_group_ids=groups[:15], hybrid_group_ids={"H":groups[15:]}))]
    def run(rows):
        totals = {}
        audit.check_episodes(rows, [], 1, [1,2], trace=[(0,"collect_batch_done",1.7)],
                             claims=claims, totals=totals)
        return totals
    rows = [sample(i) for i in range(100)]
    assert run(rows[::-1]) == dict(consumed_episodes=96, consumed_tokens=960,
                                   extra_completed_episodes=4, extra_completed_tokens=40)
    with pytest.raises(ValueError):
        audit.check_episodes([dict(sample(0), revision=888)]*1920, [], 20, [1,3])
    for mutation in (dict(index=1), dict(group_id="other"), dict(task_id=4), dict(revision=888),
                     dict(end=1.8), dict(events=[["generate",1.3,1.55,1]])):
        with pytest.raises(ValueError):
            run([dict(rows[0], **mutation)] + rows[1:])
    with pytest.raises(ValueError):
        run(rows+[rows[-1]])
    with pytest.raises(ValueError):
        run(rows[1:])


@pytest.fixture
def receipt(monkeypatch):
    scores = {hashlib.sha256(str(i).encode()).hexdigest(): 0.5 for i in range(200)}
    monkeypatch.setattr(report, "ANON_IDS", hashlib.sha256(json.dumps(sorted(scores)).encode()).hexdigest())
    base = dict(protocol=report.PROTOCOL, source_sha256="b"*64, outcomes=scores,
                metrics=dict(steps=20, seed=137, arm="baseline", eval_set_sha256=report.HELDOUT,
                             groups=480, training_s=20, passed=200, reward=0.5, g_steps=0, g_channels=0, hybrid_groups=20,
                             z_core=0, z_hybrid=0, m_records=40,
                             completed_episodes=1920, completed_tokens=1920, consumed_episodes=1920,
                             consumed_tokens=1920, extra_completed_tokens=0, extra_completed_episodes=0),
                updates=[dict(step=i, duration_s=1, published=str(i+1), adam=i+1, g=False, z=0,
                              hybrid_groups=1, group_sha256=f"{i:064x}") for i in range(20)])
    def make(arm):
        row = deepcopy(base)
        row["metrics"]["arm"] = arm
        row["runtime"] = dict(R=arm != "baseline", M=1 if arm in ("baseline", "r") else 32,
                              Z=arm in ("rmz", "rgmz"), G="1" if arm == "rgmz" else "0")
        return row
    return make


def test_new_receipt_identity(receipt):
    rows = [receipt(k) for k in ("baseline", "rmz", "rgmz")]
    assert len(report.summarize(rows)["pairs"]) == 3
    for mutate in (lambda r:r.update(outcomes={str(i):0.5 for i in range(200)}),
                   lambda r:r["metrics"].update(eval_set_sha256="invalid"),
                   lambda r:r["updates"][0].pop("group_sha256", None),
                   lambda r:r["updates"][0].update(group_sha256="x"*64),
                   lambda r:r.update(protocol="other"), lambda r:r.pop("source_sha256", None)):
        broken = deepcopy(rows)
        for row in broken:
            mutate(row)
        with pytest.raises(ValueError):
            report.summarize(broken)
    with pytest.raises(ValueError):
        report.summarize([dict(rows[0], source_sha256="c"*64), *rows[1:]])

def test_arm_and_feature_evidence(receipt):
    for arm in ("baseline", "r", "rm", "rmz", "rgmz"):
        row = receipt(arm)
        report.validate(row)  # Enabled paths may have zero hits.
        for k, wrong in {"R": 1, "M": True, "Z": 0, "G": 1}.items():
            with pytest.raises(ValueError):
                report.validate(dict(row, runtime=dict(row["runtime"], **{k: wrong})))
    rows = [receipt(k) for k in ("baseline", "rmz", "rgmz")]
    rows[0]["metrics"]["arm"], rows[1]["metrics"]["arm"] = "rmz", "baseline"
    with pytest.raises(ValueError):
        report.summarize(rows)
    row = receipt("baseline")
    for bad in (dict(cross=True), dict(delayed_steps=1), dict(z_hybrid=1), dict(m_records=39)):
        with pytest.raises(ValueError):
            report.validate(dict(row, metrics=dict(row["metrics"], **bad)))
    with pytest.raises(ValueError):
        report.validate(dict(row, runtime=None))
    row["updates"][-1]["z"] = row["metrics"]["z_core"] = 1
    with pytest.raises(ValueError):
        report.validate(row)
    row = receipt("rgmz")
    row["updates"][0]["g"] = True
    row["metrics"].update(g_steps=1, g_channels=2)
    report.validate(row)
    row["metrics"]["g_channels"] = 1
    with pytest.raises(ValueError):
        report.validate(row)
    row["metrics"].update(arm="baseline", g_channels=2)
    row["runtime"] = receipt("baseline")["runtime"]
    with pytest.raises(ValueError):
        report.validate(row)


def test_token_budgets(receipt):
    row = receipt("rmz")
    m = row["metrics"]
    for used, n, extra, valid in (
        (1920, 0, 0, True), (1920*1536, 1, 1536, True), (1920, 1, 1, True),
        (1919, 1, 10, False), (1920*1536+1, 1, 1, False), (10**12, 0, 0, False),
        (2000, 0, 1, False), (2000, 1, 0, False), (2000, 1, 1537, False),
        (2000, 1, True, False), (2000.5, 0, 0, False), (2000, -1, -1, False),
    ):
        m.update(consumed_tokens=used, extra_completed_episodes=n, extra_completed_tokens=extra,
                 completed_episodes=1920+n, completed_tokens=used+extra)
        if valid:
            report.validate(row)
        else:
            with pytest.raises(ValueError):
                report.validate(row)

def test_historical_batch_identity(receipt, monkeypatch):
    rows = [receipt(k) for k in ("baseline", "rmz", "rgmz")]
    old = deepcopy(rows[0])
    old["updates"][0]["group_sha256"] = "f"*64
    pinned = {}
    for row in [*rows, old]:
        row.pop("source_sha256")
        row.pop("protocol")
        frozen = json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
        pinned[hashlib.sha256(frozen).hexdigest()] = "early" if row is old else "formal"
    monkeypatch.setattr(report, "ARCHIVE", pinned)
    assert len(report.summarize(rows, historical=True)["pairs"]) == 3
    report.validate(old, historical=True)
    with pytest.raises(ValueError, match="different study batches"):
        report.pair(old, rows[1], historical=True)
    with pytest.raises(ValueError, match="different study batches"):
        report.summarize([old, *rows[1:]], historical=True)


def test_core_skip_budget_uses_each_update(receipt):
    row = receipt("rmz")
    updates, m = row["updates"], row["metrics"]
    # One Core group on the final step. Earlier unused capacity cannot carry over.
    updates[-1]["hybrid_groups"] = 23
    m["hybrid_groups"] += 22
    for u in updates[:-1]:
        u["z"] = 91
    updates[-1]["z"] = m["z_core"] = 94
    report.validate(row)
    for bad in (90, 95, 999999):
        updates[-1]["z"] = m["z_core"] = bad
        with pytest.raises(ValueError, match="Core Z budget"):
            report.validate(row)


@pytest.mark.parametrize("ready", [False, True])
def test_hybrid_skip_budget_reserves_boundaries(receipt, ready):
    row = receipt("rgmz" if ready else "rmz")
    updates, m = row["updates"], row["metrics"]
    for u in updates[1:]:
        u["hybrid_groups"] = 0
    updates[0]["g"] = ready
    limit = 3 - int(ready)
    m.update(hybrid_groups=1, m_records=2, g_steps=int(ready), g_channels=2*int(ready), z_hybrid=limit)
    report.validate(row)
    for bad in (limit+1, 999999):
        m["z_hybrid"] = bad
        with pytest.raises(ValueError, match="Hybrid Z budget"):
            report.validate(row)
