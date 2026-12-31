"""Exercise the public launcher choice and reject corrupt receipts."""
import pytest

from RL_Framework.repro.rgmz.audit import check_wire, groups
from RL_Framework.scripts.run_r2e_qwen3_14b_16gpu import train_command


def test_original_entrypoint_is_default():
    placement = dict(train_hosts=["a"], train_gpu_ids={"a": [0, 1]}, gpus_per_host=2)
    args = placement, "a", "planned.yaml", "train.jsonl", 12345
    old = train_command(*args)
    new = train_command(*args, lite=True)
    assert "RL_Framework.examples.r2e_gym_1938329" in old
    assert "RL_Framework.examples.native_lite" in new
    assert len(old) == len(new) and sum(a != b for a, b in zip(old, new)) == 1


def test_route_identity():
    tx = [(f"ready/session{lane}/{lane}/2/3/3", "144", "32") for lane in (0, 1)]
    rx = [(k, n) for k, n, _ in tx]
    check_wire(tx, rx[::-1], {3})
    for broken in (tx[:1], tx + tx, [tx[0], (tx[1][0], "144", "1")],
                   [tx[0], (tx[1][0].replace("/3/3", "/2/3"), "144", "32")]):
        with pytest.raises(ValueError):
            check_wire(broken, [(k, n) for k, n, _ in broken], {3})
    with pytest.raises(ValueError):
        check_wire(tx, rx[:1], {3})


def test_group_receipts():
    seen = set()
    record = dict(core_group_ids=list(range(12)), hybrid_group_ids={"H": list(range(12, 24))})
    assert groups(record, seen) == 12
    with pytest.raises(ValueError):
        groups(record, seen)
    record["core_group_ids"][1] = 15
    with pytest.raises(ValueError):
        groups(record, set())


def test_step_boundaries_and_worker_counts():
    from RL_Framework.repro.rgmz.audit import check_trace
    row = [(0, "step_start", 1)] + [(0, phase, 2) for _ in range(4)
                                     for phase in ("core_backward_enter", "core_backward_exit")]
    end = [(0, "before_evaluation", 3)]
    assert check_trace(row + end, {0: 23}) == [1, 3]
    for bad in (row, row + end * 2, row[1:] + end, row[:-1] + end,
                row + [(0, "before_evaluation", 0)], row + [(0, "before_evaluation", float("nan"))]):
        with pytest.raises(ValueError):
            check_trace(bad, {0: 23})


def test_episode_coverage_and_frozen_ids():
    from RL_Framework.repro.rgmz.audit import check_episodes, heldout_digest
    row = dict(stage="train", ok=True, tokens=20, start=1, end=2)
    for rows in ([], [row] * 95, [dict(row, tokens=0)] * 96, [dict(row, end=0)] * 96):
        with pytest.raises(ValueError):
            check_episodes(rows, [], 1, [1, 3])
    with pytest.raises(ValueError):
        heldout_digest(list(map(str, range(200))))


def test_baseline_requires_receipts():
    from RL_Framework.repro.rgmz.audit import check_flags
    rz = [("0", "False", "0")]
    check_flags(rz, ["1", "1"], "baseline", {0: 12})
    for bad, meta in (([], ["1", "1"]), (rz, []), (rz, ["32", "32"]),
                      ([("0", "False", "1")], ["1", "1"])):
        with pytest.raises(ValueError):
            check_flags(bad, meta, "baseline", {0: 12})


def test_lane_disagreement_at_same_count():
    from RL_Framework.repro.rgmz.audit import check_lane
    claims = [(0, dict(core_group_ids=["a"], hybrid_group_ids={"h": ["b"]}))]
    check_lane([(0, dict(core={"dp0": ["a"]}, hybrid={"h": ["b"]}))], claims)
    with pytest.raises(ValueError):
        check_lane([(0, dict(core={"dp0": ["b"]}, hybrid={"h": ["a"]}))], claims)
