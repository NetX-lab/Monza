"""Validate the saved evidence of one 4 x TP2 allocation, without model weights."""
import argparse
if __package__:
    from .report import PROTOCOL, check_runtime, source_digest, validate
else:
    from report import PROTOCOL, check_runtime, source_digest, validate
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_wire(sent, received, active):
    keys = [k for k, count, batch in sent]
    require(all(int(count) == 144 and int(batch) == 32 for _, count, batch in sent), "gradient batch")
    require(len(set(keys)) == len(keys), "repeated send")
    require(Counter((k, n) for k, n, _ in sent) == Counter(received), "unpaired gradients")
    require(Counter(int(k.rsplit("/", 1)[1]) for k in keys) == Counter({s: 2 for s in active}),
            "expected two channels per active step")
    for k in keys:
        lane, epoch, source, step = map(int, k.rsplit("/", 4)[1:])
        require(source == step and epoch >= 0 and lane in (0, 1), "wire version")
    require(len({(int(k.split("/")[-4]), int(k.split("/")[-1])) for k in keys}) == len(keys),
            "duplicate tensor parallel lane")


def groups(d, seen):
    core = d["core_group_ids"]
    hybrid = [x for owners in d["hybrid_group_ids"].values() for x in owners]
    ids = core + hybrid
    require(len(ids) == len(set(ids)) == 24 and not seen.intersection(ids), "group ownership")
    seen.update(ids)
    return len(hybrid)


HELDOUT = "04f9a61f7deb211d8479a923359270ba30b70755b131e83eedcea7100f9b56e9"


def check_trace(trace, counts):
    n = len(counts)
    starts = [(i, t) for i, phase, t in trace if phase == "step_start"]
    ends = [(i, t) for i, phase, t in trace if phase == "before_evaluation"]
    require([i for i, _ in starts] == list(range(n)) and len(ends) == 1 and
            ends[0][0] == n - 1, "training boundaries")
    times = [t for _, _, t in trace]
    require(all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in times)
            and times == sorted(times), "invalid monotonic clock")
    bounds = [t for _, t in starts + ends]
    require(all(a < b for a, b in zip(bounds, bounds[1:])), "training duration")
    for i in range(n):
        ops = [(p, t) for s, p, t in trace if s == i and p.startswith("core_backward_")]
        require([p for p, _ in ops] == ["core_backward_enter", "core_backward_exit"] * (4*(24-counts[i]))
                and all(bounds[i] <= t <= bounds[i+1] for _, t in ops), "Core ownership")
    return bounds


def heldout_digest(ids):
    digest = hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()
    require(digest == HELDOUT, "wrong frozen evaluation set")
    return digest


def training_work(completed, n, bounds, *, trace=None, claims=None):
    # Old traces identify completions, but only new traces bind them to grants.
    strict = claims is not None
    seen = set()
    by_group = {}
    if trace is not None:
        exports = [(i, t) for i, phase, t in trace if phase == "weight_sync_export_done"]
        # The last synchronous publication serves evaluation only.
        require([i for i, _ in exports] == list(range(n - 1)), "export sequence")
        published = [bounds[0]] + [t for _, t in exports]
    else:
        published = bounds
    for x in completed:
        version, revision, idx = (x.get(k) for k in ("version", "revision", "index"))
        require(all(type(v) is int for v in (version, revision, idx)) and
                0 <= version <= revision < n and 0 <= idx < 4, "sample version or index")
        prompt = x.get("prompt_hash")
        require(isinstance(prompt, str) and re.fullmatch("[a-f0-9]{64}", prompt), "prompt digest")
        turns = x.get("turns")
        require(type(turns) is int and 1 <= turns <= 3 and x["tokens"] <= 512 * turns, "turns or tokens")
        gens = [e for e in x.get("events", []) if e[0] == "generate"]
        require(len(gens) == turns and all(len(e) == 4 and type(e[3]) is int and
                revision <= e[3] < n and x["start"] <= e[1] <= e[2] <= x["end"] and
                published[e[3]] <= e[2] for e in gens) and min(e[3] for e in gens) == revision,
                "turn revision or clock")
        if strict:
            task = x.get("task_id")
            require(type(task) is int and task >= 0 and task % 4 == idx, "request identity")
            epoch, sample = divmod(task // 4, 800)
            group = f"dp0:epoch{epoch}:sample{sample}"
            require(x.get("group_id") == group, "request group")
            by_group.setdefault(group, []).append(x)
            key = task
        else:
            key = (prompt, version, idx, x["start"])
        require(key not in seen, "duplicate training completion")
        seen.add(key)
    if not strict:
        return
    consumed = []
    assigned = set()
    collected = {i: t for i, phase, t in trace if phase == "collect_batch_done"}
    require(set(collected) == set(range(n)), "collection sequence")
    for step, claim in claims:
        groups = claim["core_group_ids"] + [g for ids in claim["hybrid_group_ids"].values() for g in ids]
        for group in groups:
            rows = by_group.get(group, [])
            require(group not in assigned and len(rows) == 4 and
                    {x["index"] for x in rows} == set(range(4)) and
                    len({x["prompt_hash"] for x in rows}) == 1 and
                    all(x["revision"] <= step and x["end"] <= collected[step] for x in rows),
                    "consumed group or revision")
            assigned.add(group)
            consumed.extend(rows)
    require(len(consumed) == 96*n, "consumed samples")
    used = sum(x["tokens"] for x in consumed)
    return dict(consumed_episodes=len(consumed), consumed_tokens=used,
                extra_completed_episodes=len(completed)-len(consumed),
                extra_completed_tokens=sum(x["tokens"] for x in completed)-used)


def check_episodes(episodes, answers, n, bounds, *, trace=None, claims=None, totals=None, review7=False):
    require(review7 or (trace is not None and claims is not None), "missing grant identity")
    valid = []
    for row in episodes:
        require(row["stage"] in ("train", "eval") and type(row["ok"]) is bool and
                math.isfinite(row["start"]) and math.isfinite(row["end"]) and
                0 <= row["start"] < row["end"], "episode timing")
        if row["ok"]:
            require(type(row["tokens"]) is int and row["tokens"] > 0, "episode tokens")
            valid.append(row)
    completed = [x for x in valid if x["stage"] == "train" and bounds[0] <= x["end"] <= bounds[-1]]
    require(len(completed) >= 96*n, "insufficient training completions")
    work = training_work(completed, n, bounds, trace=trace, claims=claims)
    if work is not None and totals is not None:
        totals.update(work)
    actual = Counter((x["prompt_hash"], x["revision"], x["tokens"], x["turns"])
                     for x in valid if x["stage"] == "eval" and x["start"] >= bounds[-1])
    expected = Counter((hashlib.sha256(str(r["prompt_id"]).encode()).hexdigest(), n,
                        r["generated_tokens"], r["turns"]) for r in answers)
    require(actual == expected and sum(x["stage"] == "eval" for x in episodes) == len(answers),
            "unmatched evaluation episodes")
    return completed


def check_flags(rz, meta, arm, counts):
    require([(int(i), flag) for i, flag, _ in rz] ==
            [(i, str(arm != "baseline")) for i in range(len(counts))], "anchor path")
    skips = [int(k) for _, _, k in rz]
    require(skips == sorted(skips) and (arm in ("rmz", "rgmz") or not any(skips)), "Z path")
    require([int(x) for x in meta] == [1 if arm in ("baseline", "r") else 32] *
            (2 * sum(bool(v) for v in counts.values())), "M framing")


def hybrid_skips(worker, counts, arm):
    rows = re.findall(r"\[LiteZ\] (\d+) (\d+) (\d+)", worker)
    by_lane = {(int(i), int(rank)): int(value) for i, rank, value in rows}
    expected = {(i, rank) for i, count in counts.items() if count for rank in (0, 1)}
    require(len(rows) == len(by_lane) and by_lane.keys() == expected, "Hybrid Z coverage")
    for i, rank in expected:
        require(by_lane[i, 0] == by_lane[i, 1] < 4 * counts[i], "Hybrid Z lanes")
    total = sum(v for (i, rank), v in by_lane.items() if rank == 0)
    require(not total or arm in ("rmz", "rgmz"), "unexpected Hybrid Z skip")
    return total


def check_lane(records, claims):
    require([(i, d["core"], d["hybrid"]) for i, d in records] ==
            [(i, {"dp0": d["core_group_ids"]}, d["hybrid_group_ids"]) for i, d in claims],
            "TP ownership mismatch")


def read_run(directory, arm, n, seed=137, receipt=None, *, review7=False):
    root = Path(directory)
    logs = root / "logs" if (root / "logs").is_dir() else root
    phases = root / "phases" if (root / "phases").is_dir() else root
    workers = root / "hybrid" if (root / "hybrid").is_dir() else root
    text = (root / "train.log").read_text()
    worker = "\n".join(p.read_text() for p in workers.glob("*.controller.log"))
    pub = re.findall(r"Direct NCCL rollout refresh complete: version=(\d+)", text)
    require(list(map(int, pub)) == list(range(n + 1)), "publication sequence")
    steps = [json.loads(x.split("[NativeStep] ", 1)[1]) for x in text.splitlines() if "[NativeStep] " in x]
    require([(s["step"], s["adam"], s["n"]) for s in steps] == [(i, i+1, 96) for i in range(n)], "updates")
    seen, counts = set(), {}
    identity = {} if review7 else dict(protocol=PROTOCOL, source_sha256=source_digest(Path(__file__).resolve().parents[2]))
    for rank in range(2):
        records = [json.loads(s) for s in (phases / f"phase_trace_rank{rank}.jsonl").read_text().splitlines()]
        require(all(x["rank"] == rank and x["world_size"] == 2 for x in records
                    if x["event"] == "phase_span"), "phase identity")
        contract = json.loads((logs / f"lite-contract{rank}.json").read_text())
        runtime = {k: contract.pop(k, None) for k in ("R", "M", "Z", "G")}
        check_runtime(arm, runtime)
        require(contract == dict(**identity, rank=rank, seed=seed, steps=n), "runtime identity")

        def events(key):
            return [(x["step"], x["details"]) for x in records
                    if x["event"] == "phase_span" and x["phase"] == key]
        require([(i, d["optimizer_revision"]) for i, d in events("adam_committed")] ==
                [(i, i+1) for i in range(n)], "Adam sequence")
        if rank == 0:
            claims = events("held_group_claims")
            for i, d in claims:
                require(d["core_group_ids_by_replica"] == {"dp0": d["core_group_ids"]}, "Core map")
                require(i not in counts, "duplicate claim")
                counts[i] = groups(d, seen)
            require(set(counts) == set(range(n)), "missing claims")
        check_lane(events("lite_lane_claims"), claims)
        merged = events("hybrid_gradients_merged")
        identities = [(i, d["replica_id"], d["membership_epoch"]) for i, d in merged]
        if rank == 0:
            owners = identities
        require(owners == identities and all(list(claims[i][1]["hybrid_group_ids"]) == [who]
                                             for i, who, _ in identities), "TP membership")
        lane_trace = json.loads((logs / f"native-rank{rank}.json").read_text())
        lane_bounds = check_trace(lane_trace, counts)
        if rank == 0:
            trace, bounds = lane_trace, lane_bounds
        require([(i, d["sample_count"]) for i, d in merged] ==
                [(i, 4*counts[i]) for i in range(n) if counts[i]], "Hybrid ownership")
        require(all(d["global_sample_count"] == 96 and d["state_version"] == i
                    and d["tensor_parallel_rank"] == rank for i, d in merged), "merge metadata")
    routes = re.findall(r"\[G-route\] (\d+) (\S+) hybrid_groups (\d+)", text)
    require([(int(i), int(k)) for i, _, k in routes] ==
            (sorted(counts.items()) if arm == "rgmz" else []), "G routes")
    active = {int(i) for i, who, _ in routes if who != "None"}
    sent = re.findall(r"\[G-sent\] (\S+) (\d+) batch=(\d+)", worker)
    received = re.findall(r"\[G-received\] (\S+) (\d+)", text)
    check_wire(sent, received, active)
    by_step = {i: (who, epoch) for i, who, epoch in owners}
    require(all(who == "None" or by_step.get(int(i), (None,))[0] == who for i, who, _ in routes),
            "unknown G worker")
    for key, _, _ in sent:
        epoch, _, step = map(int, key.rsplit("/", 3)[1:])
        require(by_step[step][1] == epoch, "G membership epoch")
    rz = re.findall(r"\[RZ\] (\d+) (True|False) (\d+)", text)
    meta = re.findall(r"\[M-negotiated\] (\d+)", worker)
    check_flags(rz, meta, arm, counts)
    start, end = bounds[0], bounds[-1]
    early = 0
    for i in range(n):
        first = {}
        for step, phase, t in trace:
            if step == i:
                first.setdefault(phase, t)
        early += first["core_backward_exit"] < first["collect_batch_done"]
    ev = json.loads((logs / "native-eval.json").read_text())
    answers = ev["eval_records"]
    ids = sorted(str(r["prompt_id"]) for r in answers)
    require(ev["optimizer_revision"] == n and not ev["eval_failures"] and
            ev["eval_samples"] == len(answers) == len(set(ids)) == 200, "evaluation coverage")
    require(all(r["optimizer_revision"] == n and 0 <= r["reward"] <= 1 for r in answers), "evaluation values")
    passed = sum(r["reward"] >= .5 for r in answers)
    reward = sum(r["reward"] for r in answers)/200
    require(math.isclose(reward, ev["eval_reward_mean"]) and math.isclose(passed/200, ev["eval_accuracy"]),
            "evaluation totals")
    episodes = [json.loads(x) for x in (logs / "lite-rank0.jsonl").read_text().splitlines()]
    eval_digest = heldout_digest(ids)
    totals = {} if review7 else {"z_hybrid": hybrid_skips(worker, counts, arm)}
    completed = check_episodes(episodes, answers, n, bounds, trace=trace,
                               claims=None if review7 else claims, totals=totals, review7=review7)
    result = dict(seed=seed, arm=arm, steps=n, training_s=end-start, groups=len(seen), hybrid_groups=sum(counts.values()),
                early_core_returns=early, loans=sum("withdrawn_monotonic" in s["loan"] for s in steps),
                held=sum("held_from_step" in s["loan"] for s in steps),
                returns=sum(bool(s["loan"].get("returned_targets")) for s in steps),
                g_steps=len(active), g_channels=len(sent), m_records=len(meta),
                z_core=int(rz[-1][2]) if rz else None, completed_episodes=len(completed),
                completed_tokens=sum(x["tokens"] for x in completed),
                retry=text.count("Retrying completion once"), fresh_retry=text.count("Final seeded completion retry"),
                eval_set_sha256=eval_digest, passed=passed, reward=reward, **totals)
    if receipt is not None:
        outcomes = {hashlib.sha256(str(r["prompt_id"]).encode()).hexdigest(): r["reward"] for r in answers}
        updates = [dict(step=i, adam=i+1, duration_s=bounds[i+1]-bounds[i], hybrid_groups=counts[i],
                        g=i in active, z=int(rz[i][2]), published=pub[i+1],
                        group_sha256=hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest())
                   for i, d in claims]
        record = dict(**identity, metrics=result, outcomes=outcomes, updates=updates)
        if not review7:
            record["runtime"] = runtime  # Both lanes matched the same configuration.
        validate(record, historical=review7)
        with Path(receipt).open("x") as f:
            json.dump(record, f, sort_keys=True, allow_nan=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("arm", choices=("baseline", "r", "rm", "rmz", "rgmz"))
    parser.add_argument("steps", type=int, choices=(20, 80))
    parser.add_argument("seed", type=int, choices=(137, 138, 139))
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(read_run(args.directory, args.arm, args.steps, args.seed, args.receipt), indent=2, allow_nan=False))
