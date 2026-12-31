"""Offline paired summaries. The three preset training seeds fix the t critical value."""
from pathlib import Path
from statistics import mean, stdev
import json
import hashlib
import re
import math
import sys


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


PROTOCOL = "monza.r2elite.grants.v2"
HELDOUT = "04f9a61f7deb211d8479a923359270ba30b70755b131e83eedcea7100f9b56e9"
ANON_IDS = "bf7723989c616b7d0b5c45385dbbb14b00581ad40560c3c85615c87232be6014"


def source_digest(root):
    """Hash relative names and contents in both Git checkouts and extracted snapshots."""
    files = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(p.startswith(".") or p == "__pycache__" for p in rel.parts):
            continue
        if path.suffix in {".py", ".sh", ".yaml", ".yml", ".cu", ".cpp", ".h", ".lock", ".toml", ".json"} and path.is_file():
            files.append((rel.as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()))
    check(bool(files), "empty source")
    return hashlib.sha256(json.dumps(files, separators=(",", ":")).encode()).hexdigest()


def digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


# Only the archived receipts predate runtime flags and consumed-work accounting.
ARCHIVE = {
    "0507013afe7efb64a1d61345a28099b1334d3fcb815723d4270c410c8cc9cab7": "early-v20",  # 2146831 baseline
    "ada068ac59360a4124224dc42e3a43152f830dab39518733c42645f94a6c045e": "early-v20",  # 2147085 rgmz
    "086230dbaecd7d26fb49f451d1982884184859694b9b56709235a9e2fe69b078": "early-v80",  # 2147087 rgmz
    "647f431a5f38cccba0d3c3957eb225a4d86f6bbd941574548a37e20b7c73fc12": "early-v80",  # 2147359 baseline
    "a66349618a3eaabda50178ba87c4777658f0c52278fafb40fde8c344073abea1": "early-g20",  # 2147826 rmz
    "8063b604ccd3b7818b57a1c5502bfee18b7149ef1bd40039e568b749b38731bd": "early-g20",  # 2147827 rgmz
    "13802f459f5de60c1b0ef55b10962d7a32ce44c8e4a40aaaaf19f3e679032a26": "review7-v80",  # 2151228 rgmz
    "6c18014b944d535d6ceb4abf361f5f39f712d7950c685705882823ce7818e58f": "review7-v80",  # 2151229 baseline
    "be1cf74884e31335bdc0d2c9feb7e760ff328e935e307cf888ab0099288f4590": "review7-v80",  # 2151239 rmz
    "56a60a79c7c3c8e45cff26c03a0243f7015fb77f122bec8052c00537736fb148": "review7-v80",  # 2151328 baseline
    "f34b4b1af9f87f29f0ee3565fcbbcc872b8f9b1a8684c8289333701db04ea320": "review7-v80",  # 2151329 rmz
    "3c269df886c8ae83b218060d30657fb21449353cf914af43e4b9c7f0ad90712c": "review7-v80",  # 2151428 rgmz
    "16439b691cba3e6f97a99b855ded874f8a489f1df33b2a2c8776853d6976e64d": "review7-v80",  # 2151813 rmz
    "a3b049cbd279fe482638bd1ef4e844a79e1f77247dba019aeba0eadddbe845ad": "review7-v80",  # 2151814 rgmz
    "09d498243d94e86405ef207f3fc30e4e2e65f69da2531efcd02bfa7bf1c702cc": "review7-v80",  # 2152164 baseline
}
# G is the literal MONZA_GRADIENT_READY value in both lane contracts.
ARMS = {
    "baseline": dict(R=False, M=1, Z=False, G="0"),
    "r":        dict(R=True, M=1, Z=False, G="0"),
    "rm":       dict(R=True, M=32, Z=False, G="0"),
    "rmz":      dict(R=True, M=32, Z=True, G="0"),
    "rgmz":     dict(R=True, M=32, Z=True, G="1"),
}


def check_runtime(arm, flags):
    expected = ARMS.get(arm)
    check(expected is not None and flags == expected and
          all(type(flags[k]) is type(v) for k, v in expected.items()), "arm configuration")


def check_tokens(m, prefix):
    episodes, tokens = m.get(prefix + "_episodes"), m.get(prefix + "_tokens")
    check(type(episodes) is int and type(tokens) is int and
          0 <= episodes <= tokens <= 3 * 512 * episodes, prefix + " token budget")


def check_arm(record, m, updates):
    flags = record.get("runtime")
    check_runtime(m["arm"], flags)
    delayed = {"cross", "delayed_steps", "delayed_samples", "effective", "buffer_bytes",
               "rx_minus_adam_ms", "late_after_adam", "late_both_gpu"}
    check(not any(delayed.intersection(row) for row in (record, m, *updates)), "cross-round data")
    check(all(type(m.get(k)) is int and m[k] >= 0 for k in
              ("g_steps", "g_channels", "m_records", "z_core", "z_hybrid")), "feature counts")
    check(all(type(u.get("g")) is bool and type(u.get("hybrid_groups")) is int and
              (not u["g"] or u["hybrid_groups"] > 0) for u in updates), "G ownership")
    check(m["g_channels"] == 2 * m["g_steps"] and
          (flags["G"] == "1" or m["g_steps"] == 0), "G channels")
    check(m["m_records"] == 2 * sum(u["hybrid_groups"] > 0 for u in updates), "M coverage")
    # Each active worker keeps its first backward. G keeps the last Hybrid
    # backward too. Core reports a cumulative counter, Hybrid a run total.
    previous = hybrid_limit = 0
    for u in updates:
        h, z = u["hybrid_groups"], u.get("z")
        check(0 <= h <= 24 and type(z) is int and
              0 <= z - previous <= max(0, 4 * (24 - h) - 1), "Core Z budget")
        previous = z
        if h:
            hybrid_limit += 4 * h - 1 - int(u["g"])
    check(m["z_hybrid"] <= hybrid_limit, "Hybrid Z budget")
    check(previous == m["z_core"] and
          (flags["Z"] or m["z_core"] == m["z_hybrid"] == 0), "Z skips")


def study_id(record, historical):
    if not historical:
        return record.get("source_sha256")
    frozen = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    batch = ARCHIVE.get(hashlib.sha256(frozen.encode()).hexdigest())
    check(batch is not None, "unknown historical receipt")
    return batch


def validate(record, *, historical=False):
    m, scores, updates = (record[k] for k in ("metrics", "outcomes", "updates"))
    check_tokens(m, "completed")
    if historical:
        study_id(record, historical)
    else:
        check_arm(record, m, updates)
        check_tokens(m, "consumed")
        check_tokens(m, "extra_completed")
        check(record.get("protocol") == PROTOCOL and digest(record.get("source_sha256")), "study identity")
        check(m["consumed_episodes"] == 96*m["steps"] and
              m["completed_episodes"] == m["consumed_episodes"] + m["extra_completed_episodes"] and
              m["completed_tokens"] == m["consumed_tokens"] + m["extra_completed_tokens"], "work accounting")
    check(m.get("eval_set_sha256") == HELDOUT and
          hashlib.sha256(json.dumps(sorted(scores)).encode()).hexdigest() == ANON_IDS, "frozen evaluation set")
    check(m["steps"] in (20,80) and m["seed"] in (137,138,139) and
          m["arm"] in ARMS and m["groups"] == 24*m["steps"], "cell")
    hashes = [x.get("group_sha256") for x in updates]
    check(all(map(digest, hashes)) and len(set(hashes)) == len(hashes), "group digests")
    check(all(math.isfinite(x["duration_s"]) for x in updates) and math.isfinite(m["training_s"]), "nonfinite time")
    check(len(scores) == 200 and all(0 <= x <= 1 for x in scores.values()), "scores")
    check(sum(x >= .5 for x in scores.values()) == m["passed"] and
          math.isclose(mean(scores.values()), m["reward"]), "evaluation aggregate")
    check([x["step"] for x in updates] == list(range(m["steps"])), "steps")
    check(all(x["adam"] == int(x["published"]) == x["step"]+1 and x["duration_s"] > 0 and
              0 <= x["hybrid_groups"] <= 24 for x in updates), "update")
    check(math.isclose(sum(x["duration_s"] for x in updates), m["training_s"], abs_tol=1e-5), "clock")
    check(sum(x["g"] for x in updates) == m["g_steps"] and
          sum(x["hybrid_groups"] for x in updates) == m["hybrid_groups"], "routing")
    check(m["completed_tokens"] > 0 and m["completed_episodes"] >= 96*m["steps"], "work")
    return m


def pair(a, b, *, historical=False):
    x, y = validate(a, historical=historical), validate(b, historical=historical)
    check(study_id(a, historical) == study_id(b, historical), "different study batches")
    check(x["arm"] != y["arm"], "pair identity")
    check(all(x[k] == y[k] for k in ("seed", "steps", "eval_set_sha256")), "different strata")
    l, r = a["outcomes"], b["outcomes"]
    check(l.keys() == r.keys(), "unmatched issues")
    diffs = [(r[k] >= .5) - (l[k] >= .5) for k in l]
    half = 1.959964 * stdev(diffs) / math.sqrt(len(diffs))
    return dict(seed=x["seed"], steps=x["steps"], arms=[x["arm"], y["arm"]],
                time_change_pct=100*(y["training_s"]/x["training_s"]-1),
                rate_change_pct=100*((y["completed_tokens"]/y["training_s"]) /
                                    (x["completed_tokens"]/x["training_s"])-1),
                both=sum(l[k] >= .5 and r[k] >= .5 for k in l),
                left_only=diffs.count(-1), right_only=diffs.count(1),
                difference=mean(diffs), conditional_normal_95=[mean(diffs)-half, mean(diffs)+half],
                retention_contrast=(y["passed"]-.95*x["passed"])/200)


def summarize(records, *, historical=False):
    check(len({study_id(r, historical) for r in records}) == 1, "different study batches")
    matrix = {}
    for row in records:
        m = validate(row, historical=historical)
        key = m["steps"], m["seed"]
        check(key[0] in (20, 80) and key[1] in (137, 138, 139), "unknown cell")
        arms = matrix.setdefault(key, {})
        check(m["arm"] not in arms, "duplicate arm")
        arms[m["arm"]] = row
    check(bool(matrix), "empty comparison")
    check(len({tuple(sorted(row["outcomes"])) for row in records}) == 1, "different issue sets")
    out = []
    for key, arms in sorted(matrix.items()):
        check(set(arms) == {"baseline", "rmz", "rgmz"}, f"incomplete triplet {key}")
        for i, j in (("baseline", "rmz"), ("rmz", "rgmz"), ("baseline", "rgmz")):
            out.append(pair(arms[i], arms[j], historical=historical))
    summary = []
    for n in (20, 80):
        for arms in (["baseline", "rmz"], ["rmz", "rgmz"], ["baseline", "rgmz"]):
            cells = [d for d in out if d["steps"] == n and d["arms"] == arms]
            if not cells:
                continue
            group = dict(steps=n, arms=arms, seeds=len(cells), quality_decision="exploratory")
            for k in ("time_change_pct", "rate_change_pct", "difference", "retention_contrast"):
                v = [d[k] for d in cells]
                stats = dict(mean=mean(v))
                if len(v) == 3:
                    se = stdev(v)/math.sqrt(3)
                    stats.update(sd=stdev(v), t95=[mean(v)-4.302653*se, mean(v)+4.302653*se])
                    if k == "retention_contrast" and n == 80 and arms == ["baseline", "rmz"]:
                        lower = mean(v)-2.919986*se
                        group.update(lower95=lower, quality_decision="supported" if lower > 0 else "inconclusive")
                group[k] = stats
            summary.append(group)
    return dict(pairs=out, across_seeds=summary)


if __name__ == "__main__":
    records = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    print(json.dumps(summarize(records), indent=2, allow_nan=False))
