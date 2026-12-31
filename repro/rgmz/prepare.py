"""Verify the exact R2E-Gym Lite split in memory or write a new copy explicitly."""
from pathlib import Path
import argparse
import hashlib
import json

PARTS = (
    "ccd46fe6726e4d08b865427a92452f1e3e8ac2217db350dad315921435775655",
    "f1fc324c10673983bc2716863959084660b9ac50f9026bb1c25a334aa4615c19",
)
SPLITS = (
    "388f45676f43ccfa4bad2d9caa7ffe9f20def30d25ca7d006e07eeaa21b52072",
    "4b3f7e0c19bb998e235d15d78c943a755a33632cd3b6f61ec7782de2a673c1a6",
)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def build(data):
    import pyarrow.parquet as pq

    records = {}
    columns = ["repo_name", "commit_hash", "prompt", "problem_statement",
               "expected_output_json", "modified_files", "docker_image"]
    for i, digest in enumerate(PARTS):
        path = data / f"dev_100pr_v1-{i:05d}-of-00002.parquet"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected source shard {i}")
        for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=32):
            for row in batch.to_pylist():
                key = row["repo_name"] + ":" + row["commit_hash"]
                if key in records:
                    raise ValueError("Duplicate repository/commit")
                issue = row.pop("problem_statement").strip()
                row.update(task_id=key, prompt_id=key, task_text=issue, target_issue=issue)
                records[key] = encode(row) + b"\n"
    keys = sorted(records, key=lambda k: (hashlib.sha256(encode([42, k])).digest(), k))
    if len(keys) != 1000:
        raise ValueError("Expected 1000 unique issues")
    for name, subset, expected in zip(("train", "test"), (keys[:800], keys[800:]), SPLITS):
        payload = b"".join(records[k] for k in subset)
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected:
            raise ValueError(f"Wrong {name} digest {actual}")
        print(name, len(subset), actual)
        yield name, payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, help="New directory only. Omit to verify in memory.")
    args = parser.parse_args()
    results = list(build(args.data))
    if args.output:
        args.output.mkdir()
        for name, payload in results:
            with (args.output / (name + ".jsonl")).open("xb") as f:
                f.write(payload)
