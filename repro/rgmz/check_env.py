"""Compare this local installation and the read-only model to the measured manifest."""
import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import os
import socket
import subprocess
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""):
            h.update(block)
    return h.hexdigest()
def context(model, node=False):
    import torch
    if node:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1" or torch.cuda.device_count() != 2:
            raise SystemExit("Expected visible GPUs 0,1")
        if torch.cuda.get_device_name(0) != torch.cuda.get_device_name(1):
            raise SystemExit("GPU model mismatch within node")
    names={p.metadata['Name']:p.version for p in md.distributions() if p.metadata['Name']}
    return dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).splitlines()[0],
        packages=names,model=None if node else {p.name:sha(p) for p in sorted(model.iterdir()) if p.is_file() and p.suffix in ('.safetensors','.json','.txt')})

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--node", action="store_true")
    args = parser.parse_args()
    actual = context(args.model, args.node)
    expected = json.loads(Path(__file__).with_name("environment.json").read_text())
    if args.node:
        expected.pop("model")
    mismatch = [k for k in expected if k != "packages" and expected[k] != actual.get(k)]
    mismatch += [p for p,v in expected["packages"].items() if actual["packages"].get(p) != v]
    if mismatch:
        raise SystemExit("Environment or model mismatch " + str(mismatch))
    print("Verified", socket.gethostname(), len(expected["packages"]), "distributions and",
          len(expected.get("model", {})), "model files")
