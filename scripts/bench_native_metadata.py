"""Measure the native two-rank tensor stream, including metadata and stream fences.

Run on two workers with torchrun. Requires CUDA and the project's vLLM environment.
Every measured receive is checked against all reference bytes, outside timing.
"""
import json
import os
import socket
from time import perf_counter

import torch
import torch.distributed as dist

from RL_Framework.infra.sync import nccl_weight_sync as transport


def shapes(profile):
    if profile == "small":
        return [(128,)] * 290
    # Representative dense TP2 shard, no model files or training samples required.
    layer = [(3072, 2560), (2560, 2048), (9728, 2560), (2560, 4864),
             (2560,), (2560,), (128,), (128,)]
    return [(75968, 2560)] + layer * 36 + [(2560,)]


def main():
    store, rank, world = next(dist.rendezvous("env://"))
    assert world == 2
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    spec = transport.NcclReloadSpec(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]),
                                    world, rank, device, session_id="native-benchmark",
                                    rendezvous_store=store)
    comm = transport._communicator(spec)
    print("LANE", rank, socket.gethostname(), torch.cuda.get_device_name(), flush=True)

    def barrier(key):
        store.set(f"{key}/{rank}", "1")
        store.wait([f"{key}/{1-rank}"])

    for profile in ("small", "dense"):
        gen = torch.Generator(device=device).manual_seed(528)
        reference = [(f"block.{i}.weight", torch.randn(shape, dtype=torch.bfloat16, device=device, generator=gen))
                     for i, shape in enumerate(shapes(profile))]
        nbytes = sum(t.nbytes for _, t in reference)
        orders = ((1, 8, 64, 32), (8, 32, 1, 64), (32, 64, 8, 1), (64, 1, 32, 8))
        for rep in range(-1, 8):
            for src in (rep % 2, 1 - rep % 2):
                for size in orders[(rep + 2 * src) % 4]:
                    key = f"{profile}/{rep}/{src}/{size}"
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    barrier("start/" + key)
                    start = perf_counter()
                    if rank == src:
                        count = transport.send_weights(reference, spec, communicator=comm, src=src,
                                                       metadata_batch_size=size)
                    else:
                        got = list(transport.receive_weights(spec, src=src, communicator=comm))
                        count = len(got)
                    torch.cuda.synchronize()
                    elapsed = 1000 * (perf_counter() - start)
                    peak = torch.cuda.max_memory_allocated()
                    assert count == len(reference)
                    if rank != src:
                        unequal = []
                        for (name, tensor), (label, value) in zip(got, reference, strict=True):
                            assert name == label and value.shape == tensor.shape and value.dtype == tensor.dtype
                            unequal.append((value.view(torch.uint8) != tensor.view(torch.uint8)).any())
                        assert not torch.stack(unequal).any().item()
                        del got, tensor, unequal
                    store.set("checked/" + key + f"/{rank}", json.dumps([elapsed, peak]))
                    both = [json.loads(store.get("checked/" + key + f"/{i}")) for i in range(2)]
                    if rank == 0:
                        print(json.dumps(dict(profile=profile, rep=rep, src=src, size=size, bytes=nbytes,
                                              tensors=count, worst_ms=max(x[0] for x in both),
                                              ranks=both, exact=True)), flush=True)
        del reference
    barrier("finished")
    transport.clear_communicator_cache()


if __name__ == "__main__":
    main()
