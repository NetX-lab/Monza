"""Two-GPU wire check. Compare streamed gradients to native sends of the same buffers."""
import os

import torch
import torch.distributed as dist

from RL_Framework.infra.elastic.ready_transfer import ReadyTransfer
from RL_Framework.infra.sync import nccl_weight_sync as transport
from RL_Framework.tests.test_ready_transfer import Model


def main():
    store, rank, world = next(dist.rendezvous("env://"))
    assert world == 2
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    spec = transport.NcclReloadSpec(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]),
                                    world, rank, device, session_id="gradient-check",
                                    rendezvous_store=store, chunk_bytes=64)
    comm = transport._communicator(spec)
    torch.manual_seed(137)
    model = Model(device)
    torch.cuda.synchronize()
    for step in range(1, 81):
        lane = ReadyTransfer(model, (spec, comm), epoch=step//16, source=step-step%2, step=step)
        if rank == 1:
            for p in model.parameters():
                p.main_grad.zero_()
            count = (1, 4, 20)[step % 3]
            for i in range(count):
                if i == count-1:
                    lane.arm()
                model(torch.randn(2, 8, device=device)).square().mean().div(count).backward()
            store.wait([lane.key+"/grant"])
            lane.send_tail()
            native = ((str(i), p.main_grad) for i, p in enumerate(model.parameters()))
            transport.send_weights(native, spec, src=1, communicator=comm)
            store.wait([lane.key+"/ack"])
        else:
            lane.listen()
            store.set(lane.key+"/grant", b"1")
            actual = list(lane.receive())
            native = transport.receive_weights(spec, src=1, communicator=comm)
            assert len(actual) == 8 and len(lane.names) == 3
            for i, (got, (name, expected)) in enumerate(zip(actual, native, strict=True)):
                assert name == str(i) and torch.isfinite(got).all()
                torch.testing.assert_close(got, expected, rtol=0, atol=0)
            store.set(lane.key+"/ack", b"1")
            print("EXACT", step, len(actual), flush=True)
    torch.cuda.synchronize()
    print("PASS gradient transport", rank, flush=True)


if __name__ == "__main__":
    main()
