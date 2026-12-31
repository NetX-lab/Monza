# Carry one Hybrid gradient across a streamed update

Call `enable_cross_round(trainer)` on both Core ranks after setup and before the first training step. Use a fresh dense decoupled GRPO run with one TP2 Core, a single TP2 waterlevel loan, 24 groups of four, NCCL gradient delivery, one PPO epoch and publication every step. Keep gradient-ready transfer disabled. Use the existing two-rank Gloo control group, or create one on both Core ranks during setup.

```python
from datetime import timedelta
import torch.distributed as dist
from RL_Framework.infra.elastic import enable_cross_round

if trainer.control is None:
    trainer.control = dist.new_group(backend="gloo", timeout=timedelta(hours=2))
enable_cross_round(trainer)
```

The original grant loop keeps feeding complete groups to the first available replica. At assignment closure the Core lanes exchange the owner, epoch, count, previous carry and readiness. If either lane lacks a payload header and Hybrid owns at most 48 samples, the entire Hybrid contribution moves to the next update. Larger contributions and the final update take the synchronous path.

Both producers normalize by 96. A step applies the current work less its deferred samples plus the prior carry. Rescale once by 96 divided by that effective count before clipping and Adam. Each source contribution is used once. A delayed gradient still reflects the source policy. The effective batch size varies and the result can differ from synchronous Adam.

Core receives into a reusable device buffer on a separate stream. Both TP lanes must confirm receipt before a loan can end. On the first loan, publication waits for POST to register the borrowed services. A later retained loan can start draining the remaining services before the transfer finishes when the grant, physical owners and published availability match. Restores, rollbacks, evaluation and layout changes use the normal publication boundary. The existing planner still controls returns and the subsequent export. The previous gradient is independent of the worker that produced it. A failed transfer ends the run. Restart from the initial archive.

One full extra gradient shard per Core lane is needed. At 2,011,332,096 BF16 elements this is 3.75 GiB before temporary allocations. Inspect `cross_ledger` for the source step, effective count, delayed count, readiness votes, receipt timing and allocated buffer size. The ledger records ownership at the optimizer boundary. The receipt acknowledges delivery. The next ledger records application.
