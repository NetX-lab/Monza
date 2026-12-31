# Stream finalized gradients from a held Hybrid

Set `MONZA_GRADIENT_READY=1` on the Core launch with matching code on all workers.
The default is 0. Use one Core replica, one explicitly bound native NCCL
waterlevel loan and a dense decoder with stable main gradients. Leave it off
for other layouts. The existing claim policy chooses the winner first. Only a
Hybrid receiving the last global group gets a private final-grant marker.
Core winners follow the ordinary path. No new optimizer update is introduced.

For an eligible grant, Core starts its listener when the assignments close.
The Hybrid arms its hooks before the last backward. The normal gradient
control path still owns the tail grant, validation and acknowledgment.
With metadata batching both streams inherit the negotiated size. With
neutral-backward skipping, the marked final microbatch must run backward
even if its policy gradient is zero. See the additional integration test
in the combined tree. Endpoints must run the same protocol version.

Run `pytest -q tests/test_ready_transfer.py tests/test_streamed_ready.py`
from a checkout importable as `RL_Framework`.


# Early gradient transport on a native lane

This explicit API leaves the default trainer, worker protocol, configuration
and optimizer untouched. It requires a private installed two-peer lane,
a unique (session, epoch, source, step) and identical named parameter order
on both peers. The scheduler still owns membership and version validation.

On Core construct `ReadyTransfer(model, pair, epoch=..., source=..., step=...)`
and call `listen()` before dispatch. On Hybrid construct its peer and call
`arm()` immediately before the last backward, after registering the engine's
accumulation hooks. Decoder matrices are sent after AccumulateGrad and
a CUDA event. Call `send_tail()` after finalization and the receiver grant.
Core consumes `receive()` fully in parameter order. Release the lane only
after the caller's usual acknowledgement. Abort the lane on error.

Use a single dense module with stable, untied main_grad buffers, no later
writes or reductions on the selected matrices and one hook per selected
parameter in the last backward. Exclude gradient scaling or clipping before
handoff, sharding, expert routing and skipped final backwards. The primitive
uses a PyTorch autograd graph detail. Revalidate hook order after upgrades.
It can retain one extra copy of the eligible gradients on the receiver.

Run `pytest -q tests/test_ready_transfer.py` for simulated transport.
With the project importable as `RL_Framework`, run
`torchrun --standalone --nproc-per-node=2 scripts/check_gradient_wire.py`
for a two-GPU exact comparison against the native transport on identical
synthetic main_grad buffers. Neither test measures end-to-end speed.

If the last microbatch may be skipped, disable that skip before arming or
use the ordinary transport for the entire update on both peers. Calling
`send_tail()` with missing final hooks fails the sender. Both endpoints require
a store supporting compare_set, distinct clients and the same protocol revision.
The sender publishes separate early and tail markers. On any external failure
(including backward or finalization), call abort() in the exception handler.
It removes hooks, releases a queued producer, marks unopened stages failed
and permanently retires the object. A partial stream ends without a valid tail.
Discard every partial result. Never acknowledge, optimize or reuse a failed lane.
A disconnected store, killed peer or collective already in flight still needs a
process supervisor. Store waits are bounded at 180 seconds. Never retry on
the same identity or reuse gradient memory while a producer is still active.
