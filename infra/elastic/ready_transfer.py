"""Opt-in two-peer transfer of finalized dense gradients on an exclusive native lane."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from queue import Empty, Queue
from threading import Lock
import re

import torch

from ..sync import nccl_weight_sync as transport


class ReadyTransfer:
    """Create once per lane/epoch/update on each peer. No optimizer or scheduling policy.

    Register after the engine's accumulation hooks, just before the last backward.
    Only immutable decoder matrix gradients may leave early. The caller owns the
    lane until both streams are drained, including the normal tail handshake.
    """

    def __init__(self, model, pair, *, epoch, source, step, metadata_batch_size=1):
        if (type(metadata_batch_size) is not int or not 1 <= metadata_batch_size <=
                getattr(transport, "MAX_METADATA_BATCH", 1)):
            raise ValueError("Invalid negotiated gradient metadata batch size")
        self.metadata_batch_size = metadata_batch_size
        self.spec, self.comm = pair
        self.device = torch.device(self.spec.device)
        if (self.spec.world_size != 2 or self.spec.rank not in (0, 1)
                or not self.spec.session_id or self.spec.rendezvous_store is None
                or any(type(x) is not int or x < 0 for x in (epoch, source, step))
                or step < source):
            raise ValueError("Invalid gradient transfer identity")
        self.key = f"ready/{self.spec.session_id}/{epoch}/{source}/{step}"
        self.params = [(name, p) for name, p in model.named_parameters()
                       if getattr(p, "main_grad", None) is not None]
        self.names = {
            i: f"{i}/{name}" for i, (name, p) in enumerate(self.params)
            if re.search(r"(?:^|\.)decoder\.layers\.\d+\.", name) and p.ndim == 2
            and p.requires_grad and not getattr(p, "sequence_parallel", False)
        }
        if not self.names or any(p.main_grad.device != self.device or p.main_grad.layout != torch.strided
                                 or p.main_grad.shape != p.shape for _, p in self.params):
            raise ValueError("Expected local dense decoder gradients")
        self.future = None
        self.drained = False
        self.handles = []
        self.buffers = {}
        self.lock = Lock()
        self.pending = Queue()
        self.aborted = self.finished = False

    def _start(self, rank, work):
        if self.spec.rank != rank or self.future is not None or self.aborted:
            raise RuntimeError("Wrong lane endpoint or repeated transfer")

        def run():
            if self.device.type == "cuda":
                torch.cuda.set_device(self.device)
                with torch.cuda.stream(torch.cuda.Stream(device=self.device)):
                    work()
                    torch.cuda.current_stream().synchronize()
            else:
                work()

        pool = ThreadPoolExecutor(max_workers=1)
        def guarded():
            try:
                run()
            except BaseException:
                self.abort()
                raise

        try:
            self.future = pool.submit(guarded)
        finally:
            pool.shutdown(wait=False)

    def _validate(self, i, name, tensor):
        grad = self.params[i][1].main_grad
        if (name != f"{i}/{self.params[i][0]}" or tensor.shape != grad.shape
                or tensor.dtype != grad.dtype or tensor.device != grad.device):
            raise ValueError("Gradient name, shape, type or device mismatch")

    def listen(self):
        def receive():
            self._wait("")
            for name, tensor in transport.receive_weights(self.spec, src=1, communicator=self.comm):
                i = int(name.split("/", 1)[0])
                if i not in self.names or i in self.buffers:
                    raise ValueError("Unexpected or repeated early gradient")
                self._validate(i, name, tensor)
                self.buffers[i] = tensor
            if self.buffers.keys() != self.names.keys():
                raise ValueError("Missing early gradients")

        self._start(0, receive)

    def _detach(self):
        with self.lock:
            for _, handle in self.handles:
                handle.remove()
            self.handles.clear()

    def abort(self):
        """Permanently retire this transfer. In-flight collectives need a watchdog."""
        with self.lock:
            if self.aborted or self.finished:
                return
            self.aborted = True
        self._detach()
        self.pending.put(None)
        # Never overwrite a published grant: its matching stream must drain.
        for suffix in ("", "/tail"):
            try:
                self._signal(suffix, b"abort")
            except Exception:
                # A disconnected store cannot be used to recover the lane.
                # Preserve the caller's original failure.
                pass

    def _signal(self, suffix, value):
        store = self.spec.rendezvous_store
        key = self.key + suffix
        # The legacy TCPStore backend does not wake waiters on compare_set.
        # Every writer re-publishes the same winning decision with set.
        decision = store.compare_set(key, b"", value)
        store.set(key, decision)
        return decision

    def _publish(self, suffix):
        if self.aborted or self._signal(suffix, b"1") != b"1":
            raise RuntimeError("Aborted gradient transfer")

    def _wait(self, suffix):
        store = self.spec.rendezvous_store
        key = self.key + suffix
        store.wait([key], timedelta(seconds=180))
        marker = store.get(key)
        if marker == b"abort" or self.aborted:
            raise RuntimeError("Aborted gradient transfer")
        if marker != b"1":
            raise ValueError("Invalid gradient readiness marker")

    def _send(self, tensors):
        # The early iterator yields only immutable main_grad after its CUDA event.
        # Leave the default call signature intact for installations without M.
        opts = {} if self.metadata_batch_size == 1 else {"metadata_batch_size": self.metadata_batch_size}
        return transport.send_weights(tensors, self.spec, src=1, communicator=self.comm, **opts)

    def arm(self):
        """Call once immediately before the final dense backward on the sender."""
        if self.spec.rank != 1 or self.future is not None or self.aborted:
            raise RuntimeError("Wrong lane endpoint or repeated transfer")
        seen = set()

        def hook(i):
            def ready(*_):
                if i in seen or self.aborted:
                    raise RuntimeError("Repeated or aborted final backward")
                seen.add(i)
                event = None
                if self.device.type == "cuda":
                    event = torch.cuda.Event()
                    event.record(torch.cuda.current_stream(self.device))
                self.pending.put((i, event))
            return ready

        def send():
            first = self.pending.get(timeout=180)
            if first is None:
                raise RuntimeError("Missing final backward hooks, abort the gradient lane")

            def stream():
                item = first
                for j in range(len(self.names)):
                    if j:
                        try:
                            item = self.pending.get(timeout=180)
                        except Empty:
                            return
                    if item is None or self.aborted:
                        # End the partial stream normally so the peer gets EOF.
                        return
                    i, event = item
                    if event is not None:
                        event.synchronize()
                    yield self.names[i], self.params[i][1].main_grad.detach()

            self._publish("")
            self._send(stream())
            if self.aborted or len(seen) != len(self.names):
                raise RuntimeError("Missing final backward hooks, abort the gradient lane")

        try:
            if not torch.is_grad_enabled():
                raise RuntimeError("Arm inside grad mode")
            for i in self.names:
                p = self.params[i][1]
                acc = p.expand_as(p).grad_fn.next_functions[0][0]
                self.handles.append((acc, acc.register_hook(hook(i))))
            self._start(1, send)
        except BaseException:
            self.abort()
            raise

    def _drain(self, rank):
        if self.spec.rank != rank or self.future is None or self.drained:
            raise RuntimeError("Inactive gradient transfer")
        self.drained = True
        self.future.result(timeout=180)
        if self.aborted:
            raise RuntimeError("Aborted gradient transfer")

    def send_tail(self):
        """Call after gradient finalization and the normal receiver grant."""
        if self.spec.rank != 1 or self.future is None or self.drained:
            raise RuntimeError("Inactive gradient transfer")
        try:
            self._detach()
            self.pending.put(None)
            self._drain(1)
            tail = ((f"{i}/{name}", p.main_grad.detach()) for i, (name, p) in enumerate(self.params)
                    if i not in self.names)
            self._publish("/tail")
            self._send(tail)
            self.finished = True
        except BaseException:
            self.abort()
            raise

    def receive(self):
        """Consume fully before committing. A partial iterator is a failed transfer."""
        try:
            self._drain(0)
            self._wait("/tail")
            yield from self._ordered()
            self.finished = True
        except BaseException:
            self.abort()
            raise
        finally:
            self.buffers.clear()

    def _ordered(self):
        tail = iter(transport.receive_weights(self.spec, src=1, communicator=self.comm))
        for i in range(len(self.params)):
            if i in self.names:
                tensor = self.buffers.pop(i)
                if self.device.type == "cuda":
                    tensor.record_stream(torch.cuda.current_stream(self.device))
            else:
                item = next(tail, None)
                if item is None:
                    raise ValueError("Missing tail gradient")
                name, tensor = item
                self._validate(i, name, tensor)
            yield tensor
        if next(tail, None) is not None:
            raise ValueError("Extra tail gradient")
