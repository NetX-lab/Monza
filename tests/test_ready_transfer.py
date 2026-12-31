"""CPU order and corruption checks. Replace only the two-rank tensor transport."""
from dataclasses import replace
from queue import Queue
from threading import Condition
from unittest.mock import patch
import unittest

import torch
from torch import nn

from RL_Framework.infra.elastic import ready_transfer as rt


class Marker:
    def __init__(self):
        self.values = {}
        self.condition = Condition()

    def set(self, key, value):
        with self.condition:
            self.values[key] = value
            self.condition.notify_all()

    def compare_set(self, key, expected, value):
        with self.condition:
            if self.values.get(key, b"") == expected:
                self.set(key, value)
            return self.values[key]

    def check(self, keys):
        with self.condition:
            return all(key in self.values for key in keys)

    def wait(self, keys, timeout):
        with self.condition:
            if not self.condition.wait_for(lambda: self.check(keys), min(5, timeout.total_seconds())):
                raise TimeoutError("No matching ready marker")

    def get(self, key):
        return self.values[key]


class Model(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(nn.Linear(8, 8) for _ in range(3))
        self.head = nn.Linear(8, 1)
        self.to(device)
        self.accs = []
        for p in self.parameters():
            p.main_grad = torch.zeros_like(p)
            acc = p.expand_as(p).grad_fn.next_functions[0][0]

            def collect(*args, p=p):
                p.main_grad.add_(p.grad)
                p.grad = None

            self.accs.append((acc, acc.register_hook(collect)))

    def forward(self, x):
        for layer in self.decoder.layers:
            x = torch.tanh(layer(x))
        return self.head(x)


class TestReady(unittest.TestCase):
    def transfer(self, change=lambda x: x, count=4, lag=1):
        wire = Queue()

        def send(values, *args, **kwargs):
            wire.put([(k, v.clone()) for k, v in values])

        store = Marker()
        model = Model("cpu")

        def endpoint(rank):
            spec = rt.transport.NcclReloadSpec("localhost", 1234, 2, rank, "cpu",
                                               session_id="test", rendezvous_store=store)
            return rt.ReadyTransfer(model, (spec, None), step=7, source=7-lag, epoch=3)

        rx, tx = endpoint(0), endpoint(1)
        self.assertEqual(rx.key, tx.key)
        with patch.object(rt.transport, "send_weights", send), patch.object(
                rt.transport, "receive_weights", lambda *a, **kw: iter(change(wire.get(timeout=5)))):
            rx.listen()
            for i in range(count):
                if i == count-1:
                    tx.arm()
                self.assertFalse(store.check([tx.key]))
                model(torch.randn(2, 8)).square().sum().backward()
            try:
                tx.send_tail()
            except RuntimeError:
                rx.future.result(timeout=5)
                raise
            actual = list(rx.receive())
            self.assertEqual(len(tx.names), 3)
            self.assertTrue(wire.empty())
            for tensor, p in zip(actual, model.parameters(), strict=True):
                torch.testing.assert_close(tensor, p.main_grad, rtol=0, atol=0)
            self.assertRaises(RuntimeError, tx.send_tail)
            self.assertRaises(RuntimeError, lambda: list(rx.receive()))

    def test_exact(self):
        for count in (1, 4, 20):
            for lag in (0, 1):
                self.transfer(lambda rows: rows[::-1] if len(rows)==3 else rows, count, lag)

    def test_missing_final_backward(self):
        model = Model("cpu")
        spec = rt.transport.NcclReloadSpec("localhost", 1234, 2, 1, "cpu", session_id="test",
                                           rendezvous_store=Marker())
        tx = rt.ReadyTransfer(model, (spec, None), step=7, source=6, epoch=3)
        with patch.object(rt.transport, "send_weights", lambda values, *a, **kw: list(values)):
            tx.arm()
            with self.assertRaisesRegex(RuntimeError, "Missing final backward"):
                tx.send_tail()
        self.assertFalse(tx.handles)
        self.assertEqual(spec.rendezvous_store.get(tx.key), b"abort")
        self.assertRaises(RuntimeError, tx.arm)

    def test_abort_retires_both_ends(self):
        for stage in ("before", "partial", "after", "peer"):
            with self.subTest(stage=stage):
                model, store, wire = Model("cpu"), Marker(), Queue()
                spec = rt.transport.NcclReloadSpec("localhost", 1234, 2, 1, "cpu",
                                                   session_id="test", rendezvous_store=store)
                tx, rx = [rt.ReadyTransfer(model, (replace(spec, rank=rank), None),
                                           step=7, source=6, epoch=3) for rank in (1, 0)]

                def send(values, *args, **kwargs):
                    wire.put(list(values))

                with patch.object(rt.transport, "send_weights", send), patch.object(
                        rt.transport, "receive_weights", lambda *a, **kw: iter(wire.get(timeout=3))):
                    if stage == "peer":
                        rx.abort()
                    else:
                        rx.listen()
                    tx.arm()
                    if stage == "partial":
                        model.decoder.layers[0](torch.randn(2, 8)).sum().backward()
                        store.wait([tx.key], rt.timedelta(seconds=3))
                    if stage in ("after", "peer"):
                        model(torch.randn(2, 8)).sum().backward()
                        if stage == "after":
                            tx.future.result(timeout=3)
                            rx.future.result(timeout=3)
                    if stage != "peer":
                        tx.abort()
                        tx.abort()
                        with self.assertRaises((RuntimeError, ValueError)):
                            list(rx.receive())
                        self.assertTrue(rx.future.done())
                        self.assertFalse(rx.buffers)
                    if stage != "after":
                        with self.assertRaises(RuntimeError):
                            tx.future.result(timeout=3)
                    self.assertTrue(tx.aborted and rx.aborted)
                    self.assertFalse(tx.handles)
                    self.assertEqual(store.get(tx.key + "/tail"), b"abort")
                    self.assertTrue(wire.empty())
                    self.assertRaises(RuntimeError, tx.arm)
                    self.assertRaises(RuntimeError, tx.send_tail)
                    model(torch.randn(2, 8)).sum().backward()

    def test_legacy_tcpstore_notifies_waiters(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        dist = torch.distributed
        timeout = rt.timedelta(seconds=5)
        # Give the two peers time to connect on shared CI hosts. Keep the
        # notification deadline independent of rendezvous startup.
        connect = rt.timedelta(seconds=30)
        server = dist.TCPStore("127.0.0.1", 0, 2, True, connect,
                               wait_for_workers=False, use_libuv=False)
        client = dist.TCPStore("127.0.0.1", server.port, 2, False, connect, use_libuv=False)
        spec = rt.transport.NcclReloadSpec("localhost", 1234, 2, 1, "cpu",
                                           session_id="test", rendezvous_store=client)
        with ThreadPoolExecutor(1) as pool:
            for step, fail in enumerate((False, True)):
                tx = rt.ReadyTransfer(Model("cpu"), (spec, None), step=step, source=0, epoch=3)
                waiting = Event()

                def read():
                    waiting.set()
                    server.wait([tx.key], timeout)
                    return server.get(tx.key)

                result = pool.submit(read)
                self.assertTrue(waiting.wait(2))
                if fail:
                    tx.abort()
                else:
                    tx._publish("")
                    tx.abort()
                self.assertEqual(result.result(timeout=6), b"abort" if fail else b"1")
                self.assertEqual(server.get(tx.key + "/tail"), b"abort")

    def test_transport_failure_detaches_hooks(self):
        model = Model("cpu")
        spec = rt.transport.NcclReloadSpec("localhost", 1234, 2, 1, "cpu",
                                           session_id="test", rendezvous_store=Marker())
        tx = rt.ReadyTransfer(model, (spec, None), step=7, source=6, epoch=3)
        with patch.object(rt.transport, "send_weights", side_effect=ConnectionError("peer gone")):
            tx.arm()
            model.decoder.layers[0](torch.randn(2, 8)).sum().backward()
            with self.assertRaisesRegex(ConnectionError, "peer gone"):
                tx.future.result(timeout=3)
        self.assertTrue(tx.aborted)
        self.assertFalse(tx.handles)
        self.assertEqual(spec.rendezvous_store.get(tx.key + "/tail"), b"abort")

    def test_identity(self):
        model = Model("cpu")
        spec = rt.transport.NcclReloadSpec("localhost", 1234, 2, 0, "cpu", session_id="test",
                                           rendezvous_store=Marker())
        for bad in (dict(world_size=3), dict(session_id=""), dict(rendezvous_store=None)):
            self.assertRaises(ValueError, rt.ReadyTransfer, model, (replace(spec, **bad), None),
                              step=7, source=6, epoch=3)
        for step, source, epoch in ((6, 7, 3), (7, 6, -1), (7, True, 3)):
            self.assertRaises(ValueError, rt.ReadyTransfer, model, (spec, None),
                              step=step, source=source, epoch=epoch)
        rx = rt.ReadyTransfer(model, (spec, None), step=7, source=6, epoch=3)
        self.assertRaises(RuntimeError, rx.arm)
        spec.rendezvous_store.set(rx.key, b"wrong")
        rx.listen()
        self.assertRaisesRegex(ValueError, "readiness marker", lambda: list(rx.receive()))

    def test_missing_marker(self):
        store = Marker()
        store.set("other/session", b"1")
        spec = rt.transport.NcclReloadSpec("localhost", 1234, 2, 0, "cpu",
                                           session_id="test", rendezvous_store=store)
        rx = rt.ReadyTransfer(Model("cpu"), (spec, None), step=7, source=6, epoch=3)
        rx.listen()
        self.assertRaises(TimeoutError, lambda: list(rx.receive()))

    def test_bad_payload(self):
        for corrupt in (lambda rows: rows[:-1], lambda rows: rows + rows[:1],
                        lambda rows: rows if len(rows)==3 else rows[::-1],
                        lambda rows: [(n, v.double()) for n, v in rows]):
            self.assertRaises(ValueError, self.transfer, corrupt)


if __name__ == "__main__":
    unittest.main()
