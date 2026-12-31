from __future__ import annotations

import asyncio
import hashlib
import threading
from typing import Dict, List, Optional, Tuple

import pytest
import torch
from hivemind import MSGPackSerializer, PeerID, deserialize_torch_tensor, serialize_torch_tensor
from hivemind.dht.node import Blacklist
from hivemind.moe.client.remote_expert_worker import RemoteExpertWorker
from hivemind.proto import runtime_pb2
from hivemind.utils.tensor_descr import BatchTensorDescriptor

from petals.client.config import ClientConfig
from petals.client.inference_session import InferenceSession, _ServerInferenceSession
from petals.client.routing.sequence_info import RemoteSequenceInfo
from petals.client.routing.sequence_manager import RemoteSequenceManager, SequenceManagerState
from petals.client.routing.spending_policy import NoSpendingPolicy
from petals.data_structures import CHAIN_DELIMITER, UID_DELIMITER, RemoteModuleInfo, RemoteSpanInfo, ServerInfo, ServerState
from petals.utils.misc import is_dummy
from petals.utils.packaging import unpack_args_kwargs


def _make_peer_id(label: str) -> PeerID:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return PeerID(b"\x12\x20" + digest)


class _DummyPingAggregator:
    def to_dict(self) -> Dict[PeerID, float]:
        return {}

    def ping(self, peer_ids, wait_timeout=None) -> None:
        return None


class _DummyUpdateThread:
    def __init__(self) -> None:
        self.ready = threading.Event()
        self.ready.set()
        self.trigger = threading.Event()

    def is_alive(self) -> bool:
        return True

    def start(self) -> None:
        return None

    def shutdown(self, timeout: Optional[float] = None) -> None:
        return None


class _StatefulBlockSet:
    """Deterministic causal stateful blocks so any KV cache desync changes outputs."""

    def __init__(self, num_blocks: int, hidden_size: int) -> None:
        gen = torch.Generator().manual_seed(1234)
        self.weights = [
            torch.randn(hidden_size, hidden_size, generator=gen, dtype=torch.float32) * 0.1
            for _ in range(num_blocks)
        ]

    def run_reference(self, inputs: torch.Tensor, start: int = 0, end: Optional[int] = None) -> torch.Tensor:
        if end is None:
            end = len(self.weights)
        x = inputs.clone()
        seq_len = x.shape[1]
        for b in range(start, end):
            w = self.weights[b]
            out = torch.empty_like(x)
            for t in range(seq_len):
                ctx_mean = x[:, : t + 1, :].mean(dim=1)
                out[:, t, :] = x[:, t, :] + 0.1 * (ctx_mean @ w)
            x = out
        return x


class _FakeServerSpec:
    def __init__(
        self,
        label: str,
        start: int,
        end: int,
        *,
        inference_rps: float = 100.0,
        fail_on_connect: bool = False,
        fail_on_step_calls: Optional[set[int]] = None,
    ) -> None:
        self.label = label
        self.peer_id = _make_peer_id(label)
        self.start = start
        self.end = end
        self.inference_rps = inference_rps
        self.fail_on_connect = fail_on_connect
        self.fail_on_step_calls = set(fail_on_step_calls or ())
        self.step_calls = 0
        self.recorded_requests: List[dict] = []


class _FakeOutputStream:
    def __init__(self, queue: asyncio.Queue) -> None:
        self._queue = queue

    def __aiter__(self):
        return self

    async def __anext__(self) -> runtime_pb2.ExpertResponse:
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        if isinstance(item, BaseException):
            raise item
        return item


class _FakeServerRuntime:
    """In-memory mock of server-side iterate_rpc_inference state machine."""

    def __init__(
        self,
        spec: _FakeServerSpec,
        block_set: _StatefulBlockSet,
        span: RemoteSpanInfo,
        max_length: int,
    ) -> None:
        self.spec = spec
        self.block_set = block_set
        self.span = span
        self.max_length = max_length
        self.prefix_length = 0
        self.caches: Dict[int, torch.Tensor] = {}

    def process(self, req: runtime_pb2.ExpertRequest) -> runtime_pb2.ExpertResponse:
        self.spec.step_calls += 1
        meta = MSGPackSerializer.loads(req.metadata) if req.metadata else {}
        start_from_position = meta.get("start_from_position")

        flat_tensors = tuple(deserialize_torch_tensor(t) for t in req.tensors)
        args_structure = meta.get("args_structure")
        if args_structure is not None:
            flat_tensors, _ = unpack_args_kwargs(flat_tensors, args_structure)
        hidden_states, _prompts, hypo_ids, *_ = flat_tensors

        self.spec.recorded_requests.append(
            {
                "call_no": self.spec.step_calls,
                "span": (self.span.start, self.span.end),
                "seq_len": int(hidden_states.shape[1]),
                "start_from_position": start_from_position,
                "prefix_before": self.prefix_length,
            }
        )

        if self.spec.step_calls in self.spec.fail_on_step_calls:
            raise RuntimeError(f"Injected failure on {self.spec.label} call {self.spec.step_calls}")

        if start_from_position is not None:
            assert self.prefix_length >= start_from_position, (
                f"prefix_length={self.prefix_length}, start_from_position={start_from_position}"
            )
            self.prefix_length = start_from_position

        batch_size, length_increment, hidden_size = hidden_states.shape
        assert self.prefix_length + length_increment <= self.max_length

        out = hidden_states.clone()
        if out.numel() > 0:
            for b in range(self.span.start, self.span.end):
                if b not in self.caches:
                    self.caches[b] = torch.zeros(batch_size, self.max_length, hidden_size, dtype=torch.float32)
                if not is_dummy(hypo_ids):
                    self.caches[b] = self.caches[b][hypo_ids]
                cache = self.caches[b]
                cache[:, self.prefix_length : self.prefix_length + length_increment, :] = out
                w = self.block_set.weights[b]
                block_out = torch.empty_like(out)
                for offset in range(length_increment):
                    pos = self.prefix_length + offset
                    ctx_mean = cache[:, : pos + 1, :].mean(dim=1)
                    block_out[:, offset, :] = out[:, offset, :] + 0.1 * (ctx_mean @ w)
                out = block_out

        self.prefix_length += length_increment
        return runtime_pb2.ExpertResponse(
            tensors=[serialize_torch_tensor(out, runtime_pb2.CompressionType.NONE)]
        )


def _build_sequence_manager(num_blocks: int, hidden_size: int, specs: List[_FakeServerSpec]) -> RemoteSequenceManager:
    dht_prefix = "ft_test"
    block_uids = tuple(f"{dht_prefix}{UID_DELIMITER}{i}" for i in range(num_blocks))
    config = ClientConfig(
        initial_peers=["/ip4/127.0.0.1/tcp/1"],
        dht_prefix=dht_prefix,
        max_retries=6,
        min_backoff=0.0,
        max_backoff=0.0,
        ban_timeout=60.0,
        show_route=False,
    )
    seq_info = RemoteSequenceInfo.make_empty(block_uids)
    module_infos = [RemoteModuleInfo(uid=uid, servers={}) for uid in block_uids]
    for spec in specs:
        srv_info = ServerInfo(
            state=ServerState.ONLINE,
            throughput=spec.inference_rps,
            inference_rps=spec.inference_rps,
            start_block=spec.start,
            end_block=spec.end,
            cache_tokens_left=100_000,
        )
        for block_idx in range(spec.start, spec.end):
            module_infos[block_idx].servers[spec.peer_id] = srv_info
    seq_info.update_(module_infos)

    rpc_info = {
        "inference_schema": (
            (
                BatchTensorDescriptor((hidden_size,), dtype=torch.float32),
                BatchTensorDescriptor((), dtype=torch.float32),
                BatchTensorDescriptor((), dtype=torch.int64),
            ),
            {},
        )
    }

    mgr = object.__new__(RemoteSequenceManager)
    mgr.config = config
    mgr.dht = object()
    mgr.state = SequenceManagerState(
        p2p=object(),
        sequence_info=seq_info,
        rpc_info=rpc_info,
        banned_peers=Blacklist(base_time=config.ban_timeout, backoff_rate=2.0),
    )
    mgr.lock_changes = threading.Lock()
    mgr._thread = _DummyUpdateThread()
    mgr._thread_start_lock = threading.Lock()
    mgr.policy = NoSpendingPolicy()
    mgr.allowed_servers = None
    mgr.blocked_servers = None
    mgr.ping_aggregator = _DummyPingAggregator()
    return mgr


def _patch_transport(monkeypatch: pytest.MonkeyPatch, specs: List[_FakeServerSpec], block_set: _StatefulBlockSet):
    specs_by_peer = {spec.peer_id: spec for spec in specs}
    loop = asyncio.new_event_loop()

    def _run_coro(coro):
        return loop.run_until_complete(coro)

    class _FakeConnectedSession(_ServerInferenceSession):
        async def _step(self, inputs_serialized: runtime_pb2.ExpertRequest) -> runtime_pb2.ExpertResponse:
            self.stepped = True
            return self._runtime.process(inputs_serialized)

    @classmethod
    async def _fake_create(cls, config, p2p, span, uid, rpc_info, **metadata):
        spec = specs_by_peer[span.peer_id]
        if spec.fail_on_connect:
            raise ConnectionError(f"Injected connect failure on {spec.label}")
        inputs_queue: asyncio.Queue = asyncio.Queue()
        outputs_queue: asyncio.Queue = asyncio.Queue()
        sess = _FakeConnectedSession(
            config,
            span,
            uid,
            rpc_info,
            inputs_queue,
            _FakeOutputStream(outputs_queue),
            **metadata,
        )
        sess._runtime = _FakeServerRuntime(spec, block_set, span, metadata["max_length"])
        sess._outputs_queue = outputs_queue
        return sess

    async def _fake_aclose_stream(self):
        if self._outputs_stream is None:
            return
        if self.stepped:
            await self._inputs_queue.put(runtime_pb2.ExpertRequest())
            self._outputs_queue.put_nowait(None)
            try:
                await asyncio.wait_for(self._outputs_stream.__anext__(), self.config.connect_timeout)
            except (StopAsyncIteration, asyncio.TimeoutError):
                pass

    monkeypatch.setattr(RemoteExpertWorker, "run_coroutine", staticmethod(_run_coro))
    monkeypatch.setattr(_ServerInferenceSession, "create", _fake_create)
    monkeypatch.setattr(_ServerInferenceSession, "_aclose_stream", _fake_aclose_stream)
    return loop


def _run_decode_sequence(sess: InferenceSession, seq: torch.Tensor, prefill_len: int) -> torch.Tensor:
    outputs = [sess.step(seq[:, :prefill_len, :])]
    for t in range(prefill_len, seq.shape[1]):
        outputs.append(sess.step(seq[:, t : t + 1, :]))
    return torch.cat(outputs, dim=1)


def test_tail_server_failover_exact_match(monkeypatch: pytest.MonkeyPatch):
    num_blocks, hidden_size, prefill_len, total_len = 4, 8, 5, 10
    block_set = _StatefulBlockSet(num_blocks, hidden_size)
    seq = torch.randn(1, total_len, hidden_size, generator=torch.Generator().manual_seed(1))

    s0 = _FakeServerSpec("S0", 0, 2, inference_rps=500.0)
    s1 = _FakeServerSpec("S1", 2, 4, inference_rps=500.0, fail_on_step_calls={3})
    s1_bak = _FakeServerSpec("S1_bak", 2, 4, inference_rps=100.0)
    specs = [s0, s1, s1_bak]

    loop = _patch_transport(monkeypatch, specs, block_set)
    try:
        mgr = _build_sequence_manager(num_blocks, hidden_size, specs)
        with InferenceSession(mgr, max_length=total_len + 4) as sess:
            got = _run_decode_sequence(sess, seq, prefill_len)
            assert [ss.span.peer_id for ss in sess._server_sessions] == [s0.peer_id, s1_bak.peer_id]
            assert all(ss.position == total_len for ss in sess._server_sessions)
            assert all(ss.history.shape[1] == total_len for ss in sess._server_sessions)

        ref = block_set.run_reference(seq)
        assert torch.allclose(got, ref, rtol=0, atol=1e-6)
        assert s1_bak.recorded_requests[0]["start_from_position"] == 0
        assert s1_bak.recorded_requests[0]["seq_len"] == prefill_len + 2
        assert s1_bak.recorded_requests[1]["start_from_position"] == prefill_len + 2
        assert s1_bak.recorded_requests[1]["seq_len"] == 1
    finally:
        loop.close()


def test_mid_pipeline_failover_exact_match(monkeypatch: pytest.MonkeyPatch):
    num_blocks, hidden_size, prefill_len, total_len = 6, 8, 4, 9
    block_set = _StatefulBlockSet(num_blocks, hidden_size)
    seq = torch.randn(1, total_len, hidden_size, generator=torch.Generator().manual_seed(2))

    s0 = _FakeServerSpec("S0", 0, 2, inference_rps=500.0)
    s1 = _FakeServerSpec("S1", 2, 4, inference_rps=500.0, fail_on_step_calls={3})
    s1_bak = _FakeServerSpec("S1_bak", 2, 4, inference_rps=100.0)
    s2 = _FakeServerSpec("S2", 4, 6, inference_rps=500.0)
    specs = [s0, s1, s1_bak, s2]

    loop = _patch_transport(monkeypatch, specs, block_set)
    try:
        mgr = _build_sequence_manager(num_blocks, hidden_size, specs)
        with InferenceSession(mgr, max_length=total_len + 4) as sess:
            got = _run_decode_sequence(sess, seq, prefill_len)
            assert [ss.span.peer_id for ss in sess._server_sessions] == [s0.peer_id, s1_bak.peer_id, s2.peer_id]
            assert all(ss.position == total_len for ss in sess._server_sessions)
            assert all(ss.history.shape[1] == total_len for ss in sess._server_sessions)

        ref = block_set.run_reference(seq)
        assert torch.allclose(got, ref, rtol=0, atol=1e-6)
        # S2 must only receive 1 new token on every decode step, including the recovery step.
        assert [r["seq_len"] for r in s2.recorded_requests] == [prefill_len] + [1] * (total_len - prefill_len)
    finally:
        loop.close()


def test_split_replacement_failover_exact_match(monkeypatch: pytest.MonkeyPatch):
    num_blocks, hidden_size, prefill_len, total_len = 8, 8, 4, 9
    block_set = _StatefulBlockSet(num_blocks, hidden_size)
    seq = torch.randn(1, total_len, hidden_size, generator=torch.Generator().manual_seed(3))

    s0 = _FakeServerSpec("S0", 0, 2, inference_rps=500.0)
    s1 = _FakeServerSpec("S1", 2, 6, inference_rps=500.0, fail_on_step_calls={3})
    s1a = _FakeServerSpec("S1a", 2, 4, inference_rps=500.0)
    s1b = _FakeServerSpec("S1b", 4, 6, inference_rps=500.0)
    s2 = _FakeServerSpec("S2", 6, 8, inference_rps=500.0)
    specs = [s0, s1, s1a, s1b, s2]

    loop = _patch_transport(monkeypatch, specs, block_set)
    try:
        mgr = _build_sequence_manager(num_blocks, hidden_size, specs)
        with InferenceSession(mgr, max_length=total_len + 4) as sess:
            got = _run_decode_sequence(sess, seq, prefill_len)
            assert [ss.span.peer_id for ss in sess._server_sessions] == [
                s0.peer_id,
                s1a.peer_id,
                s1b.peer_id,
                s2.peer_id,
            ]
            assert all(ss.position == total_len for ss in sess._server_sessions)
            assert all(ss.history.shape[1] == total_len for ss in sess._server_sessions)

        ref = block_set.run_reference(seq)
        assert torch.allclose(got, ref, rtol=0, atol=1e-6)
        crash_pos = prefill_len + 2
        assert s1a.recorded_requests[0]["seq_len"] == crash_pos
        assert s1b.recorded_requests[0]["seq_len"] == crash_pos
        assert s1a.recorded_requests[0]["start_from_position"] == 0
        assert s1b.recorded_requests[0]["start_from_position"] == 0
        assert [r["seq_len"] for r in s2.recorded_requests] == [prefill_len] + [1] * (total_len - prefill_len)
    finally:
        loop.close()


def test_double_failure_and_connect_failure_banning(monkeypatch: pytest.MonkeyPatch):
    num_blocks, hidden_size, prefill_len, total_len = 4, 8, 4, 8
    block_set = _StatefulBlockSet(num_blocks, hidden_size)
    seq = torch.randn(1, total_len, hidden_size, generator=torch.Generator().manual_seed(4))

    s0 = _FakeServerSpec("S0", 0, 2, inference_rps=500.0)
    s1 = _FakeServerSpec("S1", 2, 4, inference_rps=500.0, fail_on_step_calls={2})
    s1_conn_bad = _FakeServerSpec("S1_conn_bad", 2, 4, inference_rps=300.0, fail_on_connect=True)
    s1_step_bad = _FakeServerSpec("S1_step_bad", 2, 4, inference_rps=200.0, fail_on_step_calls={1})
    s1_good = _FakeServerSpec("S1_good", 2, 4, inference_rps=100.0)
    specs = [s0, s1, s1_conn_bad, s1_step_bad, s1_good]

    loop = _patch_transport(monkeypatch, specs, block_set)
    try:
        mgr = _build_sequence_manager(num_blocks, hidden_size, specs)
        with InferenceSession(mgr, max_length=total_len + 4) as sess:
            got = _run_decode_sequence(sess, seq, prefill_len)
            assert [ss.span.peer_id for ss in sess._server_sessions] == [s0.peer_id, s1_good.peer_id]

        for bad in (s1, s1_conn_bad, s1_step_bad):
            assert bad.peer_id in mgr.state.banned_peers
            assert all(
                span.peer_id != bad.peer_id
                for b in range(2, 4)
                for span in mgr.state.sequence_info.spans_containing_block[b]
            )

        ref = block_set.run_reference(seq)
        assert torch.allclose(got, ref, rtol=0, atol=1e-6)
    finally:
        loop.close()


def test_on_request_failure_immediately_evicts_from_routing_spans():
    num_blocks, hidden_size = 4, 8
    primary = _FakeServerSpec("primary", 0, 4, inference_rps=500.0)
    backup = _FakeServerSpec("backup", 0, 4, inference_rps=100.0)
    mgr = _build_sequence_manager(num_blocks, hidden_size, [primary, backup])

    route_before = mgr.make_sequence(0, num_blocks, mode="min_latency", cache_tokens_needed=16)
    assert [sp.peer_id for sp in route_before] == [primary.peer_id]

    mgr.on_request_failure(primary.peer_id)

    assert mgr.ready.is_set()
    assert all(sp.peer_id != primary.peer_id for sp in mgr.state.sequence_info.spans_by_priority)
    assert all(
        sp.peer_id != primary.peer_id
        for spans in mgr.state.sequence_info.spans_containing_block
        for sp in spans
    )
    route_after = mgr.make_sequence(0, num_blocks, mode="min_latency", cache_tokens_needed=16)
    assert [sp.peer_id for sp in route_after] == [backup.peer_id]


def test_speculative_rollback_then_failover(monkeypatch: pytest.MonkeyPatch):
    num_blocks, hidden_size = 4, 8
    block_set = _StatefulBlockSet(num_blocks, hidden_size)
    gen = torch.Generator().manual_seed(6)
    seq_a = torch.randn(1, 8, hidden_size, generator=gen)
    seq_b = seq_a.clone()
    seq_b[:, 3:, :] = torch.randn(1, 5, hidden_size, generator=gen)

    s0 = _FakeServerSpec("S0", 0, 2, inference_rps=500.0)
    s1 = _FakeServerSpec("S1", 2, 4, inference_rps=500.0, fail_on_step_calls={2})
    s1_bak = _FakeServerSpec("S1_bak", 2, 4, inference_rps=100.0)
    specs = [s0, s1, s1_bak]

    loop = _patch_transport(monkeypatch, specs, block_set)
    try:
        mgr = _build_sequence_manager(num_blocks, hidden_size, specs)
        with InferenceSession(mgr, max_length=16) as sess:
            out_prefix = sess.step(seq_a)
            assert out_prefix.shape == (1, 8, hidden_size)

            rollback_pos = 3
            sess.position = rollback_pos
            outputs = [out_prefix[:, :rollback_pos, :]]
            outputs.append(sess.step(seq_b[:, rollback_pos : rollback_pos + 1, :]))
            for t in range(rollback_pos + 1, seq_b.shape[1]):
                outputs.append(sess.step(seq_b[:, t : t + 1, :]))
            got = torch.cat(outputs, dim=1)

        ref = block_set.run_reference(seq_b)
        assert torch.allclose(got, ref, rtol=0, atol=1e-6)
        assert s1_bak.recorded_requests[0]["start_from_position"] == 0
        assert s1_bak.recorded_requests[0]["seq_len"] == rollback_pos + 1
    finally:
        loop.close()


def test_empty_tensor_step_during_failover(monkeypatch: pytest.MonkeyPatch):
    num_blocks, hidden_size, prefill_len, total_len = 4, 8, 5, 8
    block_set = _StatefulBlockSet(num_blocks, hidden_size)
    seq = torch.randn(1, total_len, hidden_size, generator=torch.Generator().manual_seed(7))

    s0 = _FakeServerSpec("S0", 0, 2, inference_rps=500.0)
    s1 = _FakeServerSpec("S1", 2, 4, inference_rps=500.0, fail_on_step_calls={2})
    s1_bak = _FakeServerSpec("S1_bak", 2, 4, inference_rps=100.0)
    specs = [s0, s1, s1_bak]

    loop = _patch_transport(monkeypatch, specs, block_set)
    try:
        mgr = _build_sequence_manager(num_blocks, hidden_size, specs)
        with InferenceSession(mgr, max_length=16) as sess:
            outputs = [sess.step(seq[:, :prefill_len, :])]
            empty_out = sess.step(torch.empty(1, 0, hidden_size, dtype=torch.float32))
            assert empty_out.shape == (1, 0, hidden_size)
            for t in range(prefill_len, total_len):
                outputs.append(sess.step(seq[:, t : t + 1, :]))
            got = torch.cat(outputs, dim=1)

        ref = block_set.run_reference(seq)
        assert torch.allclose(got, ref, rtol=0, atol=1e-6)
        assert s1_bak.recorded_requests[0]["start_from_position"] == 0
        assert s1_bak.recorded_requests[0]["seq_len"] == prefill_len
    finally:
        loop.close()
