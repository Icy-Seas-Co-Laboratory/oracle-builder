"""Dispatch interactive inference over worker-initiated connections."""
from __future__ import annotations

import asyncio
import re
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from itertools import count

import httpx
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from oracle_data_contracts.inference_v2 import V2_NPZ_MEDIA_TYPE

from oracle_builder.inference import RESIDENT_MAX_BATCHES
from oracle_builder.orchestration.resident_leases import resident_gpu

_POLL_SECONDS = 3
_RESIDENT_IDLE_SECONDS = 60
_ASSIGNMENT_TIMEOUT_SECONDS = 40
_AFFINITY_WAIT_SECONDS = 2
_MODEL_SWITCH_GRACE_SECONDS = 1
_MODEL_SWITCH_MAX_WAIT_SECONDS = 5
_SCHEDULER_TICK_SECONDS = 0.25
_LOAD_FAILURE_COOLDOWN_SECONDS = 15
_RESPONSE_DEADLINE_SECONDS = 115
_WORKER_REPLY_DEADLINE_SECONDS = 125
_MAX_RESIDENT_GPU_SLOTS = 16
# CUDA device ordinals are useful to an individual process but cannot identify
# a physical device across independently registered workers.  Only a canonical
# NVIDIA UUID is therefore allowed to opt in to sharing a resident GPU.
_NVIDIA_GPU_UUID = re.compile(
    r"^GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$"
)


class _ReleasedBeforeDispatch(RuntimeError):
    """A worker yielded the slot before any request bytes were sent."""


@dataclass
class ResidentRequest:
    artifact: dict
    action: str
    payload: bytes | None
    result: asyncio.Future[httpx.Response]
    dispatched: bool = False
    enqueued_at: float = 0.0
    dispatched_at: float = 0.0
    correlation_id: int | None = None

    @property
    def model_key(self) -> tuple[str, str]:
        return self.artifact["artifact_id"], self.artifact["fingerprint_sha256"]


@dataclass
class ResidentSlot:
    worker_id: str
    gpu_id: str
    model_key: tuple[str, str] | None = None
    loading_key: tuple[str, str] | None = None
    busy: bool = False
    batch_capacity: int = 1
    requested_batch_capacity: int = 1
    outstanding: int = 0
    active_action: str | None = None
    supports_reload: bool = False
    idle_since: float = 0.0
    warm_seconds: float = 0.0
    requests: asyncio.Queue[ResidentRequest | None] = field(default_factory=lambda: asyncio.Queue(maxsize=RESIDENT_MAX_BATCHES))
    # Append-only to preserve the slot's historic positional constructor.
    gpu_slots: int = 1


class ResidentFleet:
    def __init__(self):
        self.slots: dict[str, ResidentSlot] = {}
        self.available = asyncio.Event()
        self.waiting = 0
        self._queued: list[ResidentRequest] = []
        self._warm_times: OrderedDict[tuple[str, tuple[str, str]], float] = OrderedDict()
        self._retire_until = 0.0
        self._failed_until: OrderedDict[tuple[str, tuple[str, str]], float] = OrderedDict()

    def admits_worker(self, *, worker_id: str, gpu_id: str, gpu_slots: int) -> bool:
        """Whether a connection can occupy its declared physical GPU slot.

        A numeric CUDA ordinal (or a malformed UUID) cannot safely be compared
        between worker registrations, so it is deliberately limited to the
        legacy one-resident-worker behavior.  Shared GPU residency requires all
        participating workers to advertise the same canonical UUID and limit.
        """
        if worker_id in self.slots:
            return False
        peers = [slot for slot in self.slots.values() if slot.gpu_id == gpu_id]
        if not peers:
            return True
        if not _NVIDIA_GPU_UUID.fullmatch(gpu_id):
            return False
        return (
            gpu_slots > 1
            and all(slot.gpu_slots == gpu_slots for slot in peers)
            and len(peers) < gpu_slots
        )

    def max_concurrent_batches(self, key: tuple[str, str] | None = None) -> int:
        """Best known concurrent request capacity across admitted residents.

        A loaded resident reports its calibrated capacity.  Until a resident
        has warmed a model, use its bounded profile request as a conservative
        planning value.  The public warm response labels this separately from
        the single-runtime ``max_concurrent_batches`` field.
        """
        return sum(
            slot.batch_capacity if key is not None and slot.model_key == key
            else slot.requested_batch_capacity
            for slot in self.slots.values()
        )

    def record_model(self, slot: ResidentSlot) -> None:
        if slot.model_key is not None:
            identity = (slot.worker_id, slot.model_key)
            prior = self._warm_times.pop(identity, slot.warm_seconds)
            self._warm_times[identity] = (prior + slot.warm_seconds) / 2
            if len(self._warm_times) > 256:
                self._warm_times.popitem(last=False)

    def record_load_failure(self, slot: ResidentSlot, key: tuple[str, str], now: float) -> None:
        identity = (slot.worker_id, key)
        self._failed_until.pop(identity, None)
        self._failed_until[identity] = now + _LOAD_FAILURE_COOLDOWN_SECONDS
        if len(self._failed_until) > 256:
            self._failed_until.popitem(last=False)
        self.available.set()

    def _compatible(self, slot: ResidentSlot, key: tuple[str, str], now: float) -> bool:
        return now >= self._failed_until.get((slot.worker_id, key), 0.0)

    def switch_due(self, now: float, current_key: tuple[str, str] | None) -> bool:
        """Reserve the next idle boundary for a cold request that has aged."""
        resident_keys = {key for slot in self.slots.values() for key in (slot.model_key, slot.loading_key)}
        return any(
            item.model_key != current_key and item.model_key not in resident_keys
            and now - item.enqueued_at >= _MODEL_SWITCH_MAX_WAIT_SECONDS
            and not any(
                slot.model_key is None and not slot.busy and self._compatible(slot, item.model_key, now)
                for slot in self.slots.values()
            )
            and any(self._compatible(slot, item.model_key, now) for slot in self.slots.values())
            for item in self._queued
        )

    def _assign(self, request: ResidentRequest, *, age: float, now: float) -> bool:
        key = request.model_key
        same = [item for item in self._queued if item.model_key == key]
        if same[0] is not request:
            return False
        compatible = [slot for slot in self.slots.values() if self._compatible(slot, key, now)]
        idle = [slot for slot in compatible if not slot.busy and slot.requests.empty()]
        warm_slots = [slot for slot in idle if slot.model_key == key]
        warm = min(
            warm_slots,
            key=lambda item: (item.outstanding, item.requests.qsize(), item.worker_id),
            default=None,
        )
        cold = [slot for slot in idle if slot.model_key is None]
        loading = any(slot.loading_key == key for slot in self.slots.values())
        lookahead_slots = [
            slot for slot in compatible
            if slot.busy and request.action == slot.active_action == "predict"
            and slot.model_key == key and slot.loading_key is None
            and 0 < slot.outstanding < slot.batch_capacity
        ]
        lookahead = min(
            lookahead_slots,
            key=lambda item: (item.outstanding, item.requests.qsize(), item.worker_id),
            default=None,
        )
        if (warm is not None or lookahead is not None) and self.switch_due(now, key):
            return False
        if warm is not None:
            slot = warm
        elif lookahead is not None and (not cold or len(same) == 1):
            lookahead.outstanding += 1
            lookahead.requests.put_nowait(request)
            return True
        elif cold and (not loading or len(same) > 1 or age >= _AFFINITY_WAIT_SECONDS):
            slot = min(cold, key=lambda item: self._warm_times.get((item.worker_id, key), float("inf")))
        else:
            # Let a loading/active copy absorb a short burst before replacing
            # another model. Cold requests can switch an idle GPU before the
            # unrelated model's idle timeout. Give older requests first claim
            # on replacements, while allowing warm work for other models.
            resident_keys = {key for slot in self.slots.values() for key in (slot.model_key, slot.loading_key)}
            for earlier in self._queued:
                if earlier is request:
                    break
                if earlier.model_key not in resident_keys and any(
                    self._compatible(victim, earlier.model_key, now) for victim in idle
                ):
                    return False
            if loading or any(slot.model_key == key for slot in self.slots.values()):
                if age < _MODEL_SWITCH_MAX_WAIT_SECONDS:
                    return False
            demanded = {item.model_key for item in self._queued if item is not request}
            victims = [
                slot for slot in idle if slot.model_key is not None and slot.model_key != key
                and (age >= _MODEL_SWITCH_MAX_WAIT_SECONDS or
                     (slot.model_key not in demanded and now - slot.idle_since >= _MODEL_SWITCH_GRACE_SECONDS))
            ]
            if not victims:
                return False
            slot = min(victims, key=lambda item: (not item.supports_reload,
                       item.warm_seconds / max(1, now - item.idle_since), item.idle_since))
            if not slot.supports_reload:
                if now >= self._retire_until:
                    slot.busy = True
                    slot.batch_capacity = 1
                    self._retire_until = now + _POLL_SECONDS
                    slot.requests.put_nowait(None)
                return False
        slot.busy = True
        slot.outstanding = 1
        slot.active_action = request.action
        if slot.model_key != key:
            slot.loading_key = key
        self.slots[slot.worker_id] = self.slots.pop(slot.worker_id)
        slot.requests.put_nowait(request)
        return True

    async def forward(self, artifact: dict, action: str, payload: bytes | None) -> httpx.Response:
        loop = asyncio.get_running_loop()
        started = loop.time()
        while True:
            if self.waiting >= 128:
                raise HTTPException(503, "Resident inference queue is full")
            request = ResidentRequest(artifact, action, payload, loop.create_future(), enqueued_at=started)
            try:
                return await self._forward_once(request)
            except _ReleasedBeforeDispatch:
                if loop.time() >= started + _ASSIGNMENT_TIMEOUT_SECONDS:
                    raise HTTPException(503, "No resident GPU worker is currently available") from None

    async def _forward_once(self, request: ResidentRequest) -> httpx.Response:
        loop = asyncio.get_running_loop()
        started = request.enqueued_at
        deadline = started + _RESPONSE_DEADLINE_SECONDS

        async def assign() -> None:
            while True:
                now = loop.time()
                if self._assign(request, age=now - started, now=now):
                    self.available.set()
                    return
                self.available.clear()
                try:
                    await asyncio.wait_for(self.available.wait(), timeout=_SCHEDULER_TICK_SECONDS)
                except TimeoutError:
                    pass

        self.waiting += 1
        self._queued.append(request)
        self._queued.sort(key=lambda item: item.enqueued_at)
        try:
            await asyncio.wait_for(assign(), timeout=started + _ASSIGNMENT_TIMEOUT_SECONDS - loop.time())
        except (asyncio.TimeoutError, TimeoutError) as exc:
            request.result.cancel()
            raise HTTPException(503, "No resident GPU worker is currently available") from exc
        except asyncio.CancelledError:
            request.result.cancel()
            raise
        finally:
            self._queued.remove(request)
            self.waiting -= 1
            self.available.set()
        try:
            return await asyncio.wait_for(request.result, timeout=deadline - loop.time())
        except (asyncio.TimeoutError, TimeoutError) as exc:
            request.result.cancel()
            raise HTTPException(503, "Resident GPU worker did not respond in time") from exc
        except asyncio.CancelledError:
            request.result.cancel()
            raise


async def _renew(orchestrator, lease: dict) -> None:
    while True:
        await asyncio.sleep(20)
        await run_in_threadpool(orchestrator.renew_worker_lease, lease_id=lease["lease_id"],
                                lease_token=lease["lease_token"], ttl_seconds=60)


def register_resident_workers(app: FastAPI, orchestrator) -> ResidentFleet:
    fleet = ResidentFleet()

    @app.websocket("/v1/workers/{worker_id}/resident")
    async def resident(websocket: WebSocket, worker_id: str) -> None:
        scheme, _, token = websocket.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            await websocket.close(code=1008)
            return
        try:
            worker = await run_in_threadpool(
                orchestrator.authenticate_worker, worker_id=worker_id, worker_token=token,
                require_work_admission=True,
            )
            gpu_id = resident_gpu(worker)
        except (PermissionError, KeyError, ValueError):
            await websocket.close(code=1008)
            return
        capabilities = worker.get("capabilities") or {}
        advertised_slots = capabilities.get("resident_gpu_slots", 1)
        if (type(advertised_slots) is not int or not 1 <= advertised_slots <= _MAX_RESIDENT_GPU_SLOTS):
            await websocket.close(code=1008)
            return
        if (advertised_slots > 1 and (gpu_id is None or not _NVIDIA_GPU_UUID.fullmatch(gpu_id))):
            await websocket.close(code=1008)
            return
        if (gpu_id is None or worker["state"] != "idle"
                or not fleet.admits_worker(worker_id=worker_id, gpu_id=gpu_id, gpu_slots=advertised_slots)):
            await websocket.close(code=1008)
            return
        cpu_capacity = capabilities.get("cpu_capacity")
        cpu_batches = (
            min(cpu_capacity, RESIDENT_MAX_BATCHES)
            if type(cpu_capacity) is int and cpu_capacity > 0 else 1
        )
        requested_batches = capabilities.get("resident_batch_capacity", cpu_batches)
        if type(requested_batches) is not int or requested_batches < 1:
            await websocket.close(code=1008)
            return
        allocated_batches = min(requested_batches, cpu_batches, RESIDENT_MAX_BATCHES)
        slot = ResidentSlot(
            worker_id, gpu_id, gpu_slots=advertised_slots,
            requested_batch_capacity=allocated_batches,
        )
        # Insertion precedes the first await to fence duplicate connections.
        fleet.slots[worker_id] = slot
        lease = None
        renewal = None
        pending = None
        staged: deque[ResidentRequest] = deque()
        reserved: ResidentRequest | None = None
        failed = False
        connected = False
        idle_deadline = None
        warm_started = None
        loop = asyncio.get_running_loop()
        request_ids = count(1)
        correlated = False

        async def dispatch(request: ResidentRequest) -> None:
            request.dispatched = True
            request.dispatched_at = loop.time()
            command = {"type": "request", "action": request.action, "payload": request.payload is not None}
            if correlated:
                request.correlation_id = next(request_ids)
                command["request_id"] = request.correlation_id
            await websocket.send_json(command)
            if request.payload is not None:
                await websocket.send_bytes(request.payload)

        async def receive_result() -> tuple[dict, bytes]:
            reply = await websocket.receive_json()
            if reply.get("type") == "failed":
                return reply, b""
            if reply.get("type") not in {None, "result"}:
                raise ValueError("Invalid resident response")
            return reply, await asyncio.wait_for(websocket.receive_bytes(), timeout=10)

        try:
            await websocket.accept()
            connected = True
            fleet.available.set()
            while True:
                if lease is not None and (
                    renewal.done()
                    or await run_in_threadpool(orchestrator.resident_stop_requested, lease["lease_id"])
                    or ((pending is None or not pending.dispatched)
                        and await run_in_threadpool(orchestrator.resident_should_yield, worker_id))
                ):
                    break
                if (lease is not None and pending is None and slot.outstanding > 0
                        and slot.loading_key is None and fleet.switch_due(loop.time(), slot.model_key)):
                    # All dispatched frames have drained. Return reserved but
                    # unsent frames to the fleet so the cold model can load.
                    if reserved is not None:
                        if not reserved.result.done():
                            reserved.result.set_exception(_ReleasedBeforeDispatch())
                        reserved = None
                    while not slot.requests.empty():
                        queued_request = slot.requests.get_nowait()
                        if queued_request is not None and not queued_request.result.done():
                            queued_request.result.set_exception(_ReleasedBeforeDispatch())
                    slot.outstanding = 0
                if lease is not None and pending is None and slot.outstanding == 0 and slot.busy and slot.requests.empty():
                    slot.idle_since = loop.time()
                    slot.busy = False
                    fleet.available.set()
                if pending is None:
                    try:
                        if reserved is not None:
                            pending, reserved = reserved, None
                        else:
                            pending = await asyncio.wait_for(slot.requests.get(), timeout=_POLL_SECONDS)
                        if pending is None:
                            break
                        slot.busy = True
                    except (asyncio.TimeoutError, TimeoutError):
                        if lease is None or (idle_deadline is not None and loop.time() >= idle_deadline):
                            break
                        # Stay warm between bursts while still yielding promptly to
                        # batch work or an operator stop on the next poll.
                        continue
                if pending.result.cancelled() and not pending.dispatched:
                    pending = None
                    slot.outstanding -= 1
                    fleet.available.set()
                    slot.loading_key = None
                    if lease is None:
                        slot.busy = False
                        fleet.available.set()
                    continue
                if lease is not None and slot.model_key != pending.model_key:
                    await websocket.send_json({"type": "unload"})
                    reply = await asyncio.wait_for(websocket.receive_json(), timeout=15)
                    if reply.get("type") != "stopped":
                        raise ValueError("Resident worker did not confirm model unload")
                    await run_in_threadpool(orchestrator.finish_resident_lease, lease["lease_id"], failed=False)
                    renewal.cancel()
                    await asyncio.gather(renewal, return_exceptions=True)
                    lease = renewal = None
                    slot.model_key = None
                    slot.batch_capacity = 1
                if lease is None:
                    if await run_in_threadpool(orchestrator.resident_should_yield, worker_id):
                        break
                    allocation = await run_in_threadpool(
                        orchestrator.start_resident_lease, worker_id=worker_id, worker_token=token, artifact=pending.artifact,
                    )
                    lease = allocation["lease"]
                    warm_started = loop.time()
                    renewal = asyncio.create_task(_renew(orchestrator, lease))
                    await websocket.send_json({"type": "start", "lease_id": lease["lease_id"],
                                               "lease_token": lease["lease_token"], "model_ref": allocation["model_ref"],
                                               "gpu_id": allocation["gpu_id"],
                                               "batch_capacity": allocated_batches, "correlation_ids": True})
                    ready = await asyncio.wait_for(websocket.receive_json(), timeout=900)
                    if ready.get("type") != "ready":
                        failed = True
                        break
                    # Older workers advertise either one or two outstanding requests.
                    advertised = ready.get("batch_capacity")
                    if advertised is None:
                        slot.batch_capacity = 2 if ready.get("lookahead") is True else 1
                    elif type(advertised) is int and 1 <= advertised <= allocated_batches:
                        slot.batch_capacity = advertised
                    else:
                        raise ValueError("Invalid resident batch capacity")
                    slot.supports_reload = ready.get("reload") is True
                    correlated = ready.get("correlation_ids") is True
                    slot.model_key = pending.model_key
                    slot.loading_key = None
                    await run_in_threadpool(orchestrator.resident_lease_ready, lease["lease_id"])
                    idle_deadline = loop.time() + _RESIDENT_IDLE_SECONDS
                if pending.result.cancelled() and not pending.dispatched:
                    pending = None
                    slot.outstanding -= 1
                    fleet.available.set()
                    if lease is None:
                        slot.busy = False
                        fleet.available.set()
                    continue
                if not pending.dispatched:
                    await dispatch(pending)

                # Send queued predictions while the worker completes earlier ones.
                # Every dispatched request stays in FIFO order through cancellation.
                async def next_prediction() -> ResidentRequest | None:
                    nonlocal reserved
                    if reserved is not None:
                        candidate, reserved = reserved, None
                        return candidate
                    return await slot.requests.get()

                queued = (asyncio.create_task(next_prediction())
                          if slot.batch_capacity > 1 and pending.action == "predict" else None)
                receive = asyncio.create_task(receive_result())
                response_deadline = pending.dispatched_at + _WORKER_REPLY_DEADLINE_SECONDS
                try:
                    while True:
                        wait_for = {receive}
                        if queued is not None:
                            wait_for.add(queued)
                        remaining = response_deadline - loop.time()
                        if remaining <= 0:
                            raise asyncio.TimeoutError("Resident response deadline expired")
                        done, _ = await asyncio.wait(
                            wait_for, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
                        )
                        if not done:
                            raise asyncio.TimeoutError("Resident response deadline expired")
                        if queued is not None and queued in done:
                            candidate = queued.result()
                            queued = None
                            if candidate is None:
                                raise ValueError("Cannot retire a busy resident slot")
                            if candidate.result.cancelled():
                                slot.outstanding -= 1
                                fleet.available.set()
                            else:
                                reserved = candidate
                                if (not fleet.switch_due(loop.time(), slot.model_key)
                                        and not await run_in_threadpool(orchestrator.resident_should_yield, worker_id)):
                                    reserved = None
                                    staged.append(candidate)
                                    await dispatch(candidate)
                            if receive not in done and reserved is None:
                                queued = asyncio.create_task(next_prediction())
                        if receive in done:
                            reply, content = receive.result()
                            break
                finally:
                    for task in (queued, receive):
                        if task is not None and not task.done():
                            task.cancel()
                    await asyncio.gather(*(task for task in (queued, receive) if task is not None), return_exceptions=True)
                    if queued is not None and not queued.cancelled():
                        # Keep anything dequeued alongside a reply ahead of
                        # the reservations still in the queue.
                        reserved = queued.result()
                if reply.get("type") == "failed":
                    failed = True
                    break
                status = reply["status"]
                if len(content) > 32 * 1024 * 1024:
                    raise ValueError("Resident response exceeds the transfer limit")
                if not isinstance(status, int) or status not in {200, 400, 404, 409, 413, 415, 422, 500, 503}:
                    raise ValueError("Invalid resident response status")
                completed = pending
                if correlated:
                    request_id = reply.get("request_id")
                    if type(request_id) is not int:
                        raise ValueError("Resident response is missing its correlation ID")
                    if request_id != pending.correlation_id:
                        completed = next((request for request in staged if request.correlation_id == request_id), None)
                        if completed is None:
                            raise ValueError("Unknown resident response correlation ID")
                        staged.remove(completed)

                if not completed.result.done():
                    media_type = V2_NPZ_MEDIA_TYPE if status == 200 and completed.action == "predict" else "application/json"
                    now = loop.time()
                    timing = [
                        f"oracle_dispatch;dur={(completed.dispatched_at - completed.enqueued_at) * 1000.0:.3f}",
                        f"oracle_worker_round_trip;dur={(now - completed.dispatched_at) * 1000.0:.3f}",
                    ]
                    worker_ms = reply.get("worker_ms")
                    if type(worker_ms) in {float, int} and 0 <= worker_ms <= 1e6:
                        timing.append(f"oracle_worker;dur={worker_ms:.3f}")
                    completed.result.set_result(httpx.Response(status, content=content, headers={
                        "content-type": media_type, "server-timing": ", ".join(timing),
                    }))
                if warm_started is not None:
                    slot.warm_seconds = loop.time() - warm_started
                    if status == 200:
                        fleet.record_model(slot)
                    elif status >= 500 or (completed.action == "warm" and status == 409):
                        fleet.record_load_failure(slot, completed.model_key, loop.time())
                    warm_started = None
                idle_deadline = loop.time() + _RESIDENT_IDLE_SECONDS
                # A dispatched cancellation still owns its admission credit
                # until its reply is drained, even if other replies arrive first.
                if completed is pending:
                    pending = staged.popleft() if staged else None
                slot.outstanding -= 1
                fleet.available.set()
        except WebSocketDisconnect:
            connected = False
            failed = warm_started is not None
        except (KeyError, ValueError, PermissionError, RuntimeError, OSError, asyncio.TimeoutError, TimeoutError):
            failed = True
        finally:
            slot.busy = True
            slot.batch_capacity = 1
            if failed and warm_started is not None and pending is not None:
                fleet.record_load_failure(slot, pending.model_key, loop.time())
            if pending is not None:
                staged.appendleft(pending)
            if reserved is not None:
                staged.append(reserved)
            while not slot.requests.empty():
                request = slot.requests.get_nowait()
                if request is not None:
                    staged.append(request)
            for request in staged:
                if not request.result.done():
                    error = (
                        HTTPException(503, "Resident GPU worker stopped before returning a result")
                        if request.dispatched else _ReleasedBeforeDispatch()
                    )
                    request.result.set_exception(error)
            try:
                if connected:
                    await websocket.send_json({"type": "stop"})
                    if lease is not None:
                        # An explicit stop can race with already-buffered results.
                        async with asyncio.timeout(15):
                            for _ in range(RESIDENT_MAX_BATCHES + 2):
                                reply = await websocket.receive_json()
                                if reply.get("type") == "stopped":
                                    await run_in_threadpool(
                                        orchestrator.finish_resident_lease, lease["lease_id"], failed=failed,
                                    )
                                    break
                                if reply.get("type") in {None, "result"}:
                                    await websocket.receive_bytes()
                                elif reply.get("type") != "failed":
                                    break
                    await websocket.close()
            except (WebSocketDisconnect, RuntimeError, OSError, asyncio.TimeoutError, TimeoutError):
                # Release without confirmation would allow batch work to race
                # a process that still owns device memory. Let its lease expire.
                pass
            finally:
                fleet.slots.pop(worker_id, None)
                fleet.available.set()
                if renewal is not None:
                    renewal.cancel()
                    await asyncio.gather(renewal, return_exceptions=True)

    return fleet
