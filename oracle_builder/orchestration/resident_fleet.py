"""Dispatch interactive inference over worker-initiated connections."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import httpx
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from oracle_data_contracts.inference_v2 import V2_NPZ_MEDIA_TYPE

from oracle_builder.orchestration.resident_leases import resident_gpu

_POLL_SECONDS = 3
_RESIDENT_IDLE_SECONDS = 60
_ASSIGNMENT_TIMEOUT_SECONDS = 40
_RESPONSE_DEADLINE_SECONDS = 115


@dataclass
class ResidentRequest:
    artifact: dict
    action: str
    payload: bytes | None
    result: asyncio.Future[httpx.Response]


@dataclass
class ResidentSlot:
    worker_id: str
    gpu_id: str
    model_id: str | None = None
    busy: bool = False
    requests: asyncio.Queue[ResidentRequest] = field(default_factory=lambda: asyncio.Queue(maxsize=1))


class ResidentFleet:
    def __init__(self):
        self.slots: dict[str, ResidentSlot] = {}
        self.available = asyncio.Event()
        self.waiting = 0

    async def forward(self, artifact: dict, action: str, payload: bytes | None) -> httpx.Response:
        if self.waiting >= 128:
            raise HTTPException(503, "Resident inference queue is full")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _RESPONSE_DEADLINE_SECONDS
        request = ResidentRequest(artifact, action, payload, loop.create_future())
        async def assign() -> None:
            while True:
                ready = [slot for slot in self.slots.values() if not slot.busy
                         and slot.model_id in {None, artifact["artifact_id"]}]
                if ready:
                    slot = min(ready, key=lambda item: item.model_id is None)
                    slot.busy = True
                    # Rotate equal-priority GPU workers after each dispatch.
                    self.slots[slot.worker_id] = self.slots.pop(slot.worker_id)
                    slot.requests.put_nowait(request)
                    return
                self.available.clear()
                await self.available.wait()

        self.waiting += 1
        try:
            await asyncio.wait_for(assign(), timeout=_ASSIGNMENT_TIMEOUT_SECONDS)
        except (asyncio.TimeoutError, TimeoutError) as exc:
            request.result.cancel()
            raise HTTPException(503, "No resident GPU worker is currently available") from exc
        finally:
            self.waiting -= 1
        try:
            return await asyncio.wait_for(request.result, timeout=deadline - loop.time())
        except (asyncio.TimeoutError, TimeoutError) as exc:
            raise HTTPException(503, "Resident GPU worker did not respond in time") from exc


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
            worker = await run_in_threadpool(orchestrator.authenticate_worker, worker_id=worker_id, worker_token=token)
            gpu_id = resident_gpu(worker)
        except (PermissionError, KeyError, ValueError):
            await websocket.close(code=1008)
            return
        if (gpu_id is None or worker["state"] != "idle" or worker_id in fleet.slots
                or any(other.gpu_id == gpu_id for other in fleet.slots.values() if gpu_id.startswith("GPU-"))):
            await websocket.close(code=1008)
            return
        slot = ResidentSlot(worker_id, gpu_id)
        # Insertion precedes the first await to fence duplicate connections.
        fleet.slots[worker_id] = slot
        lease = None
        renewal = None
        pending = None
        failed = False
        connected = False
        idle_deadline = None
        loop = asyncio.get_running_loop()
        try:
            await websocket.accept()
            connected = True
            fleet.available.set()
            while True:
                if lease is not None and (
                    renewal.done()
                    or await run_in_threadpool(orchestrator.resident_stop_requested, lease["lease_id"])
                    or await run_in_threadpool(orchestrator.resident_should_yield, worker_id)
                ):
                    break
                if lease is not None:
                    slot.busy = False
                    fleet.available.set()
                try:
                    pending = await asyncio.wait_for(slot.requests.get(), timeout=_POLL_SECONDS)
                except (asyncio.TimeoutError, TimeoutError):
                    if lease is None or (idle_deadline is not None and loop.time() >= idle_deadline):
                        break
                    # Stay warm between bursts while still yielding promptly to
                    # batch work or an operator stop on the next poll.
                    continue
                if pending.result.cancelled():
                    pending = None
                    if lease is None:
                        slot.busy = False
                        fleet.available.set()
                    continue
                if lease is None:
                    if await run_in_threadpool(orchestrator.resident_should_yield, worker_id):
                        break
                    allocation = await run_in_threadpool(
                        orchestrator.start_resident_lease, worker_id=worker_id, worker_token=token, artifact=pending.artifact,
                    )
                    lease = allocation["lease"]
                    slot.model_id = pending.artifact["artifact_id"]
                    renewal = asyncio.create_task(_renew(orchestrator, lease))
                    await websocket.send_json({"type": "start", "lease_id": lease["lease_id"],
                                               "lease_token": lease["lease_token"], "model_ref": allocation["model_ref"],
                                               "gpu_id": allocation["gpu_id"]})
                    ready = (await asyncio.wait_for(websocket.receive_json(), timeout=900)).get("type")
                    if ready != "ready":
                        failed = True
                        break
                    await run_in_threadpool(orchestrator.resident_lease_ready, lease["lease_id"])
                    idle_deadline = loop.time() + _RESIDENT_IDLE_SECONDS
                if pending.result.cancelled():
                    pending = None
                    if lease is None:
                        slot.busy = False
                        fleet.available.set()
                    continue
                await websocket.send_json({"type": "request", "action": pending.action, "payload": pending.payload is not None})
                if pending.payload is not None:
                    await websocket.send_bytes(pending.payload)
                reply = await asyncio.wait_for(websocket.receive_json(), timeout=125)
                if reply.get("type") == "failed":
                    failed = True
                    break
                content = await asyncio.wait_for(websocket.receive_bytes(), timeout=10)
                status = reply["status"]
                if len(content) > 32 * 1024 * 1024:
                    raise ValueError("Resident response exceeds the transfer limit")
                if not isinstance(status, int) or status not in {200, 400, 404, 409, 413, 415, 422, 500, 503}:
                    raise ValueError("Invalid resident response status")
                if not pending.result.done():
                    media_type = V2_NPZ_MEDIA_TYPE if status == 200 and pending.action == "predict" else "application/json"
                    pending.result.set_result(httpx.Response(status, content=content, headers={"content-type": media_type}))
                idle_deadline = loop.time() + _RESIDENT_IDLE_SECONDS
                pending = None
        except WebSocketDisconnect:
            connected = False
        except (KeyError, ValueError, PermissionError, RuntimeError, OSError, asyncio.TimeoutError, TimeoutError):
            failed = True
        finally:
            slot.busy = True
            if pending is None and not slot.requests.empty():
                pending = slot.requests.get_nowait()
            if pending is not None and not pending.result.done():
                pending.result.set_exception(HTTPException(503, "Resident GPU worker stopped before returning a result"))
            try:
                if connected:
                    await websocket.send_json({"type": "stop"})
                    if lease is not None:
                        reply = await asyncio.wait_for(websocket.receive_json(), timeout=15)
                        if reply.get("type") == "stopped":
                            await run_in_threadpool(orchestrator.finish_resident_lease, lease["lease_id"], failed=failed)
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
