"""Durable resident inference reservations on the pull-worker scheduler."""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone

from oracle_data_contracts.artifacts import ArtifactRef
from oracle_data_contracts.work_units import WorkUnit


_NVIDIA_GPU_UUID = re.compile(
    r"^GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$"
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resident_gpu(worker: dict) -> str | None:
    capabilities = worker.get("capabilities") or {}
    ids = capabilities.get("gpu_ids")
    actions = capabilities.get("actions")
    if (capabilities.get("resident_inference_v1") is True and isinstance(actions, list) and "infer" in actions
            and isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], str)
            and ids[0] and ids[0] != "-1"):
        return ids[0]
    return None


def _physical_gpu_ids(capabilities: dict, resources: dict | None) -> set[str]:
    """Return only GPU identities safe to compare across registrations."""
    advertised = capabilities.get("gpu_ids")
    if not isinstance(advertised, list):
        return set()
    available = {str(item) for item in advertised if isinstance(item, str) and _NVIDIA_GPU_UUID.fullmatch(item)}
    requested = (resources or {}).get("gpu_ids")
    if isinstance(requested, list):
        return available & {str(item) for item in requested}
    # Without an explicit allocation, a worker advertising several devices
    # does not identify which one a conventional job will use.
    return available if len(available) == 1 else set()


def _resident_slots(capabilities: dict) -> int:
    value = capabilities.get("resident_gpu_slots", 1)
    return value if type(value) is int and value > 0 else 1


class ResidentLeaseMixin:
    def _physical_gpu_lease_admissible_in_connection(
        self, db, *, worker, resources: dict | None, resident: bool,
    ) -> bool:
        """Fence incompatible leases sharing a verifiable physical GPU.

        Unverifiable ordinals intentionally retain historic per-worker lease
        behavior. Resident slots may share only an explicitly opted-in UUID
        allocation with the same declared limit; conventional work stays
        exclusive against every resident and conventional peer on that UUID.
        """
        capabilities = json.loads(worker["capabilities_json"])
        candidate_ids = _physical_gpu_ids(capabilities, resources)
        if not candidate_ids:
            return True
        candidate_slots = _resident_slots(capabilities)
        rows = db.execute(
            """SELECT w.capabilities_json,j.parameters_json,j.resources_json
               FROM worker_leases l
               JOIN registered_workers w ON w.worker_id=l.worker_id
               LEFT JOIN jobs j ON j.job_id=l.job_id
               WHERE l.status='active'"""
        ).fetchall()
        peers = {gpu_id: 0 for gpu_id in candidate_ids}
        for row in rows:
            if row["capabilities_json"] is None or row["resources_json"] is None:
                continue
            active_capabilities = json.loads(row["capabilities_json"])
            active_resources = json.loads(row["resources_json"])
            shared = candidate_ids & _physical_gpu_ids(active_capabilities, active_resources)
            if not shared:
                continue
            parameters = json.loads(row["parameters_json"] or "{}")
            active_resident = parameters.get("resident_inference") is True
            if not resident or not active_resident:
                return False
            if candidate_slots <= 1 or _resident_slots(active_capabilities) != candidate_slots:
                return False
            for gpu_id in shared:
                peers[gpu_id] += 1
        return all(count < candidate_slots for count in peers.values())

    def resident_should_yield(self, worker_id: str) -> bool:
        """Check whether a compatible batch job should get the next turn."""
        with self._connection() as db:
            worker = db.execute("SELECT * FROM registered_workers WHERE worker_id=?", (worker_id,)).fetchone()
            if worker is None or worker["state"] == "disabled":
                return True
            pool = db.execute("SELECT * FROM worker_pools WHERE pool_id=?", (worker["pool_id"],)).fetchone()
            if pool is None or not pool["enabled"] or not pool["accepting_work"] or not worker["accepting_work"]:
                return True
            actions = set(json.loads(pool["allowed_actions_json"]))
            rows = db.execute(
                """SELECT action, work_unit_json FROM jobs WHERE worker_pool_id=? AND status='queued'
                   AND work_unit_json IS NOT NULL AND storage_retry_at IS NULL""",
                (worker["pool_id"],),
            )
            return any(row["action"] in actions and self._worker_can_execute_unit(
                worker, json.loads(row["work_unit_json"]),
            ) for row in rows)

    def start_resident_lease(self, *, worker_id: str, worker_token: str, artifact: dict) -> dict:
        ref = self._model_artifact_ref_for_inference(artifact)
        job_id, attempt_id = str(uuid.uuid4()), str(uuid.uuid4())
        parameters = {"resident_inference": True, "model_artifact_id": ref.artifact_id}
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            worker = self._authenticate_registered_worker(db, worker_id, worker_token, require_runtime_admission=True)
            if not self._worker_accepts_work(db, worker):
                raise ValueError("Worker or pool is paused")
            capabilities = json.loads(worker["capabilities_json"])
            gpu_id = resident_gpu({"capabilities": capabilities})
            actions = db.execute("SELECT allowed_actions_json FROM worker_pools WHERE pool_id=?", (worker["pool_id"],)).fetchone()
            if gpu_id is None or actions is None or "infer" not in json.loads(actions[0]):
                raise PermissionError("Worker pool does not admit resident inference")
            unit = WorkUnit(
                work_unit_id=job_id, attempt_id=attempt_id, specification_id=job_id, action="infer",
                inputs={"model": ref}, configuration=None,
                staging=ArtifactRef("staging", job_id, revision=attempt_id),
                resources={"gpu_count": 1, "gpu_ids": [gpu_id]}, parameters=parameters,
            )
            now = _now()
            db.execute(
                """INSERT INTO jobs(job_id,oracle_serve_url,action,parameters_json,resources_json,work_unit_json,
                   work_unit_sha256,worker_pool_id,status,submitted_at,updated_at,max_retries)
                   VALUES(?,?,'infer',?,?,?,?,?,'queued',?,?,0)""",
                (job_id, f"pull://{worker['pool_id']}", json.dumps(parameters), json.dumps(unit.resources),
                 unit.canonical_json(), unit.sha256, worker["pool_id"], now, now),
            )
            lease = self._acquire_worker_lease_in_connection(
                db, worker=worker, work_unit_id=job_id, job_id=job_id, ttl_seconds=60,
            )
            return {"lease": lease, "model_ref": ref.to_dict(), "gpu_id": gpu_id}

    def resident_lease_ready(self, lease_id: str) -> None:
        now = _now()
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT job_id FROM worker_leases WHERE lease_id=? AND status='active'", (lease_id,)).fetchone()
            if row is None:
                raise ValueError("Resident allocation expired")
            db.execute("UPDATE jobs SET status='running',remote_status='running',started_at=?,updated_at=? WHERE job_id=?",
                       (now, now, row["job_id"]))
            db.execute("UPDATE execution_attempts SET status='running',started_at=?,updated_at=? WHERE lease_id=?",
                       (now, now, lease_id))
            self._record_job_event_in_connection(db, row["job_id"], "resident_ready", "Resident inference is ready", {})

    def finish_resident_lease(self, lease_id: str, *, failed: bool) -> None:
        """Release only after the worker confirms its resident process stopped."""
        now = _now()
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                """SELECT l.*,j.cancel_requested_at FROM worker_leases l JOIN jobs j USING(job_id)
                   WHERE l.lease_id=? AND l.status='active'
                   AND json_extract(j.parameters_json,'$.resident_inference')=1""", (lease_id,),
            ).fetchone()
            if row is None:
                return
            status = "cancelled" if row["cancel_requested_at"] else "failed" if failed else "completed"
            error = "Resident inference runtime failed to start or exited" if failed else None
            db.execute("UPDATE worker_leases SET status='released',outcome=?,released_at=?,updated_at=? WHERE lease_id=?",
                       (status, now, now, lease_id))
            db.execute("UPDATE jobs SET status=?,remote_status=?,error=?,completed_at=?,updated_at=? WHERE job_id=?",
                       (status, status, error, now, now, row["job_id"]))
            db.execute("UPDATE registered_workers SET state='idle',last_seen_at=?,updated_at=? WHERE worker_id=? AND state='leased'",
                       (now, now, row["worker_id"]))
            self._finish_execution_attempt_in_connection(
                db, lease_id, status=status,
                classification={"cancelled": "cancelled", "failed": "infrastructure", "completed": "success"}[status],
                error=error, now=now,
            )
            self._record_job_event_in_connection(db, row["job_id"], "resident_released", "Resident inference stopped", {})

    def resident_stop_requested(self, lease_id: str) -> bool:
        with self._connection() as db:
            row = db.execute(
                """SELECT j.cancel_requested_at FROM worker_leases l JOIN jobs j USING(job_id)
                   WHERE l.lease_id=? AND l.status='active' AND l.expires_at>?""", (lease_id, _now()),
            ).fetchone()
            return row is None or row["cancel_requested_at"] is not None
