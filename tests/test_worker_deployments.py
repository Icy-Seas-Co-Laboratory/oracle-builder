from __future__ import annotations

import subprocess
import json

from fastapi.testclient import TestClient

from oracle_builder.orchestration.api import create_app
from oracle_builder.orchestration.lifecycle import (
    DockerPullWorkerProfile,
    DockerPullWorkerProvider,
    PullWorkerDeploymentProfile,
    WorkerStatus,
)
from oracle_builder.orchestration.service import Orchestrator
from oracle_builder.orchestration.cli import load_deployment_profiles


class Provider:
    def __init__(self) -> None:
        self.started = []
        self.stopped = []

    def start(self, spec):
        self.started.append(spec)
        return WorkerStatus(spec.worker_id, "running", None, "test://worker")

    def stop(self, worker_id, *, timeout_seconds=10.0):
        self.stopped.append((worker_id, timeout_seconds))
        return WorkerStatus(worker_id, "stopped", None, "test://worker")

    def status(self, worker_id):
        return None


def _orchestrator(tmp_path):
    profile = PullWorkerDeploymentProfile(
        profile_id="gpu", provider="test", orchestrator_url="https://control.example",
        credentials_root=str(tmp_path / "credentials"), scratch_root=str(tmp_path / "scratch"),
        executors=("train",), registration_token_file=str(tmp_path / "pool-token"), capabilities={"gpu": "1"},
    )
    provider = Provider()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return Orchestrator(tmp_path / "control.sqlite", workspace_root=workspace,
                        deployment_profiles={"gpu": profile}, deployment_providers={"test": provider}), provider


def test_deployment_persists_only_profile_reference_and_recovers_missing_instance(tmp_path):
    orchestrator, provider = _orchestrator(tmp_path)
    pool = orchestrator.create_worker_pool(name="GPU", allowed_actions=["train"])
    deployment = orchestrator.create_worker_deployment(name="GPU one", pool_id=pool["pool_id"], profile_id="gpu")
    assert deployment["profile_id"] == "gpu"
    assert "credentials_root" not in deployment
    started = orchestrator.start_worker_deployment(deployment["deployment_id"])
    assert started["desired_state"] == "running"
    assert provider.started[0].credentials_file.endswith(f"{deployment['deployment_id']}.json")
    assert orchestrator.reconcile_worker_deployments()[0]["state"] == "running"
    assert len(provider.started) == 2
    stopped = orchestrator.stop_worker_deployment(deployment["deployment_id"])
    assert stopped["desired_state"] == "stopped"


def test_deployment_routes_are_operator_protected_and_accept_no_paths(tmp_path):
    orchestrator, _provider = _orchestrator(tmp_path)
    pool = orchestrator.create_worker_pool(name="GPU", allowed_actions=["train"])
    token = "operator-token"
    import hashlib
    app = create_app(orchestrator, role_tokens={"operator": hashlib.sha256(token.encode()).hexdigest()})
    with TestClient(app) as client:
        assert client.post("/v1/worker-deployments", json={"name": "gpu", "pool_id": pool["pool_id"], "profile_id": "gpu"}).status_code == 401
        response = client.post("/v1/worker-deployments", headers={"Authorization": f"Bearer {token}"}, json={"name": "gpu", "pool_id": pool["pool_id"], "profile_id": "gpu", "command": "bad"})
        assert response.status_code == 422


def test_docker_provider_mounts_token_file_without_token_value(tmp_path):
    credential_root, scratch_root = tmp_path / "credentials", tmp_path / "scratch"
    credential_root.mkdir(); scratch_root.mkdir()
    token = tmp_path / "pool-token"; token.write_text("secret", encoding="utf-8")
    seen = []
    def runner(command, **kwargs):
        seen.append(command)
        return subprocess.CompletedProcess(command, 0, "container-id\n", "")
    profile = DockerPullWorkerProfile(image="oracle-worker:test", credentials_root=str(credential_root), scratch_root=str(scratch_root), registration_token_file=str(token))
    provider = DockerPullWorkerProvider(profile, runner=runner)
    spec = PullWorkerDeploymentProfile("gpu", "docker", "https://control.example", str(credential_root), str(scratch_root), ("train",), str(token)).spec_for("deploy-1", "GPU", "pool")
    provider.start(spec)
    command = next(command for command in seen if command[1] == "run")
    assert "secret" not in command
    assert "--mount" in command and "pool-token" in command
    assert f"type=bind,src={tmp_path},dst=/oracle/secrets,readonly" in command


def test_cli_loads_fixed_docker_profiles_without_persisting_unsafe_fields(tmp_path):
    document = {
        "profiles": [{"profile_id": "gpu", "provider": "docker", "orchestrator_url": "https://control.example",
                      "credentials_root": str(tmp_path / "credentials"), "scratch_root": str(tmp_path / "scratch"),
                      "executors": ["train"], "docker": {"image": "oracle-worker:test"}}]
    }
    source = tmp_path / "profiles.json"; source.write_text(json.dumps(document), encoding="utf-8")
    profiles, providers = load_deployment_profiles(str(source))
    assert profiles["gpu"].provider == "docker:gpu"
    assert "docker:gpu" in providers


def test_remote_worker_profile_is_listed_safely_and_launches_on_its_context(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    database = tmp_path / "control.sqlite"
    base = Orchestrator(database, workspace_root=workspace)
    allowed = base.create_worker_pool(name="server-compute", allowed_actions=["train", "infer"])
    other = base.create_worker_pool(name="other", allowed_actions=["train", "infer"])
    # Local aliases would resolve elsewhere. With a remote context, use paths
    # as seen by the daemon, even when they happen to exist locally.
    remote_root = tmp_path / "remote"
    local_target = tmp_path / "local"
    local_target.mkdir()
    remote_root.symlink_to(local_target, target_is_directory=True)
    document = {"profiles": [{
        "profile_id": "plankline-9-gpu-0", "node": "Plankline 9", "provider": "docker",
        "pool_id": allowed["pool_id"], "orchestrator_url": "https://control.example/worker-api",
        "credentials_root": str(remote_root / "credentials"), "scratch_root": str(remote_root / "scratch"),
        "registration_token_file": str(remote_root / "bootstrap" / "pool-token"),
        "executors": ["train", "infer"], "capabilities": {"gpu_ids": "GPU-remote"},
        "docker": {"image": "example/worker:tested", "context": "plankline-9-context"},
    }]}
    config = tmp_path / "remote-profiles.json"
    config.write_text(json.dumps(document), encoding="utf-8")
    profiles, providers = load_deployment_profiles(str(config))
    seen = []

    def runner(command, **kwargs):
        seen.append(command)
        if "inspect" in command:
            return subprocess.CompletedProcess(command, 1, "", "missing")
        return subprocess.CompletedProcess(command, 0, "", "")

    profile_id = "plankline-9-gpu-0"
    key = profiles[profile_id].provider
    providers[key] = DockerPullWorkerProvider(providers[key].profile, runner=runner)
    orchestrator = Orchestrator(database, workspace_root=workspace, deployment_profiles=profiles, deployment_providers=providers)
    with TestClient(create_app(orchestrator)) as client:
        payload = client.get("/v1/worker-deployment-profiles").json()
        assert payload == {"profiles": [{
            "profile_id": profile_id, "node": "Plankline 9", "pool_id": allowed["pool_id"], "actions": ["train", "infer"],
        }]}
        fields = {"name": "remote-gpu", "profile_id": profile_id}
        assert client.post("/v1/worker-deployments", json={**fields, "pool_id": other["pool_id"]}).status_code == 422
        response = client.post("/v1/worker-deployments", json={**fields, "pool_id": allowed["pool_id"]})
        assert response.status_code == 201, response.text
        start = client.post(f"/v1/worker-deployments/{response.json()['deployment_id']}:start")
        assert start.status_code == 200, start.text
        assert start.json()["state"] == "running"
    assert all(command[:3] == ("docker", "--context", "plankline-9-context") for command in seen)
    started = next(command for command in seen if command[3] == "run")
    assert f"type=bind,src={remote_root / 'credentials'},dst=/oracle/credentials" in started
    assert "https://control.example/worker-api" in started
    assert "gpu_ids=GPU-remote" in started


def test_fleet_admission_mutations_require_an_operator_token(tmp_path):
    import hashlib

    orchestrator, _ = _orchestrator(tmp_path)
    pool = orchestrator.create_worker_pool(name="GPU", allowed_actions=["train"])
    worker = orchestrator.register_worker(
        pool_id=pool["pool_id"], name="pull worker", registration_token=pool["registration_token"],
    )
    operator = "operator-token"
    app = create_app(orchestrator, role_tokens={"operator": hashlib.sha256(operator.encode()).hexdigest()})
    with TestClient(app) as client:
        for path in (f"/v1/worker-pools/{pool['pool_id']}/admission",
                     f"/v1/worker-admission/{worker['worker_id']}"):
            body = {"accepting_work": False}
            assert client.post(path, json=body).status_code == 401
            assert client.post(path, json=body, headers={
                "Authorization": f"Bearer {worker['worker_token']}",
            }).status_code == 401
            response = client.post(path, json=body, headers={"Authorization": f"Bearer {operator}"})
            assert response.status_code == 200
            assert response.json()["accepting_work"] is False
            assert not any("token" in key for key in response.json())
    assert not orchestrator.worker_pool(pool["pool_id"])["accepting_work"]
    assert not orchestrator.registered_worker(worker["worker_id"])["accepting_work"]


def test_stop_cancels_restart_when_provider_has_no_instance(tmp_path):
    orchestrator, provider = _orchestrator(tmp_path)
    pool = orchestrator.create_worker_pool(name="GPU", allowed_actions=["train"])
    deployment = orchestrator.create_worker_deployment(name="GPU one", pool_id=pool["pool_id"], profile_id="gpu")
    identity = deployment["deployment_id"]
    orchestrator.start_worker_deployment(identity)

    def missing(worker_id, **_):
        raise KeyError(worker_id)

    provider.stop = missing
    stopped = orchestrator.stop_worker_deployment(identity)
    assert stopped["desired_state"] == "stopped"
    orchestrator.reconcile_worker_deployments()
    assert len(provider.started) == 1
