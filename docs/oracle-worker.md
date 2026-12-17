# Oracle worker

`oracle-worker` is the disposable execution process for Oracle Builder. It has
no HTTP execution API, catalog, queue, artifact store, or output directory of
its own. It registers with an Orchestrator worker pool, pulls sealed work,
materializes only granted artifacts into private scratch space, and publishes
staged results back to the Orchestrator.

Worker artifact downloads use low-compression zstd when a worker sends
`X-Oracle-Artifact-Compression: zstd`. The Orchestrator serves gzip at level 4 to older
workers that omit the header. Compression applies to the transport archive.
The worker still verifies the extracted artifact against the content digest when
the grant supplies one.

The supported invocation is the pull-worker command itself. Historical
`oracle-serve`, subcommands, and role-based HTTP worker modes are not part of
this release.

Workers heartbeat while their supervisor owns directives and leases. New
resumable workers should advertise the matching V2 control capability; inference
shard and merge units additionally require `inference_shards_v1`. Existing V1
workers should be drained and upgraded, never rewritten while active.

## Start a training worker

An operator creates a pool through the Orchestrator API or `oracle worker
pool-create`. The pool creation response returns a join token once. Store that
token in deployment secret management, not in a WorkUnit or browser.

```bash
# Read the one-time pool token from your deployment secret store; do not put it
# in shell history or a process argument list.
export ORACLE_BUILDER_WORKER_REGISTRATION_TOKEN="$(< /run/secrets/oracle-pool-token)"

oracle-worker \
  --orchestrator-url https://orchestrator.example \
  --pool-id POOL_ID \
  --name gpu-01 \
  --credentials-file /var/lib/oracle-worker/identity.json \
  --scratch-root /var/lib/oracle-worker/scratch \
  --executor train \
  --capability cpu_capacity=16
```

On its first start, the worker exchanges the join token for a server-issued
worker credential and stores it in `--credentials-file` with owner-only file
permissions. Later starts reuse that credential. Delete that file only when
intentionally replacing the worker identity.

`--executor train` is a fixed adapter for the versioned training contract. It
calls the typed `TrainingRequest` library boundary directly with a materialized
frozen dataset and resolved TOML configuration. It never mutates `sys.argv`,
constructs a command from a WorkUnit, or accepts an output path from the
control plane. `--executor package` is a deterministic smoke-test executor that
only publishes a manifest. A worker advertises exactly the actions enabled by
its fixed `--executor` options.

## Runtime guarantees

- A worker receives a lease only for an allowed action and compatible declared
  resources.
- Artifact download grants are one-use and bound to the worker and lease.
- The runtime acknowledges before execution, renews its lease while executing,
  records idempotent progress events, and uploads only a staging archive.
- Output publication is a separate, resumable phase. The worker writes its
  archive to private disk, sends bounded 8 MiB parts, and the Orchestrator
  records their digests before it accepts finalization. Neither side buffers a
  multi-gigabyte archive in memory.
- The Orchestrator validates, publishes, scans, and indexes a completed
  training run; workers never select a final output path.
- Scratch is private and disposable. Long-lived datasets, configurations,
  work-unit records, leases, and artifacts remain under Orchestrator control.

Each lease is also a durable execution attempt. Completed action failures are
scientific failures and are terminal. The control plane permits exactly one
automatic retry only after an infrastructure loss (lease expiry or release
without a sealed result); a second loss requires operator review. Workers
check for durable cancellation requests between materialization, execution,
and publication, and report a terminal cancelled attempt without publishing
output. Liveness reconciliation marks silent workers offline and uses that
same bounded recovery policy for their active lease.

## Parallel GPU inference

Choose **Parallel GPUs** when submitting inference in Oracle Builder, or set
`parallel_gpu: true` with a positive `shard_size` in the inference-run API.
Each shard requires one GPU. Register one inference worker per GPU in the selected
pool and restrict each worker process or container to its assigned device. The
Orchestrator queues shards independently and publishes a single results artifact
after every shard has committed. A CPU worker in the same pool can run the
final merge.

A supervised worker keeps one pinned model loaded between consecutive shards of
the same run. It releases the model before unrelated work, after an interrupted
lease, or after the inference process has been idle for two minutes.
`inference_model_reused` in the job events confirms a shard reused the loaded model.

## Recovering a completed output publication

If execution succeeds but publication cannot complete, the worker retains a
private recovery directory below `--scratch-root/recovery`. It contains the
archive and owner-only metadata, but never a credential or a host path. The
job must not be rerun solely for this condition. Once connectivity and the
lease credential are available, resume the transfer and finish the existing
lease:

```bash
oracle-worker \
  --orchestrator-url https://orchestrator.example \
  --credentials-file /var/lib/oracle-worker/identity.json \
  --recover-output /var/lib/oracle-worker/scratch/recovery/RECOVERY_ID
```

The registered worker identity receives a fresh short-lived recovery token for
its own pending lease; no raw lease token is kept in recovery metadata. The
command queries the durable upload session, skips already accepted parts,
verifies the final archive digest, and only then completes the lease. It
removes recovery files only after successful publication. Use this for a
publication interruption; a failed scientific execution remains a distinct,
terminal failure.

`--once` performs at most one polling/execution cycle, and `--max-jobs N`
makes a bounded batch worker. These are useful for CI, containers, and managed
platform jobs. A normal deployment runs continuously under the platform's
process supervisor. The local pull-worker lifecycle provider can start this
fixed process shape from an operator-owned deployment declaration; remote
providers should translate that declaration to Docker, VM, or Kubernetes
resources without adding SSH or arbitrary shell access to the Orchestrator.

## Launch a worker from the Web GUI

Open **Workers**, choose a node profile and worker pool, enter a name, and
select **Launch worker**. The deployment row shows the process status
separately from worker registration. A running container must still register
with its pool before it can claim work. A profile can be limited to the pool
whose join token it uses. The pool must have a free registration slot.

For a remote node, configure an authenticated Docker context for the Docker
client used by the Orchestrator. If the Orchestrator is containerized, its
Docker client needs access to that context and any associated credentials.
On the remote host, provision the worker image and network, create the
identity and scratch directories, and place the pool join token in a dedicated
directory readable by the worker container. For a GPU profile, the daemon must
support `docker run --gpus`, and the image must contain a TensorFlow/CUDA
runtime compatible with the node's GPU. Use a worker API URL reachable
from that node that preserves worker bearer authentication. The Web GUI API
proxy attaches its own operator authorization and is intended for browser
traffic. Keep each profile ID tied to its original node.

Add a profile to the Orchestrator's profile file, for example:

```json
{
  "profile_id": "plankline-9-gpu-0",
  "node": "Plankline 9",
  "provider": "docker",
  "pool_id": "REPLACE_WITH_POOL_UUID",
  "orchestrator_url": "https://oracle.example.net",
  "credentials_root": "/var/lib/oracle-worker/credentials",
  "scratch_root": "/var/lib/oracle-worker/scratch",
  "registration_token_file": "/var/lib/oracle-worker/bootstrap/pool-token",
  "executors": ["train", "infer"],
  "capabilities": {"gpu_ids": "GPU-REPLACE_WITH_UUID", "cpu_capacity": "8"},
  "docker": {
    "context": "plankline-9",
    "image": "oracle-builder/worker:approved",
    "network": "bridge",
    "resource_args": ["--gpus", "device=GPU-REPLACE_WITH_UUID"]
  }
}
```

The Orchestrator reads profiles at startup. The browser can discover their
display name, allowed actions, and pool binding through
`GET /v1/worker-deployment-profiles`. Launch requests supply the profile ID,
pool ID, and worker name.

## Manage workers and pools from the Web GUI

Open **Workers** with an operator token on a secured Orchestrator.

- **Worker deployments** starts and stops managed worker processes through
  their configured node profiles. Stopping a deployment cancels automatic
  restart. If a worker is busy, pause new work and wait for its leases to
  finish before stopping the process to avoid interrupting the current job.
- **Worker pools** pauses or resumes admission for an entire pool. Queued
  work waits while admission is paused, and workers can finish their leases.
- **Registered workers** pauses or resumes admission for a single worker,
  including workers launched outside the Orchestrator. The process lifecycle
  of an externally launched worker stays with its launcher. Resuming a pool
  preserves the pause state of individual workers.
- **Leases and outputs** shows ten leases at a time, newest first. Use
  **Previous** and **Next** to browse the history.

## Managed deployments

The Orchestrator can own the desired lifecycle of fixed pull-worker profiles.
Profiles are an operator-local JSON file passed to
`oracle-orchestrator --worker-deployment-profiles FILE` (or the
`ORACLE_WORKER_DEPLOYMENT_PROFILES` environment variable). They are never sent
from the browser: the deployment API records only `profile_id`, pool, name,
and desired state.

```json
{
  "profiles": [{
    "profile_id": "demo-local-train",
    "provider": "local-process",
    "orchestrator_url": "http://127.0.0.1:8110",
    "credentials_root": "/srv/oracle/worker-identities",
    "scratch_root": "/srv/oracle/worker-scratch",
    "registration_token_file": "/run/secrets/oracle-pool-token",
    "executors": ["train"],
    "capabilities": {"cpu_capacity": "4"}
  }]
}
```

The local provider starts only the fixed `oracle-worker` vector described by
this profile. The raw token is absent from SQLite, CLI arguments, and the
deployment API. Start it with `oracle deployment create --name demo-local-1
--worker-pool POOL_ID --profile demo-local-train`, then `oracle deployment
start DEPLOYMENT_ID`. Keep the token file owner-readable only and remove it
after initial registration. See the [non-container demo deployment guide](../deploy/demo/README.md)
for persistent paths, TLS, backup, and recovery steps.

For Docker, use an operator-owned profile with `provider: "docker"`, a fixed
image, private Docker network, absolute host roots for credentials/scratch,
and a read-only bootstrap-token mount. The Orchestrator's Docker provider may
then create only the fixed worker image and argument vector selected by that
profile. The complete Compose configuration and its Docker-socket tradeoff are
documented in the [Docker demo deployment guide](../deploy/docker/README.md).

## Training resource diagnostics

Training status reports the execution process's open descriptor count, soft and
hard descriptor limits, and thread count where the platform exposes them. The
counts are sampled at most once every 30 seconds and contain no file paths. A
warning is written to stderr when descriptor use reaches 80% of the soft
limit. These are per-process measurements; inspect the execution child, not only
the parent worker, when investigating a failure.

Worker CPU capacity is an admission declaration and is not itself a limit on
TensorFlow, OpenMP, or BLAS thread pools. Operators can set
`TF_NUM_INTRAOP_THREADS`, `TF_NUM_INTEROP_THREADS`, `OMP_NUM_THREADS`, and
`OPENBLAS_NUM_THREADS` in the worker environment before it starts. These
settings also affect subprocesses. Benchmark representative models and input
pipelines before selecting values: each library may create additional threads
and overly restrictive limits can reduce throughput. Check the container CPU
quota and the actual training child thread count alongside throughput and GPU
utilization. Likewise, size the worker's open-file limit based on measured peak
usage and headroom; increasing it does not repair a descriptor leak.
# Supervision and upgrades

Pull workers send routine heartbeats while a supervisor controls model execution.
Pause and yield stop at the next supported checkpoint: epoch/cycle boundaries
initially, and ordered CPU batch steps only where the work unit advertises that
support. `stop_now` may not create a new checkpoint. Drain and upgrade existing
V1 workers before enabling resumable work; active V1 jobs keep their original
contract and are never forcibly rewritten.

## Scratch cleanup

Workers can clone verified cached files on Linux filesystems with copy-on-write
support. The private copy keeps its own inode, so training can change it without
changing the cached input. Other filesystems use ordinary copies. For resumed
training, the worker moves its private checkpoint into the run directory.

The worker releases materialized inputs before packing results. Once the
checksummed output archive and its recovery record are durable, the worker
removes the expanded staging tree. A failed publication can still resume from
the retained archive.

Workers check their local caches once per minute between leases or publication
attempts. Inactive entries expire after seven days. Under pressure, the worker
evicts least-recently-used disposable entries toward a 4 GiB free-space target.
Quarantined artifacts and abandoned cache downloads expire after a day, or
earlier under pressure. The worker skips cache entries whose locks are in use
and preserves recovery archives and published artifacts.

## Storage exhaustion recovery

A sequential training unit that runs out of scratch space keeps its last
committed checkpoint and waits for storage before using its infrastructure
retry. Upgraded workers report scratch capacity with their lease polls. A
compatible worker with space can pick up the same unit once the orchestrator's
artifact and control volumes have space. The minimum capacity check is 1 GiB
available and 128 free inodes where inode counts are available. The queue
shows **Waiting for storage** while the retry is held.

When output has already been archived, an HTTP 507 during publication defers
the upload. The worker retains the archive and resumes the upload with the
same part hashes after space is available. Training does not run again for
that publication.

After restoring capacity, use **Retry storage-blocked runs** in the training
queue to preview and requeue terminal failures with explicit storage evidence.
From the CLI, preview with `oracle job storage-retries` and pass the
listed IDs to `oracle job retry-storage JOB_ID [JOB_ID ...]`.
Deploy the orchestrator upgrade before upgrading workers so it can accept the
typed failure completions.


## Resident inference on GPU workers

Launch one inference-capable pull worker per GPU and expose only that GPU to
the worker container. Upgraded workers automatically offer resident inference
when idle. They connect outbound to the Orchestrator, receive a leased model
reference, and download it using the lease's artifact grant. Separate GPUs
serve independent requests concurrently. If a compatible batch job is waiting,
resident inference drains dispatched requests, unloads the model, and gives
the worker back to the batch scheduler. A warm allocation also releases its
GPU after an idle interval.

The Orchestrator and worker negotiate a bounded number of outstanding
prediction requests for the same model. The worker can receive and decode
requests while the GPU is busy, while returning responses in request order.
An older worker uses the lookahead capacity it advertises.

The fleet prefers idle workers already serving the same sealed artifact and
uses their spare lookahead capacity for short bursts. Sustained demand can
use additional GPUs. A cold request can reclaim an idle GPU before the warm
model's expiration. The scheduler weighs recent use and observed warmup
cost, and gives an aging cold request a turn at the next idle boundary.
A worker confirms model shutdown before its next lease starts. After a
load failure, the fleet briefly favors other workers for that artifact.

Each worker with unambiguous NVIDIA memory telemetry saves batch
calibration under its scratch directory. Profiles are scoped to the
artifact fingerprint, GPU configuration, driver, and runtime version.
On reload, measured peak VRAM and current free VRAM suggest an initial
batch size. A real warmup pass and OOM backoff still determine the safe
limit. Upgraded workers split a larger admitted inference request into
their locally verified batch size and return one ordered response.

Resident allocations appear on Workers in the lease list and count as active
leases on Live Dashboard. The lease tracks the GPU and worker. It has no
published artifact because the predictions are returned to the API caller.

For Docker deployments with upgraded GPU workers, set
`ORACLE_RESIDENT_FLEET_ONLY=1` on the Orchestrator so the built-in loopback
runtime does not reserve a GPU alongside those workers. Keep the worker-side
inference capability enabled in the pools that should serve resident requests.
