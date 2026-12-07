# Oracle Builder: Tauri application implementation plan

Date: 2026-12-06. Status: implementation in progress. The Tauri shell, secure
Node sidecar, local supervisor, worker lifecycle controls, packaging scripts,
and cross-platform CI workflow are implemented; packaged application installs,
signing/notarization, accelerator qualification, and the acceptance matrix
remain unverified.

Deliver one **Oracle Builder** Tauri 2 application, alongside the separate
**Pelagia Server** and **Pelagia Client** applications described in the
[Pelagia plan](../../Pelagia/docs/v2/desktop-applications-plan.md). The companion
link assumes the existing sibling checkouts. Oracle Builder remains a separate
product, Python environment, data store, and service boundary.

## Intended application

Reuse the existing Svelte GUI for model definition, dataset preparation,
verification, queueing, training, review/evaluation, artifacts, and operations.
Add native connection, file, tray, and local runtime controls. Do not rewrite
the orchestration or scientific runtime in Rust.

Support two explicit operating modes in the same Tauri application:

| Mode | Desktop responsibility | Runtime responsibility |
|---|---|---|
| Connect to a server | Connect to a selected authorized orchestrator and show its capabilities, workers, jobs, and artifacts | Existing external/headless services own execution. The first beta includes the combined private runtime payload but leaves it stopped in remote mode; a smaller remote-only package remains future work |
| Local workstation | Configure and manage one explicitly owned local instance; full GUI plus tray status and runtime administration | Separately supervised orchestrator, resident inference runtime, and profile-managed pull workers, with persistent SQLite/artifact/credential paths |

There is one Oracle Tauri application, not separate Oracle client and server
Tauri applications. The local runtime is a headless service component; it can
also serve Pelagia and other clients while the Oracle GUI is closed.

```mermaid
flowchart LR
    Desktop[Oracle Builder - Tauri] -->|Scoped authenticated API transport| Orchestrator[Oracle orchestrator]
    Desktop -->|Local mode only: service control| Runtime[Headless runtime supervisor]
    Runtime --> Orchestrator
    Runtime --> Inference[Resident inference runtime]
    Orchestrator -->|Existing deployment lifecycle| Workers[Registered pull workers]
    Workers -->|Outbound polling and artifact transfer| Orchestrator
    Orchestrator --> Inference
    Pelagia[Pelagia Server] -->|Established inference and artifact contracts| Orchestrator
```

## Existing foundations and implementation gaps

Findings refer to the current working tree, including ongoing uncommitted
inference/artifact changes. File references identify reuse points; nearby tests
were inspected during planning, not rerun as desktop validation.

| Area | Existing evidence | Desktop work |
|---|---|---|
| Scientific UI | `webgui/src/routes/+page.svelte`, shared views, `webgui/README.md` | Reuse workflows and state; add a desktop build/platform adapter rather than duplicating views |
| Server dependency | `webgui/svelte.config.js` uses `adapter-node`; `routes/api/[...path]/+server.ts` is a server-side streaming proxy with a private operator token | Retain the packaged Node sidecar for the beta transport: it preserves the scoped proxy, streaming, and private token without a rushed static rewrite |
| Non-JSON traffic | `webgui/src/lib/api.ts`, `operational-refresh.ts`, model catalog client, image/download URLs | Cover native EventSource replacement/forwarding, binary imagery, resumable uploads, and streamed downloads; changing one JSON helper is insufficient |
| Deployment API | `oracle_builder/orchestration/api.py` exposes create/list/show/start/stop/reconcile under `/v1/worker-deployments` | Wire creation and lifecycle controls into the GUI; select operator-owned profiles rather than exposing executable paths or shell commands |
| Providers | `orchestration/lifecycle.py`, `orchestration/cli.py`, `service.py` support fixed local-process and Docker profiles | Configure local profiles, logging and runtime executable identity; retain Docker as an optional external dependency |
| Existing operations UI | `webgui/src/lib/OperationsView.svelte` displays deployment and heartbeat status | Add controlled lifecycle actions and distinguish desired state, process state, and worker readiness |
| Execution commands | `orchestration/worker_control.py`, `worker/supervisor.py`, and WorkerFleetView support durable job commands and child-process supervision | Keep checkpoint-aware job control distinct from worker/service termination; validate descendant cleanup in the packaged runtime |
| Local launcher | `scripts/start_oracle_stack.sh` starts orchestrator, inference, local workers and Vite, with runtime setup and accelerator selection | Replace development orchestration with a persistent service owner; do not run npm dev or resynchronize packages on every app launch |
| Packaging | `pyproject.toml` requires TensorFlow/Keras and declares separate Metal/CUDA extras | Qualify private runtime packages per target; remote-only use must not require the ML environment |
| Regression evidence | `tests/test_worker_lifecycle.py`, `test_worker_deployments.py`, `test_worker_control.py`, `test_managed_workers.py`, `test_stack_launcher.py`, and web telemetry tests | Extend current tests and add packaged-app/service recovery checks; old `/v1/managed-workers` routes are retired and must not be revived |

## Desktop shell and frontend integration

Add `apps/desktop/` with its own Tauri identifier, capabilities, native
connection/runtime code, and installer configuration. Keep `webgui/` as the
single scientific UI source, with separate Node-web and static-desktop build
profiles and output directories. Extract a shared package only where needed;
do not create a second model/queue/review implementation.

The first transport spike must preserve the current proxy's properties:

- Operator tokens remain outside ordinary WebView storage and are associated
  with one explicit orchestrator address. Browser-supplied authorization must
  not override the connection credential. Support existing role-token behavior;
  this plan does not presume a new account/login service already exists.
- Forward only supported API paths to an approved connection. Validate endpoint
  changes and redirects before sending credentials. Keep production remote
  connections on HTTPS and local connections on verified loopback endpoints.
- Preserve resumable/chunked uploads, streaming downloads, response headers,
  errors, cancellation, and event reconnection. Avoid turning large binary
  artifacts into JSON/base64 copies across IPC.
- Audit every `/api` reference, EventSource, model-catalog fetch, image/media
  source, and download link. A native JSON transport alone cannot replace the
  current same-origin server proxy.
- Constrain native HTTP/file/shell capabilities and navigations. Open external
  links through the OS; remote content receives no local service-control powers.

Prefer a native transport/broker with bundled static UI. If a short initial
prototype uses the production-built Node server as a sidecar, record its local
authentication and lifecycle policy and whether it remains in the release.
Do not claim Node-free distribution until the static build and full transfer
matrix pass. Preserve the existing browser proxy and its credential boundary.

Native features include explicit open/save locations, transfer progress and
cancel, bounded logs, notifications, theme/window preferences, and connection
profiles. For remote mode, a selected local path is uploaded through supported
contracts; it is not sent as though the remote server can read the client disk.

## Local runtime and tray behavior

### Service ownership

Use a headless runtime supervisor with persistent instance configuration and
an OS-service adapter. Start with macOS Apple Silicon as the recommended first
workstation target; qualify Linux x86-64 next. Remote-client builds on Windows
are a separate target from local Windows training support.

The OS service manager owns the runtime. The runtime owns the orchestrator and
resident inference service; the orchestrator's existing deployment machinery
owns admitted local pull workers. Record and test that hierarchy so there are
no competing shell, desktop, service and API restart loops.

Starting or stopping an unavailable orchestrator requires a local native
service-control path. Use OS service-control permissions and, where necessary,
an owner-protected socket/named pipe. Once running, use the normal authenticated
deployment API for worker control. Do not introduce a public arbitrary process
launcher or connect the WebView directly to worker hosts.

The process provider currently tracks processes in its own instance; it is not
a general process-discovery/adoption mechanism. Persistent desired-running state
alone is not sufficient to safely restart workers after a supervisor crash.
Before reconnect/restart, prove ownership using instance/process birth identity
or terminate/reap the owned service group through the OS supervisor. Never
start a replacement while an uncertain original may still execute. Reconcile
registration, leases and artifact publication before declaring recovery complete.

Capture bounded, redacted per-service/worker logs. The local provider currently
discards worker stdout/stderr; make owned desktop deployments diagnosable without
logging registration tokens, operator tokens or input payloads.

### Start, drain, stop, and readiness

Startup validates paths and runtime versions, obtains a single-instance lock,
opens the configured database/artifact store, starts and checks the orchestrator
and inference service, then reconciles configured worker deployments. Worker
process existence does not mean registration or accelerator readiness. Readiness
must report dependency/capability failures rather than advertise successful GPU
support merely because a device was detected.

Persist pool/deployment identities and owner-only worker credentials across
app restarts. Bootstrap registration secrets are one-time inputs, not preferences
or command-line arguments. Preserve existing reverification requirements when
worker identity, runtime version or capabilities change.

| Action | Intended behavior |
|---|---|
| Close main window | Hide to tray in local mode; do not stop training, inference, or the API |
| Quit desktop application | Exit the GUI/tray while a service-managed local runtime continues; say so explicitly |
| Start/stop worker | Use existing deployment APIs; stopping a process is visibly distinct from safely draining/checkpointing work |
| Drain worker/runtime | Prevent new work, request supported checkpoint/yield behavior or wait for completion, observe command application and pending publication, then stop owned processes |
| Force stop | Separate action with current-work consequences; apply existing fencing and recovery rules without promising a new checkpoint |
| Stop local runtime | Drain owned work, quiesce/reject new inference requests and settle active sessions, stop deployments/inference/orchestrator in the tested dependency order |
| Disconnect remote connection | Stop local observation only; do not shut down the remote host/runtime |

A durable **drain** operation may require new backend admission/control
behavior. The existing deployment `:stop` endpoint performs process stop; do not
label it safe drain without implementing and testing the distinction. Define
idempotent operation identities and accepted/applied/failed progress for new
drain/restart operations. Checkpoint support and latency vary by workload;
unsupported jobs must finish or require an explicit force-stop decision.

Tray menu: Open Oracle Builder, local runtime status, Open runtime settings,
Start local runtime, Safely stop local runtime, Open logs, startup preference,
and Quit application. Show whether an instance is local or remote. A second
launch focuses the existing GUI; an independent service lock protects the data
directory. Login autostart and boot-time service startup are separate settings.

## Worker and accelerator controls

Add API-client methods and controls for:

- Select an operator-configured profile, pool, and display name when creating
  a deployment; list/start/stop/reconcile deployments using the existing routes.
- Show desired state, actual process state, registered worker heartbeat,
  executor capabilities, admitted capacity and active leases independently.
- Apply existing authorization roles and profile restrictions to every action.
  Do not accept arbitrary command vectors or Docker mounts from the GUI.
- Select and validate supported CPU/Metal/CUDA profiles. Ensure training and
  resident inference receive the intended runtime and device visibility, and
  account for their combined accelerator memory/capacity.
- Distinguish declared `cpu_capacity` from actual thread/CPU limits. Configure
  supported TensorFlow/OpenMP/BLAS settings and measure behavior before claiming
  resource isolation or concurrency guarantees.

The desktop manager controls workers on the orchestrator host through that
host's configured providers. A remote connection does not automatically grant
permission or infrastructure to launch a worker on the client laptop.

## Runtime distribution and support policy

Ship the lightweight desktop shell independently of local ML runtime packages.
Local mode installs/selects a private, versioned runtime before starting jobs;
remote mode needs no Python or GPU libraries. A prepared environment is allowed
for the prototype only. Release installations must work without a source
checkout, sibling repositories, user Python/Node, shell activation or startup
dependency synchronization.

Qualify a packaged Python environment and compare frozen-executable packaging
only if needed. Tauri sidecar support does not establish TensorFlow packaging
compatibility. Verify child worker invocation: the existing process provider
uses `sys.executable -m oracle_builder.worker.cli`; a frozen launcher is not
automatically a general Python interpreter.

| Target | Planning scope and acceptance |
|---|---|
| macOS Apple Silicon | First local CPU/Metal runtime candidate; validate the current TensorFlow/Metal/NumPy constraints, worker/inference children, native libraries, signing and notarization |
| Linux x86-64 | CPU and NVIDIA CUDA runtime candidates; qualify supported drivers, library discovery, service permissions, headless and desktop sessions |
| Windows | Qualify remote-client mode independently. Current launcher directs NVIDIA training to WSL2; local runtime requires a deliberate WSL2 integration or separate native qualification, not a cross-platform Tauri claim |
| Other architectures | Add only after dependency/runtime availability and packaged acceptance are recorded |

Separate configuration, SQLite database/WAL, artifacts, datasets, run catalogs,
scratch/cache, credentials, and logs from immutable application/runtime binaries.
Allow user-selected persistent data roots. Importing an existing workspace is
explicit: inspect versions, back up, and verify artifacts without moving or
rewriting original products silently. Never store runtime state in the source
repository or signed app bundle in a release.

## Implementation phases

All phases are outstanding. Choose calendar estimates after O0's dependency,
transport and service-recovery spikes.

| Phase | Deliverables | Exit gate |
|---|---|---|
| O0 — feasibility slices | Static UI/transport spike including events and large transfer; launch a pinned local runtime; establish ownership/shutdown model; record platform and packaging decisions | One Tauri window completes a real authorized workflow; one isolated local worker executes and stops with observable outcome; unproven GPU/frozen-runtime paths recorded |
| O1 — remote desktop client | Tauri shell, connection profiles, native credentials, full API/media/events/transfer adapter, shared GUI build, safe file/external navigation | Complete workflow against an existing orchestrator without any local Python/GPU installation; browser GUI remains functional |
| O2 — persistent local runtime | OS service adapter, workspace/instance configuration, orchestrator/inference startup, existing worker deployment profiles, stable identities, logs and crash recovery | Headless runtime works without GUI, survives GUI exit, and reconciles restart without duplicate workers or unsafe process adoption |
| O3 — local controls and tray | Lifecycle buttons, desired/actual/readiness display, tray/admin settings, verified drain/admission behavior, explicit force-stop, startup settings | Close/quit/reopen, second launch, API-down start, active training/inference drain, rejected commands and interrupted publication are exercised |
| O4 — runtime installers | Per-target private CPU/Metal/CUDA packages, locked dependencies, pinned contract artifacts, fresh-host bootstrap, signatures, compatibility and upgrade protocol | Install and relaunch without development tools; real representative training/inference, artifact verification and restore pass for every advertised target |
| O5 — Pelagia integration and beta | Existing inference/interchange integration, outage/capacity/recovery checks, browser/headless regression, packaged UI visual checks and operator guides | Three applications coexist, independent updates do not silently break contracts, and remaining support/scale limitations are documented |

O1 and O2 share O0's contracts and can progress independently. O3 requires O2's
ownership contract. Begin O4 packaging experiments in O0, but do not promote
installers before runtime and lifecycle gates pass. Coordinate O5 with P4 in
the Pelagia plan; keep changes in the appropriate repository.

## Upgrade and recovery protocol

Record desktop, orchestrator/API, inference, worker, artifact/interchange,
Python/ML, and accelerator runtime versions in a compatibility manifest.
Prevent incompatible workers from being silently reused; preserve the existing
verification binding to worker identity/capabilities and batch size.

Desktop-only updates do not implicitly restart a connected runtime. Local
runtime updates stop admission, drain/checkpoint supported work, settle output
publication and resident inference, and make a consistent SQLite plus artifact
backup before any required migration. A SQLite backup must account for active
WAL state; copying only the database file while writers run is insufficient.
Stage a new versioned runtime and verify health/artifact access before resuming.
Do not rewrite an environment under active TensorFlow processes.

Use existing migrations/compatibility paths for durable state; no database or
blob-store reset is an acceptable installer shortcut. Roll back binaries only
where schema/artifact compatibility permits it; otherwise use a documented
restore/forward-repair path. Restore worker credentials with explicit ownership
checks so another still-running instance cannot reuse them concurrently.

Start with signed manual installers if needed; automated updates must use
signed artifacts and this same maintenance protocol. Uninstall disables the
owned service and removes binaries while retaining datasets, runs and artifacts
by default. Release publication and real installation migrations remain separate
execution tasks, not actions authorized by this planning change.

## Acceptance checklist

- [ ] Remote-client mode completes definition → verify → start → review/export
  against a real isolated orchestrator without local Python or GPU dependencies.
- [ ] Browser and Tauri use the same workflows and contracts; representative
  model evidence/imagery, light/dark themes, keyboard/focus, charts, dialogs and
  viewport behavior pass packaged-WebView checks.
- [ ] Operator/admin role boundaries, endpoint-scoped credentials, redirect
  handling, native permissions and service-control ownership pass negative tests.
- [ ] API start/stop/reconcile UI works for fixed local profiles and optional
  Docker; retired managed-worker routes remain retired.
- [ ] Closing/quitting/crashing the GUI does not interrupt service-owned work;
  reboot, sleep/wake, repeated launch and service failure do not duplicate workers.
- [ ] Drain and force-stop differ visibly and correctly; supported checkpoints,
  lease fencing, resume/reverification and staged-output recovery are exercised.
- [ ] Upload retries, event reconnect, bounded-memory downloads, cancel/resume
  where supported, missing artifacts, full disks and denied paths report accurate
  outcomes without exposing secrets or silently changing scientific inputs.
- [ ] Fresh-host CPU/Metal/CUDA tests pass for each claimed target, including
  both worker execution and resident inference under representative resource use.
- [ ] SQLite/artifact backup and restore, version skew, interrupted upgrade,
  incompatible migration and uninstall-retains-data are tested.
- [ ] Pelagia sees the established inference endpoint; Oracle outage/busy/recovery
  and portable dataset/model exchange preserve provenance and do not launch a
  second runtime. Pelagia never imports Oracle's GPU environment.

Use current lifecycle/control/deployment tests during iteration and add only
tests for new desktop/runtime behavior. Run representative real-service and
packaged-app checks before release; mocked providers and successful builds alone
do not establish background recovery or accelerator support. No acceptance box
above is checked by this planning work.

## Decisions to close during O0

Confirm supported OS/architectures, minimum system versions, service startup and
account model, static transport/broker choice, private runtime package format,
offline installation policy, license/redistribution rights, signing ownership,
and the maintenance policy for active training and inference. These are bounded
implementation decisions; no production data or running service must be changed
to answer them.

## Framework references

- [Tauri SvelteKit](https://v2.tauri.app/start/frontend/sveltekit/) and [Node sidecar](https://v2.tauri.app/learn/sidecar-nodejs/): static frontend versus separately packaged server options.
- [External binaries](https://v2.tauri.app/develop/sidecar/): per-target sidecar packaging; Python/ML compatibility still requires qualification.
- [System tray](https://v2.tauri.app/learn/system-tray/), [autostart](https://v2.tauri.app/plugin/autostart/), and [single instance](https://v2.tauri.app/plugin/single-instance/): GUI integration rather than a complete daemon supervisor.
- [macOS signing](https://v2.tauri.app/distribute/sign/macos/) and [updater](https://v2.tauri.app/plugin/updater/): release mechanisms; runtime/data migration safety remains Oracle Builder's responsibility.

## Development and beta packaging entry points

The implementation now provides `apps/desktop`, a Node-backed Tauri shell and
the `oracle-desktop-runtime` supervisor. The shell uses a production SvelteKit
Node build because it preserves the existing server-side operator-token proxy,
streaming uploads/downloads and event transport. A randomly generated, one-use
bootstrap URL issues an HTTP-only strict cookie; the loopback GUI proxy rejects
all other routes without that cookie. The readiness check requires the same
secret in a header. This is a beta transport boundary, not an anonymous local
web server.

For development, build the GUI and configure a local runtime in an isolated
workspace. The desktop shell reads only explicit environment variables, so it
does not infer a source checkout or activate a shell environment:

```bash
cd webgui && npm run build
cd ..
.venv/bin/oracle-desktop-runtime configure \
  --runtime-dir /absolute/oracle-runtime \
  --workspace-root /absolute/oracle-workspace \
  --python "$PWD/.venv/bin/python"
.venv/bin/oracle-desktop-runtime start --runtime-dir /absolute/oracle-runtime
ORACLE_DESKTOP_RUNTIME_DIR=/absolute/oracle-runtime \
ORACLE_DESKTOP_PYTHON="$PWD/.venv/bin/python" \
ORACLE_DESKTOP_WEBGUI_DIR="$PWD/webgui" \
npm --prefix apps/desktop run dev
```

The supervisor remains alive when the desktop window is hidden or the GUI exits.
Use `oracle-desktop-runtime status` and `stop` for its explicit lifecycle; it
never stops an unknown PID based on a stale state file. Remote mode instead
sets `ORACLE_DESKTOP_ORCHESTRATOR_URL` and, for protected mutations,
`ORACLE_DESKTOP_OPERATOR_TOKEN`.

For a beta package, CI first stages a pinned Node executable with
`scripts/prepare_desktop_node.py --target TARGET --destination DIR`, then builds
Tauri with `ORACLE_DESKTOP_NODE=DIR/node` (or `node.exe`) and copies that exact
runtime into the package resources. The script verifies the official Node
SHA-256 manifest. Package a private Python runtime separately and point the
supervisor configuration at its explicit executable. Windows local GPU training
remains WSL2-only until separately qualified; macOS Metal and Linux CUDA must
each complete the acceptance matrix before being advertised.

The repository also supplies service templates in `deploy/desktop/` for
launchd, systemd user services, and Windows Task Scheduler. Replace every
placeholder with the absolute staged Python, workspace, and runtime paths; the
templates deliberately do not grant an arbitrary shell command. Install the
service only after `oracle-desktop-runtime configure` succeeds. The app can
then hide or quit without terminating the service. On Windows, this template
supports remote/CPU runtime use; GPU training remains a WSL2 deployment until
native Windows support is separately verified.
