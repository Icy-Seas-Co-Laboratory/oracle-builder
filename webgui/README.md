# Oracle Builder web GUI

SvelteKit frontend for the Oracle Builder Orchestrator. It uses a same-origin
server-side proxy, so browsers never need direct access to the orchestration
service address.

```bash
cp .env.example .env
npm install
npm run dev
```

Set `ORCHESTRATOR_URL` to the running `oracle-orchestrator` backend. Set
`ORCHESTRATOR_OPERATOR_TOKEN` when its mutation API is protected: SvelteKit
keeps this token server-side, strips browser-supplied authorization, and adds
it only when proxying to the control plane. Anonymous direct `GET` requests
remain available for lightweight retrieval scripts.

The GUI is one of three supported client surfaces—the others are `oracle` and
the Orchestrator HTTP API. All communicate only with the Orchestrator;
`oracle-worker` is not browser- or user-addressable.

The main workspace focuses on worker pools, sealed definition queueing,
durable leases, and published output references. Dataset/config/model uploads
use resumable 16 MiB chunks (a retry resumes the same selected file), and the
asset library can download frozen datasets or complete portable model-artifact
archives without connecting the browser to worker storage.

The Queue page separates **Add to queue → Verify selected → Start selected**.
Select one or more entries; the optional **Start training after successful
verification** checkbox is unchecked by default. Worker preflight checks the
configuration, dataset and model, and calibrates automatic batch sizes. Passing
entries wait for Start unless the checkbox was selected; failures remain
inspectable and can be verified again. Restart updated workers to advertise
verification support. Training uses the same worker instance and selected batch
size; a worker restart or capability change requires reverification.

The Workers page creates pool admission boundaries and shows fleet state. It
never connects to worker hosts or reads artifact storage. Pool join tokens are shown once after creation; use them with
`oracle-worker` outside the browser.

The root route is a thin workspace controller. Worker-fleet state is kept in
`WorkerFleetView.svelte`; the browser does not own scheduling or artifact
state.

Operational state is coordinated by one visibility-aware browser refresh loop:
it consumes the orchestrator's resumable event stream when available, then
falls back to polling every 5 seconds for active work, 20 seconds when idle,
and 60 seconds while hidden. This prevents the queue and workspace shell from
independently reconciling the same jobs.

For local development, run `scripts/start_oracle_stack.sh` from the repository
root. The GUI defaults to `http://127.0.0.1:5111` and the Orchestrator defaults
to port `8110`. Override bind ports with `ORACLE_WEBGUI_PORT` or
`ORACLE_ORCHESTRATOR_PORT`. Workers are deployed independently and pull work
from the Orchestrator; the browser never needs their addresses.

The stack keeps transient control-plane state under `.oracle-runtime/`, while
durable runs and training datasets use the repository's `runs/` and `datasets/`
directories. Each new Orchestrator process reconciles those directories: it
indexes sealed run artifacts and registers frozen Oracle SQLite datasets that
are absent from its runtime catalog. The training-set catalog accepts only
Oracle SQLite revisions (never arbitrary image folders), groups related
revisions into a selectable family, and provides bounded previews from the
SQLite image assets.

`ArtifactEvidence.svelte` adds read-only confusion matrices, class and sample
detail, segmentation evidence, and a gallery for sealed figures, overlays, and
activation or saliency products. The application shell follows the scientific
study workflow: **Prepare → Design → Run → Review**.

The Live Dashboard shares the workspace refresh coordinator, supports run
selection, epoch charts, and metric, timing, fleet, queue, and publication
detail dialogs. Overview is the default. Each active model run has one tab
whose controls follow the current unit as checkpoints are committed.
Updates can be paused; refresh failures retain the last snapshot with a visible
stale-data notice. Native dialogs support Escape and restore focus on close.

For resumable work units, the selected-run panel also shows the run/unit/attempt
cursor, latest committed checkpoint, and worker heartbeat. Its controls submit
durable `pause`, `yield`, `restart`, `resume`, or `stop now` requests; they show
the command's received/accepted/applied state and do not claim completion when
the request is merely delivered. Safe pause and yield appear only for jobs that
advertise an execution segment. Queue verification details include the frozen
split policy and class-by-split coverage report when available.

### Dashboard telemetry and review

The dashboard reads `/v1/jobs/{job_id}/telemetry`, a compact latest-event-per-type
snapshot. The complete `/events` audit ledger is unchanged. Completed units are
cached for the lifetime of the dashboard; at most four telemetry reads run at
once. Completed epoch histories are assembled across units. Batch counts drive
the epoch progress bar. Training time, wall time, mean epoch duration, and
estimated remaining time are shown where telemetry supports them.
Individual metric charts are available under an expandable section.

Deploy the Orchestrator and GUI together when updating this telemetry contract.

Model Runs starts with a single search across model names, architectures,
datasets, model metadata, and tags. Open **Advanced filters** to combine that
search with catalog dropdowns or numeric and date comparisons. Active filters
can be removed individually or cleared together. Selecting a row opens
inspection below the table or in a shareable full-page inspector. Architecture
details follow the selected module. Self-supervised artifacts add a
Representation pretraining module with the saved configuration and curves.
**Copy model JSON** copies a portable overview of the selected model, including
recorded inputs, architecture, training, evaluation, and inference benchmarks.
The original `model/contract.json` in the artifact archive describes the
serving interface.
Comparison has sortable Training metrics, Architecture, and Benchmarks tables.
Visual analysis supports metric plots against trainable parameters, recorded
input tensor size, or amortized inference latency. Benchmark values retain the
recorded batch size and device context.
Comparison deltas use improvement colors only when evaluation compatibility is
recorded for every member. Operational errors remain visible until dismissed,
and Operations participates in the shared refresh loop while retaining its last
successful snapshot on failure.

Construction passes the selected definition revision into Queue, and Training
Sets passes the selected frozen dataset. Review these pinned choices before
adding a run. Edited definitions display an unsaved state; saving and opening
Queue uses the resulting immutable revision.

Navigation groups preparation, design, execution, review, and system views.
Construction includes section shortcuts and warns before discarding edited or
new definitions. Model details open in a native modal dialog with Overview,
Learning curves, Evaluation, Architecture, and Provenance sections; Escape
closes the dialog and returns focus to its trigger.
