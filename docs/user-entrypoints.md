# Using Oracle Builder

For normal use, the **Orchestrator is the only Oracle Builder entry point**.
Choose the interface that fits the user, but all three use the same durable
control plane:

| Interface | Use it for | Talks to |
| --- | --- | --- |
| Web GUI | Dataset/model transfer, definition authoring, queueing, evidence, and operations | Orchestrator only, through its same-origin proxy |
| `oracle` CLI | Scripts, uploads, catalog retrieval, queueing, and operational automation | Orchestrator API only |
| Orchestrator HTTP API | Programmatic retrieval and controlled mutations | Orchestrator only |

The Orchestrator owns identities, authorization, immutable input
materialization, worker-pool admission, leases, artifact publication, catalog
state, and replica recovery. `oracle-worker` is deliberately not a user-facing
server: it is a stateless, outbound pull process that receives sealed work and
returns staged output. Users and browser clients do not address workers,
choose worker output paths, or access worker scratch storage.

## Supported execution

Supported end-to-end execution is a versioned model definition plus a frozen
SQLite dataset queued as a `train` WorkUnit, and batch inference over a sealed
model artifact plus a frozen SQLite dataset queued as an `infer` WorkUnit. A
worker executes either under an Orchestrator lease; the Orchestrator validates
and publishes the resulting immutable artifact.

The old `/v1/models` resident HTTP inference API and `oracle-serve` push protocol,
path-based model import, and remote-job refresh API are retired. They must not
be used by new scripts or deployments.

## Model Runs

Search the catalog by model name, architecture, training dataset, or tag. Use
**Advanced filters** for field-specific conditions. Focus a row or click its
model name to see the dataset and scores in the preview beneath the table.
**Details** opens a shareable model page with evaluation, learning curves,
architecture, and provenance.

## Inference

Batch inference is supported through the Orchestrator API, `oracle inference`
CLI commands, and the **Run inference** action on a sealed model in the Web
GUI. Select a sealed model, frozen dataset, split, and admitted worker pool;
the resulting evidence artifact is immutable, downloadable, and replicated
like a training artifact. Do not send inference requests to a worker or revive
`oracle-serve`. Local inference libraries remain useful for controlled
developer tooling, but are not a deployment API.

For interactive image requests, use the Orchestrator's V2 gateway. List eligible
sealed artifacts with `GET /v2/inference/models`, pin the returned fingerprint,
then call `POST /v2/inference/models/{artifact_id}:predict` (or the WebSocket
stream) with the versioned NPZ envelope. Classification, embedding, and
clustering artifacts use the `classification` request task; segmentation and
mask-refinement artifacts use `mask_refinement`. See [Inference APIs](inference-api.md)
for authentication, output selection, limits, and retry behavior.

## Security and retrieval

In token-configured deployments, anonymous, rate-limited `GET` requests are intentionally available for
catalog, artifact, and dataset retrieval scripts. Uploads, queueing,
deployments, replica operations, and every other mutation require an
authorized role token. The Web GUI keeps its operator token server-side; it
does not expose it to browsers. The explicitly unauthenticated loopback
development launcher does not apply this production read limiter.
