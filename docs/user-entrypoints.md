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

For classification artifacts, open **Evaluation** to see the recorded confusion
matrix. Scroll the matrix in either direction while the class headers stay in
view. If the frozen dataset records a taxonomy or parent labels, the matrix
groups the classes by those recorded paths. Collapse a branch to sum its
descendants on both axes. Select a nonzero cell to review the matching ROIs for
that class or group pair. The standard training result is from the held-out test
split. When compatible validation results were saved, switch between **Test**,
**Validation**, and **Validation + test**. The combined view includes tuning
examples. Use Test for held-out performance. The matrix, ROI filters, and Pelagia
download all use the selected split. Copy the URL to share a model section or
evaluation split.

Select ROIs on the current page and choose **Download for Pelagia**. The exact
frozen evaluation dataset must be registered in Oracle Builder. Place the
downloaded SQLite file in an allowed server import path, then open **Review →
Import ROIs** in the destination Pelagia project. The export includes the ROI
images and current source labels alongside separate model evidence with
confidence, split, and artifact provenance.

## Queue and monitoring

Open **New training run** in Queue to configure a run. The run list stays visible
when setup is closed. Use **Refresh** to fetch the latest Queue, Workers, or Model
Runs data. **Live Dashboard** updates automatically while you monitor runs and
lets you pause those updates.

## Inference

Batch inference is supported through the Orchestrator API, `oracle inference`
CLI commands, and the **Run inference** action on a sealed model in the Web
GUI. Select a frozen dataset and an enabled inference pool. Use all records for
an external dataset. Named splits are available for the model's recorded dataset
revision.

The model's **Inference** tab lists its runs and opens published results by
dataset. Classification review shows a confusion matrix when dataset labels
match the model vocabulary, a label mapping when they differ, and predicted
category counts for unlabeled data. Select a count to filter the sortable ROI
gallery. The gallery uses the images and accepted annotations copied into the
sealed prediction database. Results can also be downloaded as immutable archives.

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
