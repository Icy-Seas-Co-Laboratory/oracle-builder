# Classification workflow

Use this guide when your source library is a folder per label, optionally with
top-level TOML, JSON, YAML, or YML metadata sidecars.

## 1. Import the library

```text
training-library/
├── cod/cod-001.jpg
├── salmon/salmon-001.jpg
└── metadata.toml
```

```bash
python3 scripts/import_classification_folders.py \
  --input "$HOME/Desktop/training-library" \
  --output datasets/training.sqlite
```

Run with `--dry-run` first to inspect image errors, duplicates, and class
counts. The importer never creates a random training split.

## Image polarity and Pelagia-compatible model inputs

Oracle Builder preserves original image bytes, but its canonical model input is
light foreground on a black background. The importer records source polarity
at dataset level; it does not alter the originals. By default it uses a
conservative border-versus-center estimate across representative images:

```bash
oracle-import-classification \
  --input "$HOME/Desktop/training-library" \
  --output datasets/training.sqlite \
  --source-polarity auto
```

Use an explicit value when the acquisition convention is known:

```bash
--source-polarity dark_on_light   # brightfield/shadowgraph source; model inverts
--source-polarity light_on_dark   # already Pelagia-canonical; model does not invert
```

`mixed` and `unknown` are retained as provenance but do not silently invert.
Classification example configurations use `preprocessing.invert = "auto"`,
which resolves against the frozen dataset polarity and is saved as a concrete
boolean in the model artifact. Set `true` or `false` to override it for a run.

An existing conventional source layout is also accepted without an option:

```text
training-library/
├── train/cod/cod-001.jpg
├── validation/cod/cod-002.jpg
└── test/cod/cod-003.jpg
```

Those directory names are retained as `source_partition` provenance for each
item. They do not become dataset-level split state. A training run with the
default `data.split_strategy = "auto"` uses a complete source-partition layout.
For an imported `train`/`test` benchmark such as CIFAR, it derives validation
from `train` and preserves the official `test` examples. Otherwise it creates
deterministic class-stratified assignments. Every class
must have at least one member in each enabled split by default, so a rare class
that cannot populate the requested splits stops verification with a useful
report instead of silently disappearing from validation or test. Set
`split_strategy = "random"` to ignore source partitions and label coverage,
`"class_stratified"` to deliberately replace imported partitions, or
`"source_partitions"` to require them. `stratified_group` is available only
when a reliable item metadata key is explicitly declared as
`data.split_group_metadata_key`; groups are never inferred from filenames.

Original encoded image bytes are the default and recommended storage form.
`--storage-mode materialized` is for a deliberately fixed, preprocessed image
representation. It accepts `--input-shape H W` and resolves its output channel
count from `--gradient-magnitude` and `--local-contrast` (the legacy `H W C`
form remains available).

To preserve native detail from small ROIs, use the capped fit-and-pad mode in a
classification configuration:

```toml
[preprocessing]
resize_mode = "fit_pad_max_2x" # or "fit_pad_max_3x"
```

It downsizes an oversized ROI to fit the configured input shape, but enlarges a
smaller ROI by no more than the selected 2× or 3× cap before centering it on
the padded canvas.

## Optional morphology and texture channels

Classification and embedding configurations may specify only image height and
width. The resolved model channel count is derived from enabled preprocessing
features and is saved with the run/model artifact:

```toml
[data]
input_shape = [128, 128] # height, width

[preprocessing]
channel_mode = "grayscale"

[preprocessing.derived_channels]
gradient_magnitude = true # Sobel-gradient morphology channel
local_contrast = true     # Gaussian high-pass magnitude texture channel
local_contrast_sigma = 3.0
```

The resulting model input is `[128, 128, 3]`: grayscale, gradient magnitude,
then local contrast. Each feature is reconstructed from the raw grayscale ROI
during training, evaluation, and future inference; do not supply the derived
channels yourself. The local-contrast channel is a normalized magnitude: zero
means no local texture (including padding), while larger values indicate
stronger local intensity change. Disable either flag to remove its channel.

To inspect the channels at each ROI's original pixel dimensions, write a
random three-column contact sheet:

```bash
uv run python scripts/visualize_derived_channels.py \
  --database datasets/training.sqlite \
  --output derived-channels.png \
  --count 5
```

Each row is one random ROI; columns are grayscale, gradient magnitude, and
local contrast. Use `--seed` for repeatable selection, `--invert` to preview
inverted input, and `--local-contrast-sigma` to match a non-default setting.

## Optional scalar ROI metadata

Native classifiers can combine standardized scalar metadata with the pooled CNN
representation immediately before their embedding and classification layers.
The value is computed from the original ROI, before resize/padding. For example,
to add natural-log bounding-box area:

```toml
[[model.auxiliary_features]]
name = "log_roi_area"
source = "roi.bounding_box_area_px"
transform = "log"
standardize = true
missing = "error"
```

Other values can be read from the per-item metadata JSON with a dotted path:
`source = "metadata.environment.depth_m"`. Means and scales are fitted from
the training split only and persisted in the run artifact. At serving time pass
the same fields in `InferenceItem.metadata`; a missing required value rejects
only that item. `roi.bounding_box_area_px` means original image width × height;
an irregular polygon/mask area must be stored explicitly in item metadata.

## Resolution strata

The configured stratum chooser is available for convolutional native classifier
families. It assigns an ROI to the smallest square dimension that contains its
original maximum dimension, falling back to the largest dimension for larger
ROIs. Thus a `20×34` ROI maps to `64` here:

```toml
[classification.stratification]
enabled = true
dimensions = [32, 64, 128]
basis = "max_original_dimension"
assignment_policy = "smallest_fitting" # or "largest_not_exceeding"
weight_sharing = "shared" # one dynamic-spatial network and optimizer
# Mix complete optimizer steps across the dimensions; avoid contiguous blocks.
schedule = "interleaved_steps"
steps_per_stratum = 1
# Validate/checkpoint after every complete interleaved global epoch.
supra_epochs = 1
# Stable normalization for 128-pixel microbatches and a soft size cue.
normalization = "group"
group_norm_groups = 8

[classification.stratification.conditioning]
enabled = true
embedding_dim = 16

[classification.stratification.training_routing]
# First establish a canonical-routing baseline.
enabled = false

[classification.stratification.cycle_scheduler]
aggregation = "equal_strata"
guardrail_metric = "macro_f1"
max_stratum_drop = 0.03
```

Use `fit_pad` preprocessing so small ROIs are enlarged in their selected
stratum and images larger than the last stratum are downscaled.
The shared model remains in memory while the scheduler changes datasets;
only preprocessing, effective batch size, and the currently routed examples
vary by stratum.

Use `assignment_policy = "largest_not_exceeding"` to route a `20×34` ROI to
the 32-pixel stratum rather than 64 pixels. This deliberately permits more
downscaling; images below the smallest configured dimension still use that
smallest stratum, and images above the largest still use the largest.

For shared weights, interleave at optimizer-step granularity. One
`interleaved_steps` alternates `steps_per_stratum` batches from each active
stratum until each finite training dataset has been consumed; it does not train
a multi-epoch block at one resolution.
`supra_epochs` is the number of these global mixed epochs between complete
validation/checkpoint passes. The controller evaluates every canonical
validation stratum with the same final weights. Use `equal_strata` aggregation
and a `max_stratum_drop` macro-F1 guardrail to keep a strong 128-pixel cohort
from masking regression in 32 or 64 pixels. GroupNorm avoids BatchNorm running
statistics being dominated by a small high-resolution microbatch. Conditioning
provides the selected stratum as a learned cue; it never hard-masks classes.

## Create a curated or small test subset

In the web or desktop GUI, open **Training Sets**, select a classification revision,
enter **Minimum examples per class**, and choose **Freeze filtered copy**. The
preview shows class and image counts using current accepted labels. The frozen
copy has its own dataset identity and is registered for training. Its retained
labels keep their taxonomy mappings and ancestors. The source revision remains
available for other cutoffs.

`oracle-dataset subset` never alters its source. It creates a new editable
classification database with a new dataset identity, source provenance, copied
metadata documents, and reindexed retained labels. It retains current labels;
the annotation history is intentionally not copied into a derived training or
test subset.

Retain only classes with at least 20 current observations:

```bash
oracle-dataset subset datasets/training.sqlite datasets/training-min20.sqlite \
  --minimum-class-count 20
```

Make a repeatable small database for pipeline testing:

```bash
oracle-dataset subset datasets/training.sqlite datasets/training-smoke.sqlite \
  --max-items 200 --seed 123 --dry-run

# Remove --dry-run after reviewing the selected/excluded class report.
```

`--max-items` applies a deterministic SHA-256 ordering of eligible item IDs;
it is useful for quick tests but does not guarantee balanced class counts. The
result remains editable. Freeze it separately once the selection is accepted.

## 2. Add metadata and freeze a training revision

## Map classifier labels to Pelagia taxonomy concepts

Oracle Builder imports only the `[taxonomy]` nodes from the Pelagia controlled
vocabulary. Target tags and image-quality tags remain metadata annotations and
are not classifier concepts. Imported nodes receive stable UUID concept IDs;
their existing Pelagia node IDs and external mappings, including WoRMS AphiaIDs,
are retained.

Import the vocabulary into an editable dataset, then map each model class
explicitly. A mapping is never guessed from a display-name string.

```bash
oracle-dataset taxonomy-import datasets/training.sqlite \
  /path/to/taxonomy_0.1.1.toml --actor "$USER"

oracle-dataset taxonomy-map datasets/training.sqlite \
  --label "copepod" --concept taxon_copepoda --relationship broader \
  --actor "$USER"
```

`--concept` accepts either the Pelagia taxonomy node ID or its imported UUID.
The resolved concept mapping is frozen into the training dataset and model
artifact when the dataset is checkpointed and trained.

```bash
oracle-dataset metadata-add datasets/training.sqlite metadata.toml --actor "$USER"
oracle-dataset checkpoint datasets/training.sqlite --output datasets/training.v1.sqlite
```

The source remains editable. The checkpoint is a separate frozen revision that
can be used by one or many reproducible runs. See the
[dataset schema reference](dataset-schema-v1.md).

## 3. Train a classifier

Choose a dataset-independent config from `configs/classification_defaults/`,
or begin with an example such as `configs/example_classification_resnet.toml`.

```bash
python3 model_training.py \
  --config configs/example_classification_resnet.toml \
  --input datasets/training.v1.sqlite \
  --output plankton-resnet50
```

The class count, label order, and run-specific split assignments are resolved
from the frozen database. Classification model families include simple CNN,
ResNet, DenseNet, EfficientNet, and EfficientNetV2 variants. Every native classifier exposes
probabilities, logits, and a fixed-size L2-normalized `features` embedding.

To enable weighted loss and student–teacher/SimCLR self-supervised training, start with
`configs/example_classification_weighted_simclr.toml` or see
[training and evaluation](training-and-evaluation.md).

## 4. Evaluate and write predictions

```bash
python3 model_evaluate.py \
  --run runs/plankton-resnet50 \
  --input datasets/training.v1.sqlite \
  --split test \
  --output evaluations/plankton-resnet50-test

python3 model_inference.py \
  --run runs/plankton-resnet50 \
  --input datasets/training.v1.sqlite \
  --split all \
  --prediction-set plankton-resnet50 \
  --output predictions/plankton-resnet50.sqlite
```

The prediction database begins as a complete copy of the source dataset and
adds prediction sets/results. It never changes the source database.

## Key choices

- Use `fit_pad` preprocessing when preserving object aspect ratio matters.
- Keep augmentations identical across architecture comparisons.
- Use a frozen checkpoint for every training run.
- Treat the saved run’s split manifest—not the source-folder layout—as the
  source of truth for evaluation.
- Use [model products](model-products.md) to ingest an externally trained
  classifier instead of retraining it.

## Compare post-hoc classifiers

Post-hoc heads can be submitted against a sealed classification model and a
frozen dataset. The request accepts `posthoc` settings with `estimator`
(`logistic_regression`, `linear_svm`, `gradient_boosting`, or `shallow_mlp`),
optional PCA (`pca_enabled` and `pca_components`), `scaling`, `classifier_options`,
`tune`, `seed`, and `calibration_folds`. Omitted settings preserve the logistic
regression defaults. All heads expose an ordered class-probability vector and
selected-label confidence. Linear SVM probabilities use cross-validated
sigmoid calibration; tree and MLP heads use their fitted probability
estimators. Compare heads only when they use the same frozen examples, split
assignments, and label vocabulary.

In the model inspector, **Fit post-hoc head** exposes the estimator, scaling,
PCA output dimensions, and estimator-specific controls. **Compare all four
classifiers** queues four fits with shared split settings and seeds. It uses
estimator defaults with bounded tuning; configure a single fit to pin specific
hyperparameters. Explicitly supplied values remain fixed during tuning.
The comparison view checks the exact test-population signature, frozen dataset
fingerprint, and vocabulary before identifying results as directly comparable.

For example, a reusable model definition can request:

```toml
[posthoc]
enabled = true
estimator = "shallow_mlp"
scaling = "standard"
pca_enabled = true
pca_components = 32
tune = true
seed = 42

[posthoc.classifier_options]
hidden_layer_sizes = [128, 64]
activation = "relu"
max_iter = 300
early_stopping = true
```

Scaling and PCA fit on training data only. Linear SVM wraps the complete
preprocessing pipeline in sigmoid calibration folds within training data;
PCA dimensions must also fit the smallest training fold. MLP early stopping
uses a reserved portion of training data. Validation selects hyperparameters;
held-out test data never fits preprocessing, calibration, or the classifier.
Probability confidence is the probability of the selected class, with log loss,
Brier score, and reliability evidence available to assess confidence quality.

Existing-model fits also evaluate the neural baseline on the same test examples
when the source and target class vocabularies match. Historical neural scores
remain recorded separately. Workers reuse raw embeddings locally for the same
sealed model, dataset fingerprint, and exact split assignments; each fitted
classifier and its preprocessing are saved independently. A cold cache is
populated under a lock, and later fits can reuse it concurrently.

Embedding export starts at the smallest of 32, the source training batch size,
and `output.intermediate_artifacts.batch_size`. The export setting is an upper
bound, rather than a requirement to allocate that many examples on the GPU.
Only requested representation outputs are computed. If an allocation runs out
of memory, export halves the inference batch and retries the same uncommitted
examples. Already written rows remain intact, and the smaller batch is retained
for subsequent batches, splits, and the neural baseline. If one example still
exhausts device memory, inference switches to CPU at batch size one for the
remaining work. Bundle reload checks also run on CPU to avoid allocating
additional model copies on the GPU.

Worker events `posthoc_embedding_retry` and `posthoc_baseline_retry` record the
failed size, replacement size, device, and retry count. The post-hoc report saves
`embedding_export` and `inference` summaries. Retries are bounded: an allocation
failure at batch one on CPU terminates with a resource error; data errors and
disk/quota failures are reported immediately.

Completed split caches are retained even if a later split or classifier fit
raises an error. Submit a new post-hoc run with the same source model, frozen
dataset, split settings, and seed on the same worker to reuse those splits.
Incomplete split caches are rebuilt. Cache recovery is local to that worker's
scratch storage; abrupt process termination or loss of that storage can require
re-extraction. The source model and dataset remain unchanged.

Scalar sources are selected from ROI measurements and discovered finite numeric
metadata fields. Transform choices include domain restrictions in their labels;
saved fields unavailable in the connected datasets remain visible for review.

The CLI supports the same settings as a JSON object:

```sh
oracle posthoc submit --name "Linear SVM + PCA" --model MODEL_ID \
  --dataset DATASET_ID --worker-pool POOL_ID \
  --settings '{"estimator":"linear_svm","pca_enabled":true,"pca_components":32}'
oracle posthoc start RUN_ID
```

## Self-supervised learning in the GUI

Self-supervised learning (SSL) is a separate phase with its own optimizer,
learning rate, objective, view augmentation, and epoch budget. In Model
Construction, enable SSL and choose BYOL, student–teacher, or SimCLR for an
image encoder. SimCLR exposes temperature and minimum batch size; teacher
methods expose teacher momentum. Segmentation uses grayscale reconstruction.
Projection widths, regularization, optimizer details, and SSL augmentation
are grouped beneath the main method controls. Supervised optimization and
augmentation remain separate.

Queue seals two independent durations for classification and segmentation:
**SSL epochs**, followed by **Supervised epochs**. A request for 3 SSL epochs
and 7 supervised epochs schedules 10 total planned epochs. Editing a queued
run preserves its definition revision and both budgets. Verification keeps
those exact settings; it does not train either phase. Embedding runs are
SSL-only and show no supervised epoch budget.

After a classification or segmentation initialization finishes, its sealed
epoch-zero checkpoint is listed under **Model Runs → Pretraining results**,
even if a later supervised segment fails. In the training queue, choose an
SSL-enabled supervised definition and select that result as the initialization
source. Verification checks its identity, integrity and model compatibility;
training loads its weights into a newly compiled model and records the source
in the new run. The new run does not repeat SSL training or resume its optimizer.
Model architecture, input and output shape, class mapping, and preprocessing
must be compatible. A different batch size or data split is allowed. Selecting a
source does not modify the original result.

Only completed, committed initialization checkpoints are eligible. An
interrupted SSL phase cannot be resumed or selected. Embedding-only and
stratified training do not support this initialization workflow.

For API clients, `epochs` retains its supervised meaning for classification
and segmentation; `ssl_epochs` supplies the separate SSL duration. Older
clients that omit `ssl_epochs` retain the previous behavior of applying
`epochs` to both enabled phases. The CLI accepts `--ssl-epochs` alongside
`--epochs`. Reusable definitions intentionally omit both durations: each
queued pairing of a definition and frozen dataset owns its budgets.

Live monitoring identifies the current phase and method. SSL objectives and
representation-health metrics have separate curves from supervised loss,
accuracy, and F1. SSL does not run supervised validation. The completed SSL
trace remains expandable after supervised fitting begins. For classification
and segmentation, a pause during SSL waits for the complete pretraining
handoff; SSL mid-phase optimizer continuation is not supported. SSL-only
embedding jobs execute as a whole workflow and publish the embedding model
without a supervised continuation.

The model inspector and evidence drawer include a dedicated SSL results panel:
method, planned and completed epochs, metric picker, saved settings, provenance,
and available files. SSL history is retained in
`metrics/pretraining/metrics.csv`, `.json`, and `.jsonl`; method-specific
pretrained weights are in `model/pretraining/`. Embedding-only training can
also sample the exported embedding to record geometry and collapse diagnostics
in `metrics/pretraining/embedding_health.json`. Health threshold failures are
recorded as evidence; they do not silently change training or its epoch budget.
The history API accepts `phase=self_supervised`; its default remains supervised
history for existing clients. Catalog columns expose SSL method, SSL epochs,
completed SSL epochs, and supervised epochs independently.
