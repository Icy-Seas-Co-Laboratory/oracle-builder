# Training, evaluation, and recovery

This guide covers choices shared by classification and mask-refinement runs.

For a pipeline-by-pipeline option reference, see the [Pipeline options reference](pipeline-options-reference.md).

For a standalone self-supervised representation model, use
`oracle-embed --config configs/example_embedding.toml ...`. It writes an
embedding training record and does not fit cluster structure. The model's
embedding can be consumed by any downstream clustering or analysis workflow.

## Training command

```bash
python3 model_training.py \
  --config CONFIG.toml \
  --input DATASET.sqlite \
  --output RUN_NAME
```

Use `--preflight` to validate without creating a run, `--dry-run` to inspect the
resolved configuration, and `--resume runs/RUN_NAME` to continue an interrupted
or failed run from its validated recovery snapshot.

## Configuration essentials

Every config has `[run]`, `[data]`, and `[training]`. Use the checked-in
examples as the source of valid model-specific settings.

```toml
[augmentation]
enabled = true
repeats_per_epoch = 1
invert = false
rotation = 0.5
zoom = 0.20
translation = [0.15, 0.15]
skew = 0.20
flip_horizontal = true
flip_vertical = true
brightness = 0.20
contrast = 0.20
gaussian_noise = 0.05
fill_value = 0.0
```

Augmentation applies only to the training split. Geometric transforms are shared
between images and masks; photometric transforms never change masks.

Classification defaults use `weighted_sparse_categorical_crossentropy`. Class
weights are calculated from the run’s training assignment only. Student–teacher
BYOL or SimCLR self-supervised training uses `[self_supervised]`; it is available for every
classification family, not just ResNet.

Self-supervised view augmentation is configured independently under
`[self_supervised.augmentation]`. It does not inherit the supervised
`[augmentation]` section. Existing `[pretraining]` configurations remain
supported as a legacy alias.

Self-supervised epoch logs report `related_cosine_similarity` for the two views
of the same ROI and `unrelated_cosine_similarity` for views from other ROIs in
the synchronized batch. SimCLR also reports explicit `encoder_*` metrics for
the normalized embedding exported to inference and `projector_*` metrics for
its disposable contrastive head. Productive training should keep related
similarity above unrelated similarity in both spaces, while the encoder keeps
healthy spread and a low `encoder_mean_direction_norm`. SimCLR applies its
encoder variance/covariance terms directly in this serving space; clustering
runs additionally reject narrow-cone embeddings using effective rank and
pairwise-cosine checks before sealing. BYOL's older `cosine_similarity` field
remains as an alias for the related projector value.

Training uses a shared Rich live status board by default for both supervised
and self-supervised runs. It shows epoch and batch progress, elapsed/remaining
time, learning rate, the latest train and validation metrics, and compact
history sparklines with directional indicators. Validation values remain visible
through the next training epoch until they are refreshed. Captured or
non-interactive consoles receive one compact completion line per epoch instead.
The Rich board lists every reported scalar metric and alternates metric-row
backgrounds for readability. Full metrics remain available in the run SQLite
log, `events.jsonl`, `metrics.jsonl`, CSV, and JSON artifacts. Self-supervised
metrics are appended during each epoch to `metrics/pretraining/metrics.jsonl`,
so the partial history remains available if the phase is interrupted.

Use `[training] display = "text"` for explicit epoch text, or `display = "off"`
to suppress console status. The legacy `self_supervised.verbose` setting remains
supported: `0` is quiet and `2` selects text output.

Classification defaults include `accuracy` and `macro_f1` in `[training].metrics`.
`macro_f1` is calculated from one epoch-wide confusion matrix (not as an
average of per-batch scores), so the status board and text log show both
`macro_f1` and `val_macro_f1`. A class that is neither observed nor predicted
in the measured split contributes zero, consistent with post-training
evaluation. To opt out, remove `"macro_f1"` from the metric list.

After every supervised classification epoch, Oracle Builder also runs the
broader classification metric calculation against the unaugmented training and
validation splits. It appends plot-ready records to `metrics/metrics.jsonl`:
overall and macro/micro/weighted decision metrics, ranking metrics, calibration
metrics, per-class one-vs-rest metrics, and nonzero confusion-matrix counts
(including each count normalized by its true class). Each record identifies its
epoch, split, metric family, averaging method, and, where applicable, class
label and support. The test split is deliberately excluded from this loop and
is evaluated only once during finalization.

## Finalization work

Classification finalization builds training-reference evidence, exports selected
representations, checks saved model formats, evaluates held-out data, and, when
`output.save_predictions` is enabled, generates predictions for every dataset
split. Prediction export can dominate finalization on large datasets because
exact nearest-neighbor evidence compares each prediction with all training
references. `evidence.knn_k` controls the returned neighbors, not how many
references are searched.

Evidence searches batch queries and scan reference blocks to bound temporary
memory. They remain exhaustive and exclude references sharing the query's UUID.
Equal similarities are ordered by reference index for reproducible ties.
Representation export writes all selected vector caches from one dataset/model
pass while preserving their separate NPY/JSONL provenance formats. Artifact
sealing hashes each covered file once per seal.

Streaming prediction and representation exports publish completed/total item
counts into `training-status.json`. Post-training status also includes
`stage_elapsed_seconds`, `items_per_second`, `stage_eta_seconds`, and
`stage_fraction` when counts are available. The rate is the stage-wide average;
its ETA is an estimate and includes setup time. These fields are forwarded in
worker progress events independently of console progress output.

CPU-based evidence search is sensitive to BLAS thread settings and container
CPU quotas. See [Training resource diagnostics](oracle-worker.md#training-resource-diagnostics)
before tuning worker thread pools. Disabling `evidence.enabled` omits prototype
and nearest-neighbor evidence; disabling `output.save_predictions` omits the
prediction database. Both change the produced artifacts.

## Streaming and multiple GPUs

Classification SQLite loading is streaming by default: images are decoded and
prepared lazily, batches are prefetched in bounded memory, and only lightweight
row metadata is indexed.

```toml
[distribution]
strategy = "auto" # auto, single, mirrored, cpu
fallback_to_single = true
memory_growth = true
```

`auto` leases one suitable visible GPU. Use `single` to use the first requested
or visible device deterministically, and `mirrored` only when a multi-GPU run is
intended; its global batch size must divide evenly across replicas.

## Training embedding PCA

Completed classification, embedding, and clustering training runs automatically
write `model/embedding_pca.npz` and `model/embedding_pca.json`. PCA uses every
training example once, with the final model in inference mode and unaugmented
serving preprocessing. Classification uses only labeled items in the run's
training split, excluding validation/test items. SSL-only embedding and clustering
runs use their entire training input index, including unlabeled images.
Stratified classification fits one shared basis over all training items at their
canonical serving resolutions, rather than stochastic training resolutions.

PCA centers the model's public embedding (`features` for classifiers/clustering,
`embedding` for embedding products). It performs no additional normalization,
feature rescaling, or whitening. Existing normalization inside the model is
preserved. Fitting merges centered float64 covariance batches and decomposes the
full covariance matrix; it does not sample the dataset. Numerical working memory
scales with embedding dimension squared plus one batch; item identities and
coverage checks additionally require memory proportional to training count.
The complete image/embedding array is never retained for PCA fitting.

The NumPy archive contains `mean`, row-oriented `components` ordered by decreasing
variance, `explained_variance`, `explained_variance_ratio`, `singular_values`, and
`sample_count`. It retains `min(training_count - 1, embedding_dimension)` axes,
so future inference can select a prefix without refitting. Metadata records the
training membership hash, dataset fingerprint, run/artifact identity, fit scope,
and transform convention. Both files are covered by the sealed run inventory.
Fewer than two examples produce an explicit unavailable metadata record without
a matrix. Constant embeddings have zero explained variance and zero variance
ratios; their axes provide no useful separation.
Metadata includes `effective_rank` and its numerical eigenvalue tolerance. Axes
beyond that rank have no identified training variation and should be excluded
when choosing `k`. The full nominal basis is retained for inspection; tied
eigenvalues (including zero) can have different bases if PCA is recomputed on
another platform. Future inference must reuse the saved basis.

Apply the saved transform only to embeddings from the same model and serving
preprocessing, choosing an output dimension `k`:

```python
from oracle_builder.embedding.pca import transform_embeddings

reduced = transform_embeddings(
    inference_embeddings, "runs/RUN_NAME/model/embedding_pca.npz", n_components=k
)
# Equivalent NumPy formula: (inference_embeddings - mean) @ components[:k].T
```

Inference continues to return the original embedding. The saved transform is a
portable reduction artifact; new inference batches reuse its training mean and
basis rather than fitting PCA again.

## Evaluate and infer

```bash
python3 model_evaluate.py \
  --run runs/RUN_NAME --input DATASET.sqlite --split test \
  --output evaluations/RUN_NAME-test

python3 model_inference.py \
  --run runs/RUN_NAME --input DATASET.sqlite --split all \
  --prediction-set RUN_NAME --output predictions/RUN_NAME.sqlite
```

Classification evaluation writes accuracy, micro/macro/weighted F1, balanced
accuracy, MCC, per-class precision/recall/F1/support, one-vs-rest average
precision and ROC-AUC, top-1/3/5 accuracy, log loss, Brier score, and expected
calibration error. `evaluation/metrics_long.csv` is the canonical
machine-readable results table; it includes run/dataset provenance, metric
family, averaging method, label, support, and decision rule. Calibration bins,
a reliability figure, and scalable confusion-matrix products are also written.
Segmentation reports DICE, specificity, pixel accuracy, and threshold
optimization. Inference batch size defaults to `auto`: it is selected and
verified on the inference host.

Confidence intervals are deliberately opt-in and resample a real provenance
group, rather than treating correlated images as independent observations:

```toml
[evaluation.uncertainty]
enabled = true
group_metadata_key = "cruise_id" # also supports dotted metadata paths
bootstrap_replicates = 1000
confidence_level = 0.95
seed = 123
```

## Recovery and artifacts

One rolling full-Keras recovery snapshot is written after each epoch by default,
including optimizer state. Resume validates the dataset fingerprint, split
manifest, model/training contract, and snapshot checksum.

Completed, failed, and interrupted runs are sealed artifacts. Read the
[run-artifact reference](run-artifact-v1.md) for layout, integrity, packing, and
portable/runtime boundaries.
