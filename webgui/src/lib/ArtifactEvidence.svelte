<script lang="ts">
	import { previewPath } from '$lib/web-paths';
	import { tick } from 'svelte';
	import { api, type RecordValue } from '$lib/api';
	import { formatNumber } from '$lib/number-format';
	import SslResults from '$lib/SslResults.svelte';

	export let artifactId: string;
	export let onclose: () => void;
	export let onfailure: (message: string) => void;

	type EvidenceTab = 'overview' | 'classes' | 'samples' | 'visuals';
	let evidence: RecordValue | null = null;
	let detail: RecordValue | null = null;
	let loading = true;
	let tab: EvidenceTab = 'overview';
	let preview: RecordValue | null = null;
	let previewDialog: HTMLDialogElement | undefined;
	let previewOpener: HTMLElement | undefined;

	const asRecord = (value: unknown) => value && typeof value === 'object' ? value as RecordValue : null;
	const asRecords = (value: unknown) => Array.isArray(value) ? value as RecordValue[] : [];
	const display = (value: unknown) => value === null || value === undefined || value === '' ? '—' : String(value);
	const artifact = () => asRecord(evidence?.artifact);
	const classification = () => asRecord(evidence?.classification);
	const segmentation = () => asRecord(evidence?.segmentation);
	const availability = () => asRecord(evidence?.availability);
	const media = () => asRecords(evidence?.media);
	const matrix = () => asRecord(classification()?.confusion_matrix);
	const matrixRows = () => Array.isArray(matrix()?.matrix) ? matrix()!.matrix as number[][] : [];
	const classNames = () => Array.isArray(matrix()?.class_names) ? matrix()!.class_names as string[] : [];
	const perClass = () => asRecords(classification()?.per_class_metrics);
	const worstSamples = () => asRecords(segmentation()?.worst_samples);
	const metrics = () => Object.entries(asRecord(artifact()?.metrics) ?? {}).filter(([, value]) => Number.isFinite(Number(value)));
	const posthoc = (): RecordValue | null => { const value = asRecord(evidence?.posthoc); const preprocessing = asRecord(value?.preprocessing) ?? {}; const calibration = asRecord(value?.calibration) ?? {}; return value ? { ...value, scaling: value.scaling ?? preprocessing.scaling, pca_enabled: value.pca_enabled ?? preprocessing.pca_enabled, pca_components: value.pca_components ?? preprocessing.output_dimension, calibration_method: value.calibration_method ?? calibration.method, calibration_folds: value.calibration_folds ?? calibration.folds } : null; };
	const posthocConfig = () => asRecord(evidence?.posthoc_config);
	const posthocMetrics = () => Object.entries(asRecord(posthoc()?.metrics) ?? {}).filter(([, value]) => Number.isFinite(Number(value)));
	const posthocParameters = () => asRecord(posthoc()?.selected_parameters) ?? {};
	const formatMetric = (value: unknown) => formatNumber(value);
	const rowMaximum = (row: number[]) => Math.max(...row.map(Number), 1);

	async function load() {
		loading = true;
		try { const [result, artifactDetail] = await Promise.all([api.artifactEvidence(artifactId), api.artifactDetail(artifactId).catch(() => null)]); evidence = result; detail = artifactDetail; }
		catch (error) { onfailure(error instanceof Error ? error.message : 'Could not load artifact evidence.'); onclose(); }
		finally { loading = false; }
	}

	function openPreview(item: RecordValue, event: MouseEvent) {
		preview = item;
		previewOpener = event.currentTarget instanceof HTMLElement ? event.currentTarget : undefined;
		void tick().then(() => {
			if (previewDialog && !previewDialog.open) previewDialog.showModal();
		});
	}

	function restorePreviewFocus() {
		const opener = previewOpener;
		previewOpener = undefined;
		requestAnimationFrame(() => opener?.focus());
	}

	function closePreview() {
		if (previewDialog?.open) previewDialog.close();
		preview = null;
		restorePreviewFocus();
	}

	function previewClosed() {
		preview = null;
		restorePreviewFocus();
	}

	load();
</script>

<div class="drawer-backdrop" role="presentation" on:click|self={onclose}>
	<div class="evidence-drawer" role="dialog" aria-modal="true" aria-label="Artifact evidence">
		<header class="drawer-head">
			<div><p class="eyebrow">SEALED EVIDENCE</p><h2>{display(artifact()?.name ?? 'Loading artifact…')}</h2><p>{display(artifact()?.architecture)} · {display(artifact()?.task)} · {display(asRecord(artifact()?.protocol)?.split)} split</p></div>
			<button class="icon-button" aria-label="Close evidence" on:click={onclose}>×</button>
		</header>
		{#if loading}<div class="drawer-loading">Reading artifact evidence…</div>
		{:else if evidence}
			<nav class="evidence-tabs" aria-label="Evidence sections">
				<button class:active={tab === 'overview'} on:click={() => tab = 'overview'}>Overview</button>
				{#if artifact()?.task === 'classification'}<button class:active={tab === 'classes'} on:click={() => tab = 'classes'}>Class evidence</button>{/if}
				{#if artifact()?.task === 'segmentation'}<button class:active={tab === 'samples'} on:click={() => tab = 'samples'}>Sample evidence</button>{/if}
				<button class:active={tab === 'visuals'} on:click={() => tab = 'visuals'}>Visual evidence <span>{media().length}</span></button>
			</nav>

			<div class="drawer-body">
				{#if tab === 'overview'}
					<section class="evidence-summary">
						<div><span>Artifact</span><strong>{display(artifact()?.artifact_id)}</strong></div>
						<div><span>Dataset fingerprint</span><strong>{display(artifact()?.dataset_fingerprint_sha256)}</strong></div>
						<div><span>Evidence source</span><strong>Immutable artifact files</strong></div>
					</section>
					<SslResults summary={asRecord(detail?.self_supervised)} {artifactId} />
					<section><div class="section-heading"><div><h3>Recorded metrics</h3><p>Values from the standard evaluation summary.</p></div></div><div class="evidence-metrics">{#each metrics() as [name, value]}<div><span>{name.replaceAll('_', ' ')}</span><strong>{formatMetric(value)}</strong></div>{/each}</div></section>
					{#if posthocConfig()?.enabled || posthoc()}<section><div class="section-heading"><div><h3>Post-hoc classifier</h3><p>Fitted on training embeddings; validation macro F1 selects candidates. Test metrics are held-out results.</p></div></div>{#if posthoc()}<p>{display(posthoc()?.estimator).replaceAll('_', ' ')} on {display(posthoc()?.representation).replaceAll('_', ' ')} · {display(posthoc()?.scaling)} scaling{#if posthoc()?.pca_enabled} · PCA {display(posthoc()?.pca_components)} dimensions{/if}{#if posthoc()?.calibration_method} · {display(posthoc()?.calibration_method)} calibration{/if}</p>{#if Object.keys(posthocParameters()).length}<details><summary>Selected parameters</summary><pre>{JSON.stringify(posthocParameters(), null, 2)}</pre></details>{/if}<div class="evidence-metrics">{#each posthocMetrics() as [name, value]}<div><span>Test {name.replaceAll('_', ' ')}</span><strong>{formatMetric(value)}</strong></div>{/each}</div>{:else}<p class="empty">No fitted post-hoc classifier or metrics were recorded for this artifact.</p>{/if}</section>{/if}
					<section><div class="section-heading"><div><h3>Available evidence</h3><p>Missing products are shown explicitly; the interface does not synthesize them.</p></div></div><div class="availability-grid">{#each [['confusion_matrix','Confusion matrix'],['per_class_metrics','Per-class metrics'],['sample_metrics','Sample metrics'],['overlays','Prediction overlays'],['activations','Activations / saliency']] as item}<div class:available={Boolean(availability()?.[item[0]])}><span>{availability()?.[item[0]] ? '✓' : '—'}</span><strong>{item[1]}</strong><small>{availability()?.[item[0]] ? 'Included' : 'Not included in artifact'}</small></div>{/each}</div></section>
				{:else if tab === 'classes'}
					{#if matrixRows().length}<section><div class="section-heading"><div><h3>Confusion matrix</h3><p>Rows are true classes; columns are predicted classes. Color is normalized within each row.</p></div></div><div class="matrix-scroll"><div class="confusion-matrix" style={`--matrix-size:${matrixRows().length}`} title="Confusion matrix">{#each matrixRows() as row, rowIndex}{#each row as value, columnIndex}<div class:diagonal={rowIndex === columnIndex} style={`--intensity:${Number(value) / rowMaximum(row)}`} title={`${classNames()[rowIndex] ?? rowIndex} → ${classNames()[columnIndex] ?? columnIndex}: ${value}`}>{matrixRows().length <= 15 ? value : ''}</div>{/each}{/each}</div></div></section>{/if}
					<section><div class="section-heading"><div><h3>Per-class performance</h3><p>Ordered as recorded in the artifact, typically weakest F1 first.</p></div></div>{#if perClass().length}<div class="table-scroll"><table><thead><tr><th>Class</th><th>Support</th><th>Precision</th><th>Recall</th><th>F1</th><th>Average precision</th></tr></thead><tbody>{#each perClass() as row}<tr><td><strong>{display(row.class_name)}</strong></td><td>{display(row.support)}</td><td>{formatMetric(row.precision)}</td><td>{formatMetric(row.recall)}</td><td>{formatMetric(row.f1_score)}</td><td>{formatMetric(row.average_precision)}</td></tr>{/each}</tbody></table></div>{:else}<p class="empty">This artifact does not include the standard per-class table.</p>{/if}</section>
				{:else if tab === 'samples'}
					<section><div class="section-heading"><div><h3>Lowest-performing samples</h3><p>Sample metrics sorted by Dice score; use these records to target review.</p></div></div>{#if worstSamples().length}<div class="table-scroll"><table><thead><tr><th>Sample UUID</th><th>Split</th><th>Dice</th><th>IoU</th><th>Precision</th><th>Recall</th><th>Pixel accuracy</th></tr></thead><tbody>{#each worstSamples() as row}<tr><td><code>{display(row.uuid)}</code></td><td>{display(row.split)}</td><td>{formatMetric(row.dice)}</td><td>{formatMetric(row.iou)}</td><td>{formatMetric(row.precision)}</td><td>{formatMetric(row.recall)}</td><td>{formatMetric(row.pixel_accuracy)}</td></tr>{/each}</tbody></table></div>{:else}<p class="empty">This artifact does not include standard segmentation sample metrics.</p>{/if}</section>
				{:else}
					<section><div class="section-heading"><div><h3>Artifact visualizations</h3><p>Figures, overlays, and activation products are served directly from the sealed artifact.</p></div></div>{#if media().length}<div class="evidence-gallery">{#each media() as item}<figure><button class="evidence-image-button" type="button" aria-haspopup="dialog" aria-label={`Open ${display(item.name)} full size`} on:click={(event) => openPreview(item, event)}><img src={String(item.url)} alt={display(item.name)} loading="lazy" /></button><figcaption><span class="media-kind">{display(item.kind)}</span><strong>{display(item.name)}</strong><small>{display(item.path)}</small></figcaption></figure>{/each}</div>{:else}<div class="evidence-empty"><span>◇</span><h3>No visual evidence included</h3><p>The artifact has no standard figure, overlay, activation, saliency, or Grad-CAM image files. Oracle Builder will show them here when a run records them.</p></div>{/if}</section>
				{/if}
			</div>
		{/if}
	</div>
</div>

{#if preview}
	<dialog class="evidence-preview" bind:this={previewDialog} aria-labelledby="evidence-preview-title" on:cancel|preventDefault={closePreview} on:close={previewClosed}>
		<header class="evidence-preview-head">
			<div><p class="eyebrow">ARTIFACT FIGURE</p><h2 id="evidence-preview-title">{display(preview.name)}</h2></div>
			<button class="icon-button" type="button" aria-label="Close figure preview" on:click={closePreview}>×</button>
		</header>
		<div class="evidence-preview-body"><img src={previewPath(String(preview.url))} alt={display(preview.name)} /></div>
		<footer class="evidence-preview-actions"><button type="button" class="secondary small" on:click={closePreview}>Close</button></footer>
	</dialog>
{/if}
