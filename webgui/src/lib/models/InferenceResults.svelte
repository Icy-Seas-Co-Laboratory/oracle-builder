<script lang="ts">
	import { api, type InferenceReview, type InferenceRoi, type RoiSort, type RecordValue } from '$lib/api';
	import { metricSplitLabel, modelDetailPath } from './model-detail-paths';

	let { artifactId, runId, resultHref, refreshKey = 0 }: {
		artifactId: string;
		runId?: string;
		resultHref?: (id: string) => string;
		refreshKey?: number;
	} = $props();

	const pageSize = 48;
	const format = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1, style: 'percent' });
	const number = new Intl.NumberFormat();
	const headings = { confusion: 'Confusion matrix', mapping: 'Label mapping', distribution: 'Predicted categories' };
	let runs = $state<RecordValue[]>([]);
	let listLoading = $state(true);
	let listError = $state('');
	let review = $state<InferenceReview | null>(null);
	let reviewLoading = $state(false);
	let reviewError = $state('');
	let rows = $state<InferenceRoi[]>([]);
	let total = $state(0);
	let roiLoading = $state(false);
	let roiError = $state('');
	let actual = $state<string | null | undefined>(undefined);
	let predicted = $state<number | undefined>(undefined);
	let offset = $state(0);
	let sort = $state<RoiSort>('confidence');
	let descending = $state(true);
	let reload = $state(0);
	let missingImages = $state(new Set<string>());

	const selectedRun = $derived(runs.find((run) => run.inference_run_id === runId));
	const predictedNames = $derived(new Map(review?.predicted_labels.map(({ id, name }) => [id, name])));
	const matrix = $derived.by(() => {
		const values = new Map<string | null, Map<number, number>>();
		for (const { actual: label, predicted: category, count } of review?.counts ?? []) {
			const row = values.get(label) ?? new Map();
			row.set(category, count);
			values.set(label, row);
		}
		return values;
	});

	function href(id: string) {
		return resultHref?.(id) ?? modelDetailPath(artifactId, 'inference', null, undefined, id);
	}

	$effect(() => {
		const model = artifactId;
		void refreshKey;
		void reload;
		let active = true;
		listLoading = true;
		listError = '';
		void api.inferenceRuns(model).then((response) => {
			if (active) runs = response.inference_runs;
		}).catch((error: Error) => {
			if (active) listError = error.message;
		}).finally(() => {
			if (active) listLoading = false;
		});
		return () => { active = false; };
	});

	$effect(() => {
		const id = runId;
		review = null;
		reviewError = '';
		rows = [];
		total = 0;
		missingImages = new Set();
		setFilter();
		sort = 'confidence';
		descending = true;
		if (!id) return;
		const controller = new AbortController();
		reviewLoading = true;
		void api.inferenceReview(id, { signal: controller.signal }).then((response) => {
			if (controller.signal.aborted) return;
			if (response.model_artifact_id !== artifactId) {
				reviewError = 'This result belongs to a different model.';
			} else {
				review = response;
			}
		}).catch((error: Error) => {
			if (!controller.signal.aborted) reviewError = error.message;
		}).finally(() => {
			if (!controller.signal.aborted) reviewLoading = false;
		});
		return () => controller.abort();
	});

	$effect(() => {
		if (!runId || !review) return;
		const controller = new AbortController();
		const filters = {
			actual: actual ?? undefined, unlabeled: actual === null, predicted, sort,
			descending, offset, limit: pageSize
		};
		roiLoading = true;
		roiError = '';
		void api.inferenceReviewRois(runId, filters, { signal: controller.signal }).then((response) => {
			if (controller.signal.aborted) return;
			rows = response.rows;
			total = response.total;
		}).catch((error: Error) => {
			if (controller.signal.aborted) return;
			rows = [];
			total = 0;
			roiError = error.message;
		}).finally(() => {
			if (!controller.signal.aborted) roiLoading = false;
		});
		return () => controller.abort();
	});

	function setFilter(label?: string | null, category?: number) {
		actual = label;
		predicted = category;
		offset = 0;
	}

	function markMissing(itemId: string) {
		missingImages = new Set([...missingImages, itemId]);
	}
</script>

{#if !runId}
	<section aria-label="Inference runs">
		<div class="review-heading"><h3>Inference runs</h3><button class="secondary small" onclick={() => reload++} disabled={listLoading}>Refresh runs</button></div>
		{#if listError}<p role="alert">{listError}</p>{/if}
		{#if runs.length}
			<div class="scroll">
				<table class="runs">
					<thead><tr><th>Dataset</th><th>Run</th><th>Scope</th><th>Status</th><th>Results</th></tr></thead>
					<tbody>
						{#each runs as run (run.inference_run_id)}
							{@const id = String(run.inference_run_id)}
							{@const split = (run.parameters as RecordValue | undefined)?.split}
							<tr>
								<th scope="row">{String(run.dataset_name ?? run.dataset_id)}</th>
								<td>{String(run.name)}</td>
								<td>{split === 'all' ? 'All records' : metricSplitLabel(split)}</td>
								<td>
									{['completed', 'failed', 'cancelled'].includes(String(run.status)) ? String(run.status) : String(run.job_status ?? run.status)}
									{#if Number(run.shard_count) > 0}<small>{String(run.completed_shards)} / {String(run.shard_count)} shards complete</small>{/if}
									{#if run.error ?? run.job_error}<small>{String(run.error ?? run.job_error)}</small>{/if}
								</td>
								<td>
									{#if run.output_ref}
										<a href={href(id)}>Review</a>
										<a href={api.inferenceDownloadUrl(id)}>Download</a>
									{:else}—{/if}
								</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		{:else if !listError}
			<p role="status">{listLoading ? 'Loading inference runs…' : 'No inference runs for this model.'}</p>
		{/if}
	</section>
{:else}
	<section aria-label="Inference result">
		<div class="review-heading">
			<div>
				<a href={href('')}>← Inference runs</a>
				<h3>{String(selectedRun?.dataset_name ?? selectedRun?.dataset_id ?? 'Inference result')}</h3>
				{#if selectedRun}<small>{String(selectedRun.name)}</small>{/if}
			</div>
			{#if review || selectedRun?.output_ref}<a href={api.inferenceDownloadUrl(runId)}>Download results</a>{/if}
		</div>
		{#if reviewLoading}<p role="status">Loading predictions…</p>{/if}
		{#if reviewError}<p role="alert">{reviewError}</p>{/if}
		{#if review}
			<div class="review-heading"><h4>{headings[review.mode]}</h4><small>{number.format(review.total)} ROIs{#if review.unlabeled && review.mode !== 'distribution'} · {number.format(review.unlabeled)} unlabeled{/if}</small></div>
			{#if review.mode === 'distribution'}
				<ul class="distribution">
					{#each review.predicted_labels.filter(({ count }) => count > 0).sort((a, b) => b.count - a.count) as label (label.id)}
						<li><button type="button" aria-pressed={predicted === label.id} onclick={() => setFilter(undefined, label.id)}>
							<span>{label.name}</span><strong>{number.format(label.count)}</strong>
							<progress aria-label={label.name} max={review.total} value={label.count}></progress>
						</button></li>
					{/each}
				</ul>
			{:else}
				<!-- svelte-ignore a11y_no_noninteractive_tabindex (Keep the scrollable matrix keyboard-accessible.) -->
				<div class="matrix-scroll" tabindex="0" role="region" aria-label={headings[review.mode]}>
					<table class="matrix">
						<thead><tr><th>Dataset ↓ · Model →</th>
							{#each review.predicted_labels as label (label.id)}
								<th scope="col" aria-label={label.name}><span title={label.name}>{label.name}</span></th>
							{/each}
						</tr></thead>
						<tbody>
							{#each review.actual_labels as label (label)}
								{@const row = matrix.get(label)}
								{@const support = [...(row?.values() ?? [])].reduce((sum, count) => sum + count, 0)}
								<tr><th scope="row" title={label ?? 'Unlabeled'}>{label ?? 'Unlabeled'}</th>
									{#each review.predicted_labels as category (category.id)}
										{@const value = row?.get(category.id) ?? 0}
										<td>
											{#if value}
												<button type="button" class="count" style:--share={value / support}
													aria-label={`${label ?? 'Unlabeled'} → ${category.name}: ${value} ROIs`}
													aria-pressed={actual === label && predicted === category.id}
													onclick={() => setFilter(label, category.id)}>{value}</button>
											{:else}<span class="zero">0</span>{/if}
										</td>
									{/each}
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			{/if}
			<section class="roi-results" aria-label="ROI gallery" aria-busy={roiLoading}>
				<div class="review-heading">
					<h4>ROI gallery</h4>
					<label>Sort by <select bind:value={sort} onchange={() => offset = 0}>
						<option value="confidence">Confidence</option><option value="predicted">Predicted label</option>
						{#if review.mode !== 'distribution'}<option value="actual">Dataset label</option>{/if}
						<option value="roi">ROI ID</option><option value="split">Split</option>
					</select></label>
					<button class="secondary small" onclick={() => { descending = !descending; offset = 0; }}>{descending ? 'Descending ↓' : 'Ascending ↑'}</button>
					{#if actual !== undefined || predicted !== undefined}
						<button class="secondary small" onclick={() => setFilter()}>Clear filter</button>
					{/if}
				</div>
				{#if actual !== undefined || predicted !== undefined}
					<p class="filter-label">{[actual === null ? 'Unlabeled' : actual, predicted === undefined ? undefined : predictedNames.get(predicted)].filter((label) => label !== undefined).join(' → ')}</p>
				{/if}
				{#if roiError}<p role="alert">{roiError}</p>{/if}
				{#if !rows.length && !roiError}<p role="status">{roiLoading ? 'Loading ROIs…' : 'No matching ROIs.'}</p>{/if}
				<div class="roi-gallery">
					{#each rows as roi (roi.item_id)}
						<figure>
							{#if !missingImages.has(roi.item_id)}
								<a href={api.inferenceReviewImage(runId, roi.item_id, 768)} target="_blank" rel="noreferrer">
									<img src={api.inferenceReviewImage(runId, roi.item_id)} alt={`ROI ${roi.item_id}`} loading="lazy" onerror={() => markMissing(roi.item_id)} />
								</a>
							{:else}<span class="no-image">Image unavailable</span>{/if}
							<figcaption title={roi.item_id}>
								<strong>{predictedNames.get(roi.predicted) ?? `Class ${roi.predicted}`}</strong>
								{#if review.mode !== 'distribution'}<small>{roi.actual ?? 'Unlabeled'}</small>{/if}
								<small>{roi.confidence === null ? '—' : format.format(roi.confidence)}{#if roi.split} · {metricSplitLabel(roi.split)}{/if}</small>
							</figcaption>
						</figure>
					{/each}
				</div>
				{#if total}
					<div class="review-heading pagination">
						<span role="status">{number.format(offset + 1)}–{number.format(Math.min(offset + pageSize, total))} of {number.format(total)}</span>
						<button class="secondary small" disabled={offset === 0 || roiLoading} onclick={() => offset = Math.max(0, offset - pageSize)}>Previous</button>
						<button class="secondary small" disabled={offset + pageSize >= total || roiLoading} onclick={() => offset += pageSize}>Next</button>
					</div>
				{/if}
			</section>
		{/if}
	</section>
{/if}

<style>
	.review-heading { display: flex; flex-wrap: wrap; align-items: center; gap: .45rem .8rem; margin: 0 0 .5rem; }
	.review-heading :is(h3, h4) { margin: 0; }
	.review-heading small, .filter-label { color: var(--muted); }
	.review-heading label { display: inline-flex; align-items: center; gap: .35rem; font-size: .8rem; }
	.review-heading select { width: auto; }
	.review-heading > :first-child { margin-inline-end: auto; }
	.review-heading a { color: var(--teal-dark); }
	.scroll, .matrix-scroll { overflow: auto; }
	.runs :is(th, td) { padding: .4rem .55rem; }
	.runs td a + a { margin-inline-start: .65rem; }
	.matrix-scroll { max-height: 48vh; border-block: 1px solid var(--line); }
	.matrix { width: max-content; border-collapse: separate; border-spacing: 0; table-layout: fixed; font-size: .75rem; }
	.matrix :is(th, td) { padding: 0; font-size: inherit; letter-spacing: normal; text-transform: none; }
	.matrix thead { position: sticky; top: 0; z-index: 2; }
	.matrix th { background: var(--surface-soft); color: var(--ink); }
	.matrix th:first-child { position: sticky; left: 0; width: 10rem; max-width: 10rem; z-index: 1; padding-inline: .4rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
	.matrix thead th { position: relative; width: 2.5rem; height: 9rem; vertical-align: bottom; }
	.matrix thead th:first-child { z-index: 3; padding-bottom: .35rem; }
	.matrix thead span { display: block; position: absolute; bottom: .35rem; left: 42%; max-width: 8rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; transform: rotate(-75deg); transform-origin: left center; }
	.matrix td { text-align: center; background: color-mix(in srgb, var(--muted) 2%, var(--surface)); }
	.zero { color: var(--muted); }
	.count {
		display: block; width: 100%; min-height: 1.55rem; padding: .12rem; border-radius: 0; color: var(--ink);
		--cell-fill: color-mix(in srgb, var(--teal) calc(7% + var(--share) * 19%), var(--surface));
		background: var(--cell-fill);
	}
	.count:is(:hover, :focus-visible, [aria-pressed='true']):not(:disabled) { background: var(--cell-fill); transform: none; box-shadow: inset 0 0 0 2px var(--teal); }
	.distribution { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 14rem), 1fr)); gap: .25rem 1rem; padding: 0; list-style: none; max-height: 18rem; overflow: auto; }
	.distribution button { width: 100%; display: grid; grid-template-columns: 1fr auto; text-align: left; gap: .2rem .55rem; color: var(--ink); background: transparent; padding: .35rem .4rem; }
	.distribution button:hover:not(:disabled), .distribution button[aria-pressed='true'] { background: var(--teal-soft); transform: none; }
	.distribution progress { grid-column: 1 / -1; width: 100%; height: .3rem; accent-color: var(--teal); }
	.roi-results { margin-top: 1rem; }
	.roi-gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(8rem, 1fr)); gap: .6rem; }
	.roi-gallery figure { margin: 0; min-width: 0; border-bottom: 1px solid var(--line); }
	.roi-gallery img, .no-image { display: block; width: 100%; height: 6rem; object-fit: contain; background: var(--surface-soft); }
	.no-image { text-align: center; font-size: .72rem; padding-top: 2rem; color: var(--muted); }
	.roi-gallery figcaption { padding: .25rem .1rem; display: grid; font-size: .75rem; overflow-wrap: anywhere; }
	.roi-gallery small { color: var(--muted); }
	.pagination { justify-content: flex-end; margin-top: .5rem; font-size: .78rem; }
</style>
