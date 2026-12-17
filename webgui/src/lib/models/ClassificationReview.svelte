<script lang="ts">
	import { onMount, tick } from 'svelte';
	import { api, type EvaluationRoi, type EvaluationSplit, type RecordValue, type RoiSort } from '$lib/api';
	import { evaluationSplitLabels, isEvaluationSplit } from './model-detail-paths';
	import { apiPath } from '$lib/web-paths';
	import { matrixAxes, matrixTotals, taxonomyBranches, type MatrixAxis } from './taxonomy-matrix';

	export let artifactId: string;
	export let requestedSplit: EvaluationSplit | undefined = undefined;
	export let splitHref: ((split: EvaluationSplit) => string) | undefined = undefined;

	type ClassLineage = { class_index: number; name: string; path: string[] };

	const pageSize = 24;
	const percent = (value: number) => new Intl.NumberFormat(undefined, { style: 'percent', maximumFractionDigits: 1 }).format(value);
	let labels: number[] = [];
	let names: string[] = [];
	let counts: number[][] = [];
	let hierarchy: ClassLineage[] = [];
	let groupByTaxonomy = true;
	let expanded = new Set<string>();
	let evaluationSplit = '';
	let splits: EvaluationSplit[] = [];
	let activeSplit: EvaluationSplit | undefined;
	let actualGroup: MatrixAxis | undefined;
	let predictedGroup: MatrixAxis | undefined;
	let actual: number | undefined;
	let predicted: number | undefined;
	let mistakesOnly = false;
	let offset = 0;
	let sort: RoiSort | undefined;
	let descending = false;
	let rows: EvaluationRoi[] = [];
	let total = 0;
	let datasetId: string | null = null;
	let selected = new Set<string>();
	let unavailableImages = new Set<string>();
	let evidenceLoading = true;
	let loading = false;
	let evidenceError = '';
	let roiError = '';
	let request = 0;
	let disposed = false;
	let matrixViewport: HTMLDivElement;

	$: classNames = new Map(labels.map((label, index) => [label, names[index] ?? String(label)]));
	$: paths = new Map(
		hierarchy.filter((entry) => entry.path.length > 0 && classNames.get(entry.class_index) === entry.name)
			.map((entry) => [entry.class_index, entry.path])
	);
	$: hasHierarchy = [...paths.values()].some((path) => path.length > 1);
	$: activePaths = hasHierarchy && groupByTaxonomy ? paths : new Map();
	$: branches = taxonomyBranches(activePaths);
	$: axes = matrixAxes(labels, classNames, activePaths, branches, expanded);
	$: totals = matrixTotals(counts, axes);
	$: filterAxes = matrixAxes(labels, classNames, activePaths, new Map(), new Set());
	$: exportUrl = api.classificationReviewDownloadUrl(artifactId, [...selected], activeSplit);

	onMount(() => {
		void initialize();
		return () => { disposed = true; request += 1; };
	});

	type ClassificationEvidence = {
		confusion_matrix?: { labels: number[]; class_names: string[]; matrix: number[][] };
		class_hierarchy?: ClassLineage[];
		available_splits?: EvaluationSplit[];
		matrix_split?: string;
	};

	function classificationOf(evidence: RecordValue) {
		return evidence.classification as ClassificationEvidence | null;
	}

	async function initialize() {
		try {
			const evidence = await api.artifactEvidence(artifactId);
			const artifact = evidence.artifact as { protocol?: { split?: string | null } } | undefined;
			let classification = classificationOf(evidence);
			const recorded = classification?.matrix_split ?? artifact?.protocol?.split ?? '';
			evaluationSplit = recorded;
			splits = classification?.available_splits ?? (isEvaluationSplit(recorded) ? [recorded] : []);
			if (requestedSplit && !splits.includes(requestedSplit)) {
				throw new Error(`${evaluationSplitLabels[requestedSplit]} results are unavailable for this artifact.`);
			}
			if (requestedSplit && requestedSplit !== recorded) {
				classification = classificationOf(await api.artifactEvidence(artifactId, requestedSplit));
				if (classification?.matrix_split !== requestedSplit) {
					throw new Error(`${evaluationSplitLabels[requestedSplit]} results are unavailable for this artifact.`);
				}
				evaluationSplit = requestedSplit;
			}
			activeSplit = requestedSplit;
			const matrix = classification?.confusion_matrix;
			if (matrix && Array.isArray(matrix.matrix)) {
				names = matrix.class_names ?? [];
				labels = matrix.labels ?? matrix.matrix.map((_, index) => index);
				counts = matrix.matrix;
				hierarchy = classification?.class_hierarchy ?? [];
			}
		} catch (error) {
			evidenceError = error instanceof Error ? error.message : 'Could not load evaluation evidence.';
		} finally { evidenceLoading = false; }
		if (!disposed && !(requestedSplit && evidenceError)) await loadRows();
	}

	function toggleBranch(key: string) {
		const next = new Set(expanded);
		if (next.has(key)) next.delete(key);
		else next.add(key);
		expanded = next;
		void tick().then(() => {
			const controls = matrixViewport?.querySelectorAll<HTMLButtonElement>('.branch-toggle');
			[...(controls ?? [])].find((button) => button.dataset.branchKey === key)?.focus();
		});
	}

	function filterClasses(row: MatrixAxis, column: MatrixAxis) {
		mistakesOnly = false;
		actualGroup = row.ids.length > 1 ? row : undefined;
		predictedGroup = column.ids.length > 1 ? column : undefined;
		filter(actualGroup ? undefined : row.ids[0], predictedGroup ? undefined : column.ids[0]);
	}

	function matches(axis: MatrixAxis, value: number | undefined, group: MatrixAxis | undefined) {
		return group ? group.key === axis.key : axis.ids.length === 1 && axis.ids[0] === value;
	}

	function countLabel(axis: MatrixAxis) {
		return axis.ids.length === 1 ? classNames.get(axis.ids[0]) : axis.name;
	}

	async function loadRows() {
		const id = ++request;
		loading = true;
		roiError = '';
		selected = new Set();
		try {
			const result = await api.classificationReview(artifactId, {
				actual, predicted, mistakesOnly, offset, limit: pageSize,
				...(actualGroup ? { actualGroup: actualGroup.ids } : {}),
				...(predictedGroup ? { predictedGroup: predictedGroup.ids } : {}),
				...(activeSplit ? { split: activeSplit } : {}),
				...(sort ? { sort, descending } : {}),
			});
			if (id !== request) return;
			rows = result.rows;
			total = result.total;
			datasetId = result.preview_dataset_id;
		} catch (error) {
			if (id !== request) return;
			rows = [];
			total = 0;
			roiError = error instanceof Error ? error.message : 'Could not load the ROI results.';
		} finally {
			if (id === request) loading = false;
		}
	}

	function filter(actualClass?: number, predictedClass?: number) {
		actual = actualClass;
		predicted = predictedClass;
		offset = 0;
		void loadRows();
	}

	function toggle(itemId: string) {
		const next = new Set(selected);
		if (next.has(itemId)) next.delete(itemId);
		else next.add(itemId);
		selected = next;
	}

	function markImageUnavailable(itemId: string) {
		unavailableImages = new Set([...unavailableImages, itemId]);
	}
</script>

<section class="classification-review">
	<header class="matrix-heading">
		<h3>Confusion matrix</h3>
		{#if !evidenceLoading && !evidenceError && counts.length}
			<span>{evaluationSplit === 'test' ? 'Held-out test split' : evaluationSplit === 'validation' ? 'Validation split' : evaluationSplit === 'combined' ? 'Validation + held-out test' : evaluationSplit ? `Split: ${evaluationSplit}` : 'Split unavailable'}</span>
		{/if}
		{#if splitHref && splits.length > 1}
			<nav class="split-links" aria-label="Evaluation split">
				{#each splits as split}
					<a href={splitHref(split)} aria-current={(requestedSplit ?? evaluationSplit) === split ? 'page' : undefined}>{evaluationSplitLabels[split]}</a>
				{/each}
			</nav>
		{/if}
	</header>
	{#if evidenceLoading}
		<p role="status">Loading evaluation evidence…</p>
	{:else if evidenceError}
		<p role="alert">{evidenceError}</p>
	{:else if counts.length}
		<div class="matrix-toolbar">
			<p class="matrix-instructions" id="matrix-instructions">Non-zero counts are shaded by share of the actual class. Select a count to review its ROIs.{#if branches.size} Shaded subtotal rows and columns include all classes in their branch.{/if}</p>
			{#if hasHierarchy}
				<label class="checkbox"><input type="checkbox" bind:checked={groupByTaxonomy} /> Group by taxonomy</label>
				{#if branches.size}
					<button class="quiet-button small" disabled={!expanded.size} on:click={() => expanded = new Set()}>Collapse all</button>
					<button class="quiet-button small" disabled={expanded.size === branches.size} on:click={() => expanded = new Set(branches.keys())}>Expand all</button>
				{/if}
			{/if}
		</div>
		<!-- svelte-ignore a11y_no_noninteractive_tabindex (Make both scroll axes reachable by keyboard.) -->
		<div class="matrix-viewport" role="region" tabindex="0" aria-label="Confusion matrix"
			aria-describedby="matrix-instructions" bind:this={matrixViewport}>
			<table class="matrix" style:--classes={axes.length}>
				<thead>
					<tr>
						<th class="matrix-corner" scope="col">Actual ↓ · Predicted →</th>
						{#each axes as axis (axis.key)}
							<th class="predicted-label" class:column-group={axis.startsGroup} class:subtotal={axis.branch} scope="col" aria-label={axis.name}>
								<span title={axis.name}>{axis.shortName}</span>
							</th>
						{/each}
					</tr>
				</thead>
				<tbody>
					{#each axes as row, rowIndex (row.key)}
						{@const { cells, support } = totals[rowIndex]}
						<tr class:row-group={row.startsGroup} class:subtotal-row={row.branch}>
							<th class="actual-label" scope="row" title={row.name} style:--depth={row.depth}>
								{#if row.branch}
									{@const branch = row.branch}
									<button type="button" class="branch-toggle" data-branch-key={branch.key}
										aria-expanded={expanded.has(branch.key)}
										aria-label={`${expanded.has(branch.key) ? 'Collapse' : 'Expand'} ${branch.name}`}
										title={`${expanded.has(branch.key) ? 'Collapse' : 'Expand'} ${branch.name}`}
										on:click={() => toggleBranch(branch.key)}>{expanded.has(branch.key) ? '▾' : '▸'}</button>
								{/if}
								{row.rowName}
							</th>
							{#each axes as column, columnIndex (column.key)}
								{@const value = cells[columnIndex]}
								<td class:column-group={column.startsGroup} class:subtotal-column={column.branch} class:subtotal={row.branch || column.branch} class:zero-count={value === 0}>
									{#if value}
										<button type="button" class="matrix-count" style:--intensity={support ? value / support : 0}
											aria-pressed={matches(row, actual, actualGroup) && matches(column, predicted, predictedGroup)}
											aria-label={`${countLabel(row)} predicted as ${countLabel(column)}: ${value} ROIs`}
											on:click={() => filterClasses(row, column)}>{value}</button>
									{:else}<span class="zero">0</span>{/if}
								</td>
							{/each}
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	{:else}
		<p>No confusion matrix was recorded.</p>
	{/if}

	{#if !(requestedSplit && evidenceError)}
	<h3>ROI results</h3>
	<div class="controls">
		<label>Actual class
			<select bind:value={actual} on:change={() => { actualGroup = undefined; filter(actual, predicted); }}>
				<option value={undefined}>{actualGroup ? actualGroup.name : 'All classes'}</option>
				{#each filterAxes as axis (axis.key)}<option value={axis.ids[0]}>{axis.name}</option>{/each}
			</select>
		</label>
		<label>Predicted class
			<select bind:value={predicted} on:change={() => { predictedGroup = undefined; filter(actual, predicted); }}>
				<option value={undefined}>{predictedGroup ? predictedGroup.name : 'All classes'}</option>
				{#each filterAxes as axis (axis.key)}<option value={axis.ids[0]}>{axis.name}</option>{/each}
			</select>
		</label>
		<label>Sort by
			<select bind:value={sort} on:change={() => filter(actual, predicted)}>
				<option value={undefined}>Recorded order</option><option value="confidence">Confidence</option>
				<option value="actual">Actual class</option><option value="predicted">Predicted class</option>
				<option value="roi">ROI ID</option><option value="split">Split</option>
			</select>
		</label>
		{#if sort}<button class="secondary small" on:click={() => { descending = !descending; filter(actual, predicted); }}>{descending ? 'Descending ↓' : 'Ascending ↑'}</button>{/if}
		<label class="checkbox"><input type="checkbox" bind:checked={mistakesOnly} on:change={() => filter(actual, predicted)} /> Misclassified only</label>
		{#if actual !== undefined || predicted !== undefined || actualGroup || predictedGroup || mistakesOnly}
			<button class="quiet-button small" on:click={() => { mistakesOnly = false; actualGroup = undefined; predictedGroup = undefined; filter(); }}>Clear filters</button>
		{/if}
	</div>
	{#if loading}
		<p role="status">Loading ROI results…</p>
	{:else if roiError}
		<p role="alert">{roiError}</p>
	{:else if rows.length}
		{#if !datasetId}<p>Register the frozen evaluation dataset to see images or export to Pelagia.</p>{/if}
		<div class="table-scroll">
			<table>
				<thead><tr>{#if datasetId}<th scope="col"><input type="checkbox" aria-label="Select all ROIs on this page" checked={selected.size === rows.length} on:change={() => selected = selected.size === rows.length ? new Set() : new Set(rows.map((row) => row.item_id))} /></th>{/if}<th scope="col">ROI</th><th scope="col">Actual</th><th scope="col">Predicted</th><th scope="col">Confidence</th><th scope="col">Split</th></tr></thead>
				<tbody>
					{#each rows as row}
						<tr>
							{#if datasetId}<td><input type="checkbox" aria-label={`Select ROI ${row.item_id}`} checked={selected.has(row.item_id)} on:change={() => toggle(row.item_id)} /></td>{/if}
							<td class="roi-cell">
								{#if datasetId && !unavailableImages.has(row.item_id)}
									{@const imagePath = apiPath(`/v1/datasets/${encodeURIComponent(datasetId)}/previews/${encodeURIComponent(row.item_id)}`)}
									<a href={`${imagePath}?max_size=1024`} target="_blank" rel="noreferrer" aria-label={`Open ROI ${row.item_id} preview`}>
										<img src={`${imagePath}?max_size=96`} alt="" width="44" height="44" loading="lazy" on:error={() => markImageUnavailable(row.item_id)} />
									</a>
								{/if}
								<code>{row.item_id}</code>
							</td>
							<td>{classNames.get(row.true_class) ?? row.true_class}</td>
							<td>{classNames.get(row.predicted_class) ?? row.predicted_class}</td>
							<td>{row.confidence === null ? '—' : percent(row.confidence)}</td>
							<td>{row.split ?? '—'}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
		<div class="controls footer">
			<span role="status">{offset + 1}–{offset + rows.length} of {total} ROIs</span>
			{#if total > pageSize}
				<button class="secondary small" disabled={!offset} on:click={() => { offset -= pageSize; void loadRows(); }}>Previous</button>
				<button class="secondary small" disabled={offset + pageSize >= total} on:click={() => { offset += pageSize; void loadRows(); }}>Next</button>
			{/if}
			{#if selected.size}<a href={exportUrl} download="oracle-roi-review.sqlite">Download {selected.size} for Pelagia</a>{/if}
		</div>
		{#if selected.size}<p>Import the downloaded SQLite file through <strong>Review → Import ROIs</strong> in Pelagia from an allowed server import path.</p>{/if}
	{:else if !evidenceLoading}
		<p>No ROIs match these filters.</p>
	{/if}
	{/if}
</section>

<style>
	h3 { margin: .75rem 0 .45rem; }
	p { font-size: .8rem; color: var(--muted); }
	.controls { display: flex; gap: .5rem .75rem; align-items: end; flex-wrap: wrap; margin-bottom: .45rem; }
	.controls label { max-width: min(18rem, 100%); font-size: .8rem; }
	.checkbox { display: flex; align-items: center; gap: .4rem; }
	.controls input, .matrix-toolbar input, td input, th input { width: auto; min-height: 0; }
	.matrix-heading { display: flex; flex-wrap: wrap; align-items: baseline; gap: .55rem; }
	.matrix-heading span { font-size: .76rem; color: var(--muted); }
	.split-links { display: flex; gap: .45rem; flex-wrap: wrap; margin-inline-start: auto; }
	.split-links a { padding: .2rem .4rem; color: var(--teal-dark); font-size: .8rem; text-decoration: none; }
	.split-links a[aria-current], .split-links a:hover { border-bottom: 2px solid currentColor; }
	.branch-toggle {
		padding: 0 .24rem;
		min-height: 1.2rem;
		color: var(--teal-dark);
		background: transparent;
		border-radius: .2rem;
		font: inherit;
	}
	.branch-toggle:hover:not(:disabled), .branch-toggle:focus-visible { color: var(--ink); background: var(--teal-soft); transform: none; }
	.matrix-toolbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: .3rem 1rem; margin-bottom: .45rem; }
	.matrix-toolbar label { font-size: .77rem; }
	.matrix-instructions { margin: 0; }
	.matrix-viewport {
		max-height: clamp(16rem, 48vh, 30rem);
		max-width: 100%;
		overflow: auto;
		scrollbar-gutter: stable;
		border-block: 1px solid var(--line);
	}
	.matrix-viewport:focus-visible { outline: 2px solid var(--teal); outline-offset: 2px; }
	.matrix {
		--zero-fill: color-mix(in srgb, var(--muted) 6%, var(--surface));
		--class-width: 2.35rem;
		--subtotal-rule: color-mix(in srgb, var(--teal) 47%, var(--line));
		--subtotal-fill: color-mix(in srgb, var(--teal) 13%, var(--surface));
		--row-label-width: clamp(8rem, 22vw, 14rem);
		--column-label-length: 10.75rem;
		width: calc(var(--row-label-width) + var(--classes) * var(--class-width));
		table-layout: fixed;
		border-collapse: separate;
		border-spacing: 0;
		margin-inline-end: 1.75rem;
		font-size: .73rem;
		font-variant-numeric: tabular-nums;
	}
	.matrix th {
		padding: 0;
		background: var(--surface-soft);
		color: var(--ink);
		font-size: .71rem;
		font-weight: 600;
		letter-spacing: normal;
		text-transform: none;
	}
	.matrix thead { position: sticky; top: 0; z-index: 2; }
	.matrix .matrix-corner, .matrix .actual-label {
		position: sticky;
		left: 0;
		width: var(--row-label-width);
		padding-inline: .5rem;
		box-shadow: inset -1px 0 var(--line);
	}
	.matrix .matrix-corner { z-index: 3; vertical-align: bottom; padding-block: .4rem; }
	.matrix .actual-label {
		z-index: 1;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		padding-inline-start: calc(.5rem + var(--depth) * .7rem);
	}
	.matrix .predicted-label { position: relative; width: var(--class-width); height: 11.2rem; }
	.predicted-label span {
		position: absolute;
		left: calc(50% - .28rem);
		bottom: .35rem;
		z-index: 1;
		max-width: var(--column-label-length);
		overflow: hidden;
		white-space: nowrap;
		text-overflow: ellipsis;
		transform: rotate(-75deg);
		transform-origin: left center;
	}
	.matrix .column-group { border-left: 2px solid var(--line); }
	.matrix .row-group > * { border-top: 2px solid var(--line); }
	.matrix td { height: 1.42rem; padding: 0; text-align: center; }
	.matrix-count {
		--cell-fill: color-mix(in srgb, var(--teal) calc(20% + var(--intensity) * 44%), var(--surface));
		display: block;
		width: 100%;
		min-height: 1.42rem;
		padding: .08rem .12rem;
		border-radius: 0;
		color: var(--ink);
		background: var(--cell-fill);
		font: inherit;
		font-weight: 750;
	}
	.matrix-count:hover:not(:disabled), .matrix-count:focus-visible, .matrix-count[aria-pressed='true'] {
		outline: 2px solid var(--teal);
		outline-offset: -2px;
		background: var(--cell-fill);
		transform: none;
	}
	.matrix .zero-count { background: var(--zero-fill); }
	.matrix .subtotal-row > th, .matrix thead .subtotal {
		background: var(--subtotal-fill);
		font-weight: 750;
	}
	.matrix .subtotal-row > * { border-top: 1px solid var(--subtotal-rule); }
	.matrix .subtotal-column, .matrix thead .subtotal { border-left: 1px solid var(--subtotal-rule); }
	.matrix .subtotal.zero-count { background: var(--subtotal-fill); }
	.subtotal .matrix-count {
		--cell-fill: color-mix(in srgb, var(--teal) calc(27% + var(--intensity) * 37%), var(--surface));
	}
	.zero { color: var(--muted); }

	.roi-cell { min-width: 11rem; overflow-wrap: anywhere; }
	.roi-cell img { vertical-align: middle; margin-right: .45rem; object-fit: contain; }
	.footer { margin-block: .55rem; align-items: center; }
</style>
