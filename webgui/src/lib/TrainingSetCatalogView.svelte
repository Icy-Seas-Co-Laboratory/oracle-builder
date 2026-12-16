<script lang="ts">
	import { previewPath } from '$lib/web-paths';
	import { onMount } from 'svelte';
	import { api, type RecordValue } from '$lib/api';
	import EmptyState from '$lib/EmptyState.svelte';
	import { catalogDatasetId } from '$lib/training-catalog';

	export let onuse: ((entry: RecordValue) => void) | undefined;
	export let onchanged: ((message: string) => void | Promise<void>) | undefined;
	export let onfailure: ((message: string) => void) | undefined;
	type Bundle = { familyId: string; name: string; versions: RecordValue[] };
	const asRecord = (value: unknown): RecordValue => value && typeof value === 'object' ? value as RecordValue : {};
	const asRecords = (value: unknown): RecordValue[] => Array.isArray(value) ? value as RecordValue[] : [];
	const display = (value: unknown) => value === null || value === undefined || value === '' ? '—' : String(value);
	const number = (value: unknown) => Number.isFinite(Number(value)) ? Number(value) : 0;

	let entries: RecordValue[] = [], selectedId = '', selectedIds: string[] = [], detail: RecordValue | null = null, previews: RecordValue[] = [];
	let query = '', label = '', page = 0, loading = true, loadingDetail = false, scanning = false, freezingId = '', showAllClasses = false;
	let uploadFile: File | null = null, uploading = false, uploadTransferred = 0, uploadError = '';
	let unavailable = '', detailError = '', freezeError = '', freezeStatus = '', comparison: RecordValue | null = null, comparisonError = '';
	const freezeStorageKey = 'oracle-training-catalog-freeze';
	let active = true, pollingFreeze = false;
	let minimumClassCount: number | undefined = 10;
	let cutoffValid = true, retainedClassCount = 0, excludedClassCount = 0, retainedImageCount = 0;
	const entryStatus = (entry: RecordValue) => String(entry.status ?? 'working');
	const familyId = (entry: RecordValue) => String(entry.family_id ?? entry.training_set_family ?? entry.catalog_id);
	const familyName = (entry: RecordValue) => display(entry.training_set_family ?? entry.name);
	let selectedEntry: RecordValue | undefined, selectedFamilyId = '', selectedFamilyName = '—', selectedVersions: RecordValue[] = [], selectedDatasetId = '', selectedRevisionId = '';
	let current = () => selectedEntry, versionEntries = () => selectedVersions;
	$: selectedEntry = entries.find((entry) => String(entry.catalog_id) === selectedId);
	$: selectedFamilyId = selectedEntry ? familyId(selectedEntry) : '';
	$: selectedFamilyName = selectedEntry ? familyName(selectedEntry) : '—';
	$: selectedVersions = selectedEntry ? entries.filter((entry) => familyId(entry) === selectedFamilyId).sort((a, b) => display(b.modified_at).localeCompare(display(a.modified_at))) : [];
	$: selectedDatasetId = catalogDatasetId(selectedEntry);
	$: cutoffValid = Number.isSafeInteger(minimumClassCount) && Number(minimumClassCount) >= 1;
	$: cutoffClasses = asRecords(detail?.classes ?? selectedEntry?.classes);
	$: retainedClasses = cutoffValid ? cutoffClasses.filter((item) => number(item.item_count) >= Number(minimumClassCount)) : [];
	$: retainedClassCount = retainedClasses.length;
	$: excludedClassCount = cutoffClasses.length - retainedClassCount;
	$: retainedImageCount = retainedClasses.reduce((count, item) => count + number(item.item_count), 0);
	$: selectedRevisionId = String(asRecord(selectedEntry?.dataset_info).revision_id ?? selectedEntry?.revision_id ?? '');
	// Legacy Svelte only invalidates markup for identifiers it sees. Recreate these
	// accessors from the reactive snapshots so every selected-revision consumer
	// updates in the same flush, including consumers on the long detail template.
	$: current = () => selectedEntry;
	$: versionEntries = () => selectedVersions;
	const classes = () => asRecords(detail?.classes ?? asRecord(detail?.entry).classes ?? selectedEntry?.classes);
	const classCounts = () => classes().map((item) => number(item.item_count)).filter((count) => count > 0).sort((a, b) => a - b);
	const median = (values: number[]) => values.length ? values.length % 2 ? values[(values.length - 1) / 2] : (values[values.length / 2 - 1] + values[values.length / 2]) / 2 : 0;
	const balance = () => { const counts = classCounts(); const min = counts[0] ?? 0, max = counts.at(-1) ?? 0; return { min, median: median(counts), max, ratio: min ? max / min : 0 }; };
	const visibleClasses = () => showAllClasses ? classes() : classes().slice(0, 8);
	const distribution = (): RecordValue[] => { const max = balance().max || 1; return [...classes()].sort((a, b) => number(b.item_count) - number(a.item_count)).slice(0, 8).map((item) => ({ ...asRecord(item), width: Math.max(3, (number(item.item_count) / max) * 100) })); };
	const sampleSplit = () => display(detail?.split ?? asRecord(detail?.entry).split ?? selectedEntry?.split ?? asRecord(selectedEntry?.dataset_info).split ?? 'Recorded dataset sample');
	const sampleStrategy = () => label ? `Filtered to ${label}` : 'Unfiltered catalog sample';
	const previewUrl = (sample: RecordValue) => previewPath(String(sample.preview_url ?? sample.image_url ?? ''));
	const matches = (entry: RecordValue) => [entry.name, entry.training_set_family, entry.training_set_version, entry.relative_path, catalogDatasetId(entry), ...asRecords(entry.classes).map((item) => item.name)].join(' ').toLowerCase().includes(query.toLowerCase());
	function bundles(status: 'frozen' | 'unfrozen'): Bundle[] {
		const grouped = new Map<string, Bundle>();
		for (const entry of entries.filter((entry) => matches(entry) && (status === 'frozen' ? entryStatus(entry) === 'frozen' : entryStatus(entry) !== 'frozen'))) {
			const key = familyId(entry), bundle = grouped.get(key) ?? { familyId: key, name: familyName(entry), versions: [] }; bundle.versions.push(entry); grouped.set(key, bundle);
		}
		return [...grouped.values()].map((bundle) => ({ ...bundle, versions: bundle.versions.sort((a, b) => display(b.modified_at).localeCompare(display(a.modified_at))) })).sort((a, b) => a.name.localeCompare(b.name));
	}
	const itemCount = (bundle: Bundle) => number(bundle.versions[0]?.item_count);
	const classCount = (bundle: Bundle) => number(bundle.versions[0]?.class_count);

	async function load(selectFirst = true) {
		loading = true; unavailable = '';
		try { entries = asRecords((await api.trainingCatalogEntries()).entries); if (selectFirst && (!selectedId || !entries.some((entry) => String(entry.catalog_id) === selectedId)) && entries.length) await select(String(entries.find((entry) => entryStatus(entry) === 'frozen')?.catalog_id ?? entries[0].catalog_id)); }
		catch (error) { unavailable = error instanceof Error ? error.message : 'The training-set catalog is unavailable.'; onfailure?.(unavailable); }
		finally { loading = false; }
	}
	async function scan() {
		scanning = true;
		try {
			const report = await api.scanTrainingCatalog({});
			const registration = asRecord(report.registration);
			const added = asRecords(registration.registered).length, verified = asRecords(registration.already_registered).length;
			await onchanged?.(added ? `${added} frozen training ${added === 1 ? 'set was' : 'sets were'} registered for Queue.` : verified ? 'Catalog scan complete; frozen training sets are registered and ready in Queue.' : 'Catalog scan complete; no frozen training sets were found.');
			await load();
		} catch (error) { unavailable = error instanceof Error ? error.message : 'Could not scan Oracle SQLite training sets.'; onfailure?.(unavailable); }
		finally { scanning = false; }
	}
	async function select(id: string) {
		selectedId = id; detail = null; previews = []; detailError = ''; page = 0; label = ''; showAllClasses = false; loadingDetail = true;
		try { const [nextDetail, previewResult] = await Promise.all([api.trainingCatalogDetail(id), api.trainingCatalogPreviews(id, { limit: 18 })]); if (selectedId !== id) return; detail = nextDetail; previews = asRecords(previewResult.items); }
		catch (error) { if (selectedId === id) detailError = error instanceof Error ? error.message : 'Catalog details are not available.'; }
		finally { if (selectedId === id) loadingDetail = false; }
	}
	async function loadPreviews() { if (!selectedId) return; try { previews = asRecords((await api.trainingCatalogPreviews(selectedId, { label, offset: page * 18, limit: 18 })).items); } catch (error) { detailError = error instanceof Error ? error.message : 'Sample previews are not available.'; } }
	async function watchFreeze(operationId: string, id: string) {
		if (pollingFreeze) return;
		pollingFreeze = true; freezingId = id; freezeError = ''; freezeStatus = 'Freeze queued…';
		try {
			while (active) {
				const operation = await api.operation(operationId);
				if (!active) return;
				freezeStatus = String(asRecord(operation.latest_event).message ?? 'Freezing training-set revision…');
				if (operation.status === 'completed') {
					window.sessionStorage.removeItem(freezeStorageKey);
					await load(false);
					const resultId = String(asRecord(asRecord(operation.result).entry).catalog_id ?? id);
					await select(resultId);
					await onchanged?.(resultId === id
						? 'Training-set revision frozen and registered for training.'
						: 'Filtered training set frozen and registered for training.');
					return;
				}
				if (operation.status === 'failed') {
					window.sessionStorage.removeItem(freezeStorageKey);
					throw new Error(String(operation.error ?? 'Could not freeze this training-set revision.'));
				}
				await new Promise((resolve) => setTimeout(resolve, 1_500));
			}
		} catch (error) {
			if (!active) return;
			freezeError = error instanceof Error ? error.message : 'Could not check freeze progress.';
			onfailure?.(freezeError);
		} finally {
			pollingFreeze = false;
			if (active && !window.sessionStorage.getItem(freezeStorageKey)) { freezingId = ''; freezeStatus = ''; }
		}
	}
	function resumeFreeze() {
		try {
			const pending = JSON.parse(window.sessionStorage.getItem(freezeStorageKey) ?? 'null');
			if (pending?.operationId && pending?.id) void watchFreeze(String(pending.operationId), String(pending.id));
		} catch { window.sessionStorage.removeItem(freezeStorageKey); freezingId = ''; freezeStatus = ''; }
	}
	async function freeze(id: string, cutoff?: number) {
		const entry = entries.find((item) => String(item.catalog_id) === id);
		if (freezingId || window.sessionStorage.getItem(freezeStorageKey) || !entry) return;
		if (cutoff === undefined && entryStatus(entry) !== 'working') return;
		if (cutoff !== undefined && (!Number.isSafeInteger(cutoff) || cutoff < 1 || entry.task !== 'classification')) return;
		freezingId = id; freezeError = ''; detailError = ''; freezeStatus = 'Scheduling freeze…';
		try {
			const response = await api.scheduleTrainingCatalogFreeze(id, cutoff);
			const operationId = String(asRecord(response.operation).operation_id);
			window.sessionStorage.setItem(freezeStorageKey, JSON.stringify({ operationId, id }));
			await watchFreeze(operationId, id);
		} catch (error) {
			freezeError = error instanceof Error ? error.message : 'Could not schedule this training-set freeze.';
			onfailure?.(freezeError);
			freezingId = ''; freezeStatus = '';
		}
	}
	function toggle(id: string) { selectedIds = selectedIds.includes(id) ? selectedIds.filter((value) => value !== id) : [...selectedIds, id]; comparison = null; comparisonError = ''; }
	async function compare() { try { comparison = await api.trainingCatalogComparison(selectedIds); } catch (error) { comparisonError = error instanceof Error ? error.message : 'The selected revisions could not be compared.'; } }
	function setLabel(value: string) { label = value; page = 0; void loadPreviews(); }
	function movePage(delta: number) { page = Math.max(0, page + delta); void loadPreviews(); }
	function chooseUpload(event: Event) { uploadFile = (event.currentTarget as HTMLInputElement).files?.[0] ?? null; uploadError = ''; }
	async function uploadDataset() {
		if (!uploadFile) return;
		uploading = true; uploadError = ''; uploadTransferred = 0;
		try {
			const file = uploadFile;
			const uploaded = await api.resumableUpload('datasets', file, (progress) => uploadTransferred = progress.transferredBytes);
			const report = await api.scanTrainingCatalog({ root_id: 'uploads' });
			const entry = asRecords(report.entries).find((item) => String(item.path) === String(uploaded.path));
			if (!entry) throw new Error('The uploaded file is not a readable Oracle SQLite training set.');
			uploadFile = null;
			await load(false);
			await select(String(entry.catalog_id));
			await onchanged?.(entryStatus(entry) === 'frozen'
				? `Uploaded ${display(entry.name)}. It is frozen and ready in Queue.`
				: `Uploaded ${display(entry.name)}. Freeze this revision in the catalog before training.`);
		} catch (error) {
			uploadError = error instanceof Error ? error.message : 'Could not add the dataset to the catalog.';
			onfailure?.(uploadError);
		} finally { uploading = false; }
	}
	onMount(() => {
		active = true;
		void load();
		resumeFreeze();
		return () => { active = false; };
	});
</script>

<section class="catalog-intro"><div><p class="eyebrow">TRAINING SET CATALOG</p><h1>Versioned Oracle SQLite training sets.</h1><p>Only Oracle Builder dataset revisions are cataloged. Image folders must be converted before they become training evidence.</p></div><div class="catalog-actions"><label class="dataset-upload">Upload SQLite dataset<input type="file" accept=".sqlite" on:change={chooseUpload} disabled={uploading} /><span>{uploadFile?.name ?? 'Choose .sqlite file'}</span></label><button disabled={!uploadFile || uploading} on:click={uploadDataset}>{uploading ? `Uploading ${Math.round(uploadTransferred / Math.max(uploadFile?.size ?? 1, 1) * 100)}%` : 'Upload to catalog'}</button><button class="secondary" on:click={scan} disabled={scanning}>{scanning ? 'Scanning…' : 'Scan datasets'}</button></div></section>
{#if uploading}<div class="dataset-upload-progress" role="status"><progress value={uploadTransferred} max={uploadFile?.size ?? 1}></progress><span>{Math.round(uploadTransferred / Math.max(uploadFile?.size ?? 1, 1) * 100)}% transferred; retrying the same selected file resumes its upload.</span></div>{/if}
{#if uploadError}<p class="inline-error" role="alert">{uploadError}</p>{/if}
{#if freezeStatus}<div class="freeze-progress" role="status"><progress></progress><span>{freezeStatus}</span>{#if freezeError}<button class="secondary small" on:click={resumeFreeze} disabled={pollingFreeze}>Check progress again</button>{/if}</div>{/if}

{#if unavailable}<section class="catalog-unavailable" role="status"><strong>Catalog service unavailable</strong><p>{unavailable}</p><button class="secondary small" on:click={() => load()}>Try again</button></section>
{:else if loading}<section class="panel"><p class="empty">Loading Oracle SQLite training sets…</p></section>
{:else if !entries.length}<section class="panel"><EmptyState title="No Oracle training sets discovered" text="Place Oracle Builder SQLite datasets in datasets/ or convert image folders explicitly before cataloging." action="Scan datasets" onaction={scan} /></section>
{:else}
	<section class="catalog-toolbar panel"><label>Find a family or revision<input bind:value={query} placeholder="ISIISNet, version, class…" /></label><div class="selection-actions"><span>{selectedIds.length} revisions selected</span><button class="secondary" disabled={selectedIds.length < 2} on:click={compare}>Compare revisions</button></div></section>
	{#if freezeError}<p class="inline-error" role="alert">{freezeError}</p>{/if}
	<div class="catalog-layout"><div class="catalog-tables">
		<section class="catalog-table panel" aria-label="Frozen training sets"><header><div><p class="eyebrow">READY FOR TRAINING</p><h2>Frozen training sets</h2></div><span class="count">{bundles('frozen').length}</span></header><div class="catalog-row catalog-head"><span></span><span>Training-set family</span><span>Versions</span><span>Images</span><span>Classes</span><span>Lifecycle</span></div>{#each bundles('frozen') as bundle}<div class:active={familyId(current() ?? {}) === bundle.familyId} class="catalog-row"><label class="check"><input type="checkbox" checked={selectedIds.includes(String(bundle.versions[0].catalog_id))} on:change={() => toggle(String(bundle.versions[0].catalog_id))} aria-label={`Select ${bundle.name}`} /></label><button class="catalog-name" on:click={() => select(String(bundle.versions[0].catalog_id))}><strong>{bundle.name}</strong><small>{display(bundle.versions[0].training_set_version)} · latest revision</small></button><span>{bundle.versions.length}</span><span>{itemCount(bundle).toLocaleString()}</span><span>{classCount(bundle).toLocaleString()}</span><span class="status frozen">Frozen</span></div>{/each}{#if !bundles('frozen').length}<p class="empty table-empty">No frozen revisions match this search.</p>{/if}</section>
		<section class="catalog-table panel" aria-label="Working training sets"><header><div><p class="eyebrow">NOT YET TRAINABLE</p><h2>Unfrozen training sets</h2></div><span class="count">{bundles('unfrozen').length}</span></header><div class="catalog-row catalog-head"><span></span><span>Training-set family</span><span>Versions</span><span>Images</span><span>Classes</span><span>Lifecycle</span></div>{#each bundles('unfrozen') as bundle}<div class:active={familyId(current() ?? {}) === bundle.familyId} class="catalog-row"><label class="check"><input type="checkbox" checked={selectedIds.includes(String(bundle.versions[0].catalog_id))} on:change={() => toggle(String(bundle.versions[0].catalog_id))} aria-label={`Select ${bundle.name}`} /></label><button class="catalog-name" on:click={() => select(String(bundle.versions[0].catalog_id))}><strong>{bundle.name}</strong><small>{display(bundle.versions[0].training_set_version)} · latest revision</small></button><span>{bundle.versions.length}</span><span>{itemCount(bundle).toLocaleString()}</span><span>{classCount(bundle).toLocaleString()}</span><span class="row-lifecycle"><span class="status working">{display(entryStatus(bundle.versions[0]))}</span>{#if entryStatus(bundle.versions[0]) === 'working'}<button class="secondary small" disabled={!!freezingId} on:click={() => freeze(String(bundle.versions[0].catalog_id))} aria-label={`Freeze ${bundle.name} revision ${display(bundle.versions[0].training_set_version)}`}>{freezingId === String(bundle.versions[0].catalog_id) ? 'Freezing…' : 'Freeze'}</button>{/if}</span></div>{/each}{#if !bundles('unfrozen').length}<p class="empty table-empty">No unfrozen revisions match this search.</p>{/if}</section>
	</div><aside class="catalog-detail panel">
		{#if current()}<div class="detail-title"><div><p class="eyebrow">TRAINING-SET REVISION</p><h2>{familyName(current()!)}</h2><label>Revision<select value={selectedId} on:change={(event) => select(event.currentTarget.value)}>{#each versionEntries() as version}<option value={String(version.catalog_id)}>{display(version.training_set_version)} · {entryStatus(version)}</option>{/each}</select></label></div>{#if entryStatus(current()!) === 'frozen'}<div class="detail-actions">{#if catalogDatasetId(current())}<a class="secondary small" href={api.datasetDownloadUrl(catalogDatasetId(current()))}>Download</a>{/if}{#if onuse}<button on:click={() => onuse?.(current()!)}>Use for training</button>{/if}</div>{:else if entryStatus(current()!) === 'working'}<button on:click={() => freeze(selectedId)} disabled={!!freezingId}>{freezingId === selectedId ? 'Freezing…' : 'Freeze revision'}</button>{/if}</div>
			{#if selectedEntry?.task === 'classification' && ['working', 'frozen'].includes(entryStatus(selectedEntry))}
				<form class="filtered-freeze" on:submit|preventDefault={() => freeze(selectedId, minimumClassCount)}>
					<label>Minimum examples per class
						<input type="number" min="1" step="1" required bind:value={minimumClassCount} />
					</label>
					<button class="secondary" type="submit" disabled={!!freezingId || !cutoffValid || retainedClassCount === 0}>Freeze filtered copy</button>
					{#if cutoffValid && cutoffClasses.length}
						<p aria-live="polite">{retainedImageCount.toLocaleString()} labeled images across {retainedClassCount} {retainedClassCount === 1 ? 'class' : 'classes'}. Excludes {excludedClassCount} {excludedClassCount === 1 ? 'class' : 'classes'}.</p>
					{/if}
				</form>
			{/if}
			{#if loadingDetail}<p class="empty">Reading revision metadata…</p>{:else if detailError}<div class="preview-unavailable"><strong>Details unavailable</strong><p>{detailError}</p></div>{:else}<div class="readiness" class:frozen={entryStatus(current()!) === 'frozen'}><strong>{entryStatus(current()!) === 'frozen' ? 'Ready for training' : 'Not yet trainable'}</strong><span>{entryStatus(current()!) === 'frozen' ? 'This frozen revision can be pinned to a run.' : 'Freeze this revision to lock its data identity before training.'}</span></div><div class="catalog-facts"><div><span>Images</span><strong>{number(current()?.item_count).toLocaleString()}</strong></div><div><span>Classes</span><strong>{number(current()?.class_count).toLocaleString()}</strong></div><div><span>Imbalance</span><strong>{balance().ratio ? `${balance().ratio.toFixed(1)}×` : '—'}</strong></div></div><section><h3>Class balance</h3>{#if classes().length}<div class="balance-summary"><span>Min <strong>{balance().min.toLocaleString()}</strong></span><span>Median <strong>{balance().median.toLocaleString()}</strong></span><span>Max <strong>{balance().max.toLocaleString()}</strong></span></div><div class="distribution" aria-label="Largest class distribution">{#each distribution() as item}<button class:chosen={label === String(item.name)} on:click={() => setLabel(label === String(item.name) ? '' : String(item.name))}><span>{display(item.name)}</span><i style={`width:${item.width}%`}></i><strong>{number(item.item_count).toLocaleString()}</strong></button>{/each}</div><div class="class-list">{#each visibleClasses() as item}<button class:chosen={label === String(item.name)} on:click={() => setLabel(label === String(item.name) ? '' : String(item.name))}><span>{display(item.name)}</span><strong>{number(item.item_count).toLocaleString()}</strong></button>{/each}</div>{#if classes().length > 8}<button class="quiet-button class-toggle" on:click={() => showAllClasses = !showAllClasses}>{showAllClasses ? 'Show summary' : `View all ${classes().length} classes`}</button>{/if}{:else}<p class="empty">This revision has no classification labels.</p>{/if}</section><section><div class="samples-heading"><div><h3>Sample browser</h3><p>{sampleSplit()} · {sampleStrategy()}</p></div></div>{#if previews.length}<div class="catalog-samples">{#each previews as sample}<article><img src={previewUrl(sample)} alt={`Sample ${display(sample.label ?? sample.source_key)}`} loading="lazy" /><small>{display(sample.label ?? sample.source_key)}</small></article>{/each}</div><div class="pager"><button class="secondary small" disabled={page === 0} on:click={() => movePage(-1)}>Previous</button><span>Page {page + 1}</span><button class="secondary small" disabled={previews.length < 18} on:click={() => movePage(1)}>Next</button></div>{:else}<p class="empty">This revision contains no previewable image assets.</p>{/if}</section><details><summary>Revision identity</summary><dl class="identity-grid"><div><dt>Dataset ID</dt><dd><code>{display(catalogDatasetId(current()))}</code></dd></div><div><dt>Revision ID</dt><dd><code>{display(asRecord(current()?.dataset_info).revision_id)}</code></dd></div><div><dt>Path</dt><dd>{display(current()?.path)}</dd></div></dl></details>{/if}
		{:else}<EmptyState title="Select a training-set revision" text="Choose a frozen or working revision to inspect its provenance and samples." />{/if}
	</aside></div>
{/if}

{#if comparison || comparisonError}<section class="comparison-panel panel"><div class="panel-head"><div><p class="eyebrow">REVISION COMPARISON</p><h2>Selected training-set revisions</h2></div><button class="quiet-button" on:click={() => { comparison = null; comparisonError = ''; }}>Close</button></div>{#if comparisonError}<p class="inline-error">{comparisonError}</p>{:else}<div class="comparison-grid">{#each asRecords(comparison?.entries) as entry}<article><h3>{display(entry.training_set_family ?? entry.name)}</h3><p>{display(entry.training_set_version)}</p><dl><div><dt>Images</dt><dd>{number(entry.item_count).toLocaleString()}</dd></div><div><dt>Classes</dt><dd>{number(entry.class_count).toLocaleString()}</dd></div><div><dt>Lifecycle</dt><dd>{display(entry.status)}</dd></div></dl></article>{/each}</div>{/if}</section>{/if}

<style>
	.filtered-freeze { display: flex; gap: .55rem; flex-wrap: wrap; align-items: end; margin: 1rem 0; }
	.filtered-freeze input { max-width: 12rem; }
	.filtered-freeze p { flex-basis: 100%; margin: 0; color: var(--muted); font-size: .76rem; }
	.catalog-intro,.detail-title,.catalog-toolbar,.catalog-row,.selection-actions,.panel-head,.catalog-table header{display:flex;align-items:center;gap:1rem}.catalog-intro{justify-content:space-between;margin:1.1rem 0}.catalog-intro p{max-width:46rem}.catalog-actions,.detail-actions{display:flex;align-items:end;gap:.45rem;flex-wrap:wrap}.dataset-upload{position:relative;min-width:12rem}.dataset-upload input{position:absolute;inset:0;opacity:0;cursor:pointer}.dataset-upload span{display:block;padding:.58rem .65rem;border:1px dashed #9db7b2;border-radius:7px;color:#647b81;font-size:.72rem;max-width:14rem;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.dataset-upload-progress{display:grid;gap:.25rem;margin:-.6rem 0 .8rem;color:var(--muted);font-size:.72rem}.dataset-upload-progress progress{width:100%;height:.5rem;accent-color:var(--teal)}.freeze-progress{display:flex;align-items:center;gap:.65rem;margin:.4rem 0 1rem;padding:.6rem .8rem;border:1px solid #bde0d8;border-radius:6px;background:#edf9f5;color:#17675d;font-size:.78rem}.freeze-progress progress{width:5rem;height:.5rem;accent-color:var(--teal)}.detail-actions a{text-decoration:none}.catalog-unavailable{padding:1rem;background:#fff8eb;border:1px solid #f0d8a6;border-radius:8px}.catalog-toolbar{padding:.8rem}.catalog-toolbar label{min-width:17rem}.selection-actions{margin-left:auto}.catalog-layout{display:grid;grid-template-columns:minmax(34rem,1.35fr) minmax(23rem,.85fr);gap:.75rem;align-items:start}.catalog-tables{display:grid;gap:.75rem}.catalog-table{margin:0;padding:0;overflow:hidden}.catalog-table header{justify-content:space-between;padding:.85rem 1rem;border-bottom:1px solid var(--line)}.catalog-table header h2{margin:0}.catalog-table header .eyebrow{margin:0 0 .2rem}.catalog-row{display:grid;grid-template-columns:2rem minmax(13rem,1fr) 4.5rem 6rem 4.5rem 8rem;padding:.62rem 1rem;border-bottom:1px solid var(--line);font-size:.78rem}.row-lifecycle{display:flex;align-items:center;justify-content:space-between;gap:.3rem}.row-lifecycle button{padding:.25rem .45rem;font-size:.67rem}.catalog-row.active{background:var(--teal-soft)}.catalog-head{background:#f8fafc;color:var(--muted);font-size:.64rem;font-weight:750;letter-spacing:.06em;text-transform:uppercase}.catalog-name{display:grid;justify-items:start;min-height:0;padding:0;color:var(--ink);background:transparent;text-align:left}.catalog-name:hover{color:var(--teal);background:transparent;transform:none}.catalog-name small{max-width:20rem;overflow:hidden;color:var(--muted);text-overflow:ellipsis;white-space:nowrap}.check{display:flex;align-items:center}.table-empty{padding:.8rem 1rem;margin:0}.catalog-detail{position:sticky;top:5.8rem;min-height:34rem;margin:0}.detail-title{align-items:flex-start;justify-content:space-between}.detail-title h2{margin:.1rem 0 .5rem}.detail-title label{min-width:13rem}.readiness{display:grid;gap:.18rem;margin:1rem 0;padding:.7rem;border:1px solid #f0d8a6;border-radius:6px;background:#fff8eb;font-size:.76rem}.readiness.frozen{border-color:#bde0d8;background:#edf9f5;color:#17675d}.catalog-facts{display:grid;grid-template-columns:repeat(3,1fr);gap:.45rem;margin:1rem 0}.catalog-facts div{padding:.65rem;background:#f8fafc;border:1px solid var(--line);border-radius:6px}.catalog-facts span,.catalog-facts strong{display:block}.catalog-facts span{color:var(--muted);font-size:.66rem;text-transform:uppercase}.catalog-facts strong{margin-top:.2rem;font-size:.9rem;text-transform:capitalize}.catalog-detail h3{margin:1rem 0 .25rem}.balance-summary{display:grid;grid-template-columns:repeat(3,1fr);gap:.35rem;margin:.5rem 0}.balance-summary span{padding:.45rem;background:#f8fafc;border:1px solid var(--line);border-radius:5px;color:var(--muted);font-size:.65rem;text-transform:uppercase}.balance-summary strong{margin-left:.15rem;color:var(--ink)}.distribution{display:grid;gap:.25rem;margin:.5rem 0}.distribution button{display:grid;grid-template-columns:minmax(5rem,1fr) 2.5fr 3.6rem;gap:.4rem;align-items:center;min-height:1.55rem;padding:.2rem .35rem;color:var(--ink);background:#fff;border:0;text-align:left;font-size:.68rem}.distribution button:hover{background:#f1f8f6;transform:none}.distribution i{display:block;height:.42rem;background:#84c9bc;border-radius:99px}.distribution strong{text-align:right}.class-list{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.3rem;max-height:13rem;overflow:auto}.class-list button{display:flex;justify-content:space-between;min-height:2rem;padding:.35rem .45rem;color:var(--ink);background:#fff;border:1px solid var(--line);font-size:.72rem}.class-list button.chosen,.distribution button.chosen{color:var(--teal);background:var(--teal-soft);border-color:#93c5fd}.class-toggle{margin-top:.5rem;padding:0;font-size:.72rem}.samples-heading p{margin:0;color:var(--muted);font-size:.68rem}.catalog-samples{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:.3rem}.catalog-samples article{overflow:hidden;background:#f1f5f9;border-radius:4px}.catalog-samples img{display:block;width:100%;aspect-ratio:1;height:auto;object-fit:cover}.catalog-samples small{display:none}.pager{display:flex;align-items:center;justify-content:center;gap:.5rem;margin-top:.55rem;font-size:.72rem}.comparison-panel{margin-top:.75rem}.comparison-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(13rem,1fr));gap:.65rem}.comparison-grid article{padding:.75rem;background:#f8fafc;border:1px solid var(--line);border-radius:6px}.comparison-grid h3,.comparison-grid p{margin:.1rem 0}.comparison-grid dl{margin:.5rem 0 0}.comparison-grid dl div{display:flex;justify-content:space-between;padding:.15rem 0}.comparison-grid dt{color:var(--muted)}.comparison-grid dd{margin:0}@media(max-width:960px){.catalog-layout{grid-template-columns:1fr}.catalog-detail{position:static}.catalog-row{grid-template-columns:2rem minmax(10rem,1fr) 4.5rem 5rem 4.5rem 8rem}}@media(max-width:620px){.catalog-intro,.detail-title{align-items:flex-start;flex-direction:column}.catalog-toolbar{align-items:stretch}.selection-actions{margin-left:0}.catalog-row{grid-template-columns:2rem minmax(0,1fr) 4rem 8rem}.catalog-row>:nth-child(4),.catalog-row>:nth-child(5){display:none}.catalog-facts{grid-template-columns:1fr}.catalog-samples{grid-template-columns:repeat(4,minmax(0,1fr))}}
</style>
