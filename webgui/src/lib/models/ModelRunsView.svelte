<script lang="ts">
	import { onMount, tick } from 'svelte';
	import { api, type EvaluationSplit, type RecordValue } from '$lib/api';
	import { detailSections, metricSplitLabel, modelDetailPath, type DetailSection } from './model-detail-paths';
	import PairedMetricPlot from '$lib/PairedMetricPlot.svelte';
	import PosthocControls from '$lib/PosthocControls.svelte';
	import SslResults from '$lib/SslResults.svelte';
	import ClassificationReview from './ClassificationReview.svelte';
	import ClassifierMetrics from './ClassifierMetrics.svelte';
	import InferenceResults from './InferenceResults.svelte';
	import CopyModelDescription from './CopyModelDescription.svelte';
	import { appPath } from '$lib/web-paths';
	import { subscribeOperationalRefresh } from '$lib/operational-refresh';
	import { modelCatalogClient, type CatalogQuery } from './catalog-client';

	export let oncompare: (artifactIds: string[]) => void = () => {};
	export let onfailure: (message: string) => void = () => {};
	export let focusArtifactId = '';
	export let inspectorOnly = false;
	export let routeTab: DetailSection | undefined = undefined;
	export let reviewSplit: EvaluationSplit | undefined = undefined;
	export let inferenceResultId: string | undefined = undefined;
	export let inferenceResultHref: ((id: string) => string) | undefined = undefined;
	export let sectionHref: ((section: DetailSection) => string) | undefined = undefined;
	export let splitHref: ((split: EvaluationSplit) => string) | undefined = undefined;

	type Choice = { value: string | number | boolean; label: string };
	type Field = { key: string; label?: string; type?: string; operators?: string[]; options?: Choice[] };
	const operatorLabels: Record<string, string> = { contains: 'Contains', eq: 'Is exactly', gte: 'At least', lte: 'At most' };
	// Keep the catalog scannable by default.  Less frequently compared provenance
	// remains available from the Columns picker and the sealed inspector.
	const defaults = ['name', 'status', 'architecture', 'training_set', 'macro_f1', 'accuracy', 'created_at'];
	const asRecord = (value: unknown) => value && typeof value === 'object' ? value as RecordValue : {};
	function normalizePosthocReport(value: RecordValue): RecordValue { const posthoc = asRecord(value.posthoc); if (!Object.keys(posthoc).length) return value; const preprocessing = asRecord(posthoc.preprocessing); const calibration = asRecord(posthoc.calibration); return { ...value, posthoc: { ...posthoc, scaling: posthoc.scaling ?? preprocessing.scaling, pca_enabled: posthoc.pca_enabled ?? preprocessing.pca_enabled, pca_components: posthoc.pca_components ?? preprocessing.output_dimension, calibration_method: posthoc.calibration_method ?? calibration.method, calibration_folds: posthoc.calibration_folds ?? calibration.folds } }; }
	const readable = (key: string) => key === 'evaluation_head' ? 'Metric head' : key.replaceAll('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase());
	const value = (row: RecordValue, key: string): unknown => {
		const withDatasetName = (item: unknown) => {
			if (key !== 'training_set' || typeof item !== 'string') return item;
			return inferenceDatasets.find((dataset) => String(dataset.dataset_id ?? dataset.id) === item)?.name ?? item;
		};
		if (key in row) return withDatasetName(row[key]);
		for (const group of ['metrics', 'runtime', 'model', 'training', 'metadata']) {
			const nested = asRecord(row[group]); if (key in nested) return withDatasetName(nested[key]);
		}
		return undefined;
	};
	const text = (item: unknown, key = '') => {
		if (item === null || item === undefined || item === '') return '—';
		if (key.endsWith('_bytes') && typeof item === 'number') { const units = ['B', 'KiB', 'MiB', 'GiB']; let value = item, unit = 0; while (value >= 1024 && unit < units.length - 1) { value /= 1024; unit += 1; } return `${value.toLocaleString(undefined, { maximumFractionDigits: 1 })} ${units[unit]}`; }
		if (key.endsWith('_at') && typeof item === 'string') { const date = new Date(item); return Number.isNaN(date.valueOf()) ? item : date.toLocaleString(); }
		if (key.endsWith('_seconds') && typeof item === 'number') return `${(item / 60).toLocaleString(undefined, { maximumFractionDigits: 1 })} min`;
		if (Array.isArray(item)) return item.map((value) => typeof value === 'object' ? String(asRecord(value).name ?? asRecord(value).label ?? '') : String(value)).filter(Boolean).join(', ') || '—';
		return typeof item === 'number' ? Number(item).toLocaleString(undefined, { maximumFractionDigits: 4 }) : String(item);
	};

	let pretrainingResults: RecordValue[] = [];
	let pretrainingLoading = true;
	let pretrainingError = '';
	async function loadPretraining() {
		pretrainingLoading = true; pretrainingError = '';
		try { pretrainingResults = (await api.pretrainingInitializations()).initializations; }
		catch (error) { pretrainingError = error instanceof Error ? error.message : 'Could not load pretraining results.'; }
		finally { pretrainingLoading = false; }
	}
	const referenceLabel = (ref: unknown) => {
		const record = asRecord(ref);
		return text(record.dataset_id ?? record.artifact_id ?? record.uri ?? record.path ?? (typeof ref === 'string' ? ref : undefined));
	};

	let fields: Field[] = [];
	let rows: RecordValue[] = [];
	let focusedArtifactId = '';
	$: focusedRow = rows.find((row) => id(row) === focusedArtifactId) ?? rows[0];
	const previewFields = [
		['status', 'Status'], ['architecture', 'Architecture'], ['training_set', 'Training set'],
		['macro_f1', 'Macro F1'], ['accuracy', 'Accuracy'], ['created_at', 'Created']
	];
	let visible = [...defaults];
	let search = '';
	let filterField = 'architecture';
	let filterValue = '';
	let filterOperator = '';
	let showAdvanced = false;
	let filters: Record<string, { query: unknown; label: string }> = {};
	let searchTimer: number | undefined;
	let catalogError = '';
	let catalogLoaded = false;
	$: currentField = fields.find((field) => field.key === filterField);
	$: filterOperators = currentField?.type === 'datetime'
		? ['gte', 'lte']
		: (currentField?.operators ?? ['contains', 'eq']).filter((op) => op in operatorLabels);
	$: if (!filterOperators.includes(filterOperator)) filterOperator = filterOperators[0] ?? 'eq';
	let sort: CatalogQuery['sort'] = { field: 'updated_at', direction: 'desc' };
	let selected = new Set<string>();
	let loading = true;
	let total = 0;
	let offset = 0;
	const pageSize = 50;
	let catalogRequest = 0;
	let detail: RecordValue | null = null;
	let detailError = '';
	let architecture: RecordValue | null = null;
	let history: RecordValue[] = [];
	let historyError = '';
	let historyLoading = false;
	let selectedHistoryMetric = '';
	let insight: { kind: 'metric' | 'field' | 'module' | 'model'; key: string; head?: 'neural' | 'posthoc' } | null = null;
	let insightElement: HTMLElement | null = null;
	async function selectInsight(kind: 'metric' | 'field' | 'module' | 'model', key: string, head?: 'neural' | 'posthoc') {
		insight = { kind, key, head };
		await tick();
		insightElement?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
	}
	let detailLoading = false;
	let detailRequest = 0;
	const detailTabs = Object.keys(detailSections) as DetailSection[];
	let detailTab: DetailSection = 'overview';
	$: if (routeTab) selectDetailTab(routeTab);
	function selectDetailTab(tab: DetailSection) {
		if (tab === detailTab) return;
		detailTab = tab;
		insight = null;
	}
	let renaming = false;
	let renameName = '';
	let renameBusy = false;
	let renameError = '';
	let tagInput = '';
	let showingColumns = false;
	let reindexing = false;
	let reindexNotice = '';
	let inferenceOpen = false;
	let inferenceDatasets: RecordValue[] = [];
	let workerPoolsForInference: RecordValue[] = [];
	let inferenceDatasetId = '';
	let inferencePoolId = '';
	let inferenceParallelGpu = true;
	let inferenceName = '';
	let inferenceSplit = 'all';
	let inferenceRun: RecordValue | null = null;
	let inferenceBusy = false;
	let inferenceInputsLoading = false;
	let inferenceRefresh = 0;
	let inferenceError = '';
	let posthocOpen = false;
	let posthocName = '';
	let posthocDatasetId = '';
	let posthocPoolId = '';
	let posthocValidationPercent = 20;
	let posthocTestPercent = 10;
	let posthocSplitStrategy = 'auto';
	let posthocSettings: RecordValue = { enabled: true, representation: 'fused_embedding', estimator: 'logistic_regression', scaling: 'standard', pca_enabled: false, pca_components: 32, classifier_options: {}, tune: true, seed: 42, calibration_folds: 3 };
	let posthocRun: RecordValue | null = null;
	let posthocCompareRuns: RecordValue[] = [];
	let posthocCompareError = '';
	let posthocEvents: RecordValue[] = [];
	let posthocBusy = false;
	let posthocInputsLoading = false;
	let posthocError = '';
	let upgradeOpen = false;
	let upgradeInfo: RecordValue | null = null;
	let upgradeJob: RecordValue | null = null;
	let upgradePoolId = '';
	let upgradeDatasetId = '';
	let upgradeName = '';
	let upgradeBatchSize = 32;
	let upgradeBusy = false;
	let upgradeLoading = false;
	let upgradeError = '';
	$: frozenDatasetOptions = inferenceDatasets.filter((dataset) => String(dataset.lifecycle ?? dataset.status ?? '').toLowerCase() === 'frozen');
	$: inferencePoolOptions = enabledInferencePools(workerPoolsForInference);
	$: if (inferenceDatasetId !== (detail?.artifact as RecordValue | undefined)?.dataset_id) inferenceSplit = 'all';
	function enabledInferencePools(pools: RecordValue[]) {
		return pools.filter((pool) => (pool.enabled === true || pool.enabled === 1)
			&& Array.isArray(pool.allowed_actions) && pool.allowed_actions.includes('infer'));
	}
	$: posthocDatasetOptions = frozenDatasetOptions.filter((dataset) => String(dataset.dataset_type ?? '').toLowerCase() === 'classification');
	$: posthocPoolOptions = workerPoolsForInference.filter((pool) => Array.isArray(pool.allowed_actions) && pool.allowed_actions.map(String).includes('train') && pool.enabled !== false);
	$: upgradeTrainPools = workerPoolsForInference.filter((pool) => Array.isArray(pool.allowed_actions) && pool.allowed_actions.map(String).includes('train') && pool.enabled !== false);
	$: upgradeSourceDataset = upgradeInfo ? frozenDatasetOptions.find((dataset) => String(dataset.dataset_id ?? dataset.id) === String(upgradeInfo?.dataset_id ?? '')) : undefined;
	$: latestPosthocEvent = posthocEvents.at(-1);
	$: latestPosthocProgress = [...posthocEvents].reverse().find((event) => String(event.event_type ?? '').startsWith('worker.posthoc_'));
	$: posthocProgressFraction = Number(asRecord(latestPosthocProgress?.data).stage_fraction);

	function id(row: RecordValue) { return String(row.artifact_id ?? row.id); }
	function modelPath(artifactId: string, catalogSearch = '') {
		const query = catalogSearch.trim() ? `?${new URLSearchParams({ search: catalogSearch.trim() })}` : '';
		return `${appPath(`/models/${encodeURIComponent(artifactId)}`)}${query}`;
	}
	function queryFilters() {
		const out = Object.fromEntries(Object.entries(filters).map(([key, filter]) => [key, filter.query]));
		if (search.trim()) out.search = search.trim();
		return out;
	}
	async function load(keepRows = false) {
		window.clearTimeout(searchTimer);
		const request = ++catalogRequest;
		const activeFilters = queryFilters();
		catalogError = '';
		if (!keepRows || !catalogLoaded) loading = true;
		try {
			const columns = [...new Set([...visible, ...defaults])];
			const query = { filters: activeFilters, sort, columns, offset, limit: pageSize };
			let result = await modelCatalogClient.artifactCatalogQuery(query);
			if (request !== catalogRequest) return;
			// Older orchestrators search dataset IDs. Recover dataset-name
			// matches from the dataset catalog when the native search is empty.
			if ((result.total ?? result.artifacts.length) === 0 && typeof activeFilters.search === 'string'
					&& !('dataset_id' in activeFilters)) {
				const terms = activeFilters.search.toLowerCase().split(/\s+/);
				const datasets = inferenceDatasets.length ? inferenceDatasets : await api.datasets().then((response) => response.datasets).catch(() => []);
				if (request !== catalogRequest) return;
				const datasetIds = datasets
					.filter((dataset) => terms.every((term) => String(dataset.name ?? '').toLowerCase().includes(term)))
					.map((dataset) => String(dataset.dataset_id ?? dataset.id ?? '')).filter(Boolean);
				if (datasetIds.length) {
					const { search: _search, ...remaining } = activeFilters;
					result = await modelCatalogClient.artifactCatalogQuery({ ...query, filters: { ...remaining, dataset_id: datasetIds } });
				}
			}
			if (request !== catalogRequest) return;
			total = result.total ?? result.artifacts.length;
			if (total > 0 && offset >= total) {
				offset = Math.floor((total - 1) / pageSize) * pageSize;
				void load();
				return;
			}
			rows = result.artifacts;
			catalogLoaded = true;
		} catch (error) {
			if (request !== catalogRequest) return;
			if (!Object.keys(activeFilters).length) {
				try {
					const { artifacts } = await api.artifactCatalog();
					if (request !== catalogRequest) return;
					rows = artifacts.slice(offset, offset + pageSize);
					catalogLoaded = true;
					total = artifacts.length;
					return;
				} catch { /* Use the catalog error below. */ }
			}
			if (request !== catalogRequest) return;
			catalogError = error instanceof Error ? error.message : 'Could not load model runs.';
			if (!keepRows || !catalogLoaded) {
				rows = [];
				total = 0;
			} else {
				onfailure(catalogError);
				catalogError = '';
			}
		} finally { if (request === catalogRequest) loading = false; }
	}
	async function loadSchema() {
		try {
			const schema = await modelCatalogClient.artifactFilterSchema();
			fields = schema.fields.map((field) => ({
				key: String(field.key ?? field.name),
				label: String(field.label ?? field.key ?? field.name),
				type: String(field.type ?? 'text'),
				operators: Array.isArray(field.operators) ? field.operators.map(String) : undefined,
				options: Array.isArray(field.options) ? field.options as Choice[] : undefined
			})).filter((field) => field.key && field.key !== 'undefined');
			if (!fields.some((field) => field.key === filterField)) filterField = fields[0]?.key ?? '';
			// The API schema may expose a larger operator-oriented default.  Keep the
			// browser's concise result view until the user opts into more columns.
		} catch { fields = defaults.map((key) => ({ key, label: readable(key) })); }
	}
	function setSort(key: string) { offset = 0; sort = { field: key, direction: sort?.field === key && sort.direction === 'asc' ? 'desc' : 'asc' }; void load(); }
	function toggleColumn(key: string) { offset = 0; visible = visible.includes(key) ? visible.filter((item) => item !== key) : [...visible, key]; void load(); }
	function submitSearch() { offset = 0; void load(); }
	function scheduleSearch(value: string) {
		search = value;
		offset = 0;
		loading = true;
		catalogRequest++;
		window.clearTimeout(searchTimer);
		searchTimer = window.setTimeout(submitSearch, 250);
	}
	function applyFilter() {
		if (!currentField || !filterValue.trim()) return;
		const choice = currentField.options?.[Number(filterValue)];
		let query: unknown = choice?.value;
		let label = choice?.label ?? filterValue.trim();
		if (!choice) {
			let value: string | number = label;
			if (currentField.type === 'number') {
				value = Number(value);
				if (!Number.isFinite(value)) return;
			} else if (currentField.type === 'datetime') {
				const date = new Date(value);
				if (!Number.isFinite(date.getTime())) return;
				value = date.toISOString();
			}
			query = filterOperator === 'eq' ? value : { [filterOperator]: value };
			if (filterOperator !== 'eq') label = `${operatorLabels[filterOperator]} ${label}`;
		}
		filters = { ...filters, [filterField]: { query, label } };
		filterValue = '';
		offset = 0;
		void load();
	}
	function removeFilter(key: string) {
		const next = { ...filters };
		delete next[key];
		filters = next;
		offset = 0;
		void load();
	}
	function toggle(row: RecordValue) { const next = new Set(selected); next.has(id(row)) ? next.delete(id(row)) : next.add(id(row)); selected = next; }
	async function inspect(row: RecordValue) {
		const request = ++detailRequest;
		renaming = false; renameError = ''; detailError = '';
		detailLoading = true; historyLoading = true; detail = row; architecture = null; history = []; historyError = ''; selectedHistoryMetric = ''; insight = null; detailTab = routeTab ?? 'overview';
		const detailTask = Promise.all([
			modelCatalogClient.artifactDetail(id(row)),
			modelCatalogClient.artifactArchitectureView(id(row)).catch(() => null)
		]);
		const historyTask = api.artifactHistory(id(row), 2000).catch(() => null);
		try { const [model, graph] = await detailTask; if (request !== detailRequest) return; detail = normalizePosthocReport(model); architecture = graph; }
		catch (error) { if (request === detailRequest) detailError = error instanceof Error ? error.message : 'Could not load model details.'; }
		finally { if (request === detailRequest) detailLoading = false; }
		if (request !== detailRequest) return;
		try {
			const result = await historyTask;
			if (request === detailRequest) {
				history = Array.isArray(result?.rows) ? result.rows as RecordValue[] : [];
				if (!result) historyError = 'Training history is unavailable.';
			}
		} catch (error) { if (request === detailRequest) historyError = error instanceof Error ? error.message : 'Training history is unavailable.'; }
		finally { if (request === detailRequest) historyLoading = false; }
	}
	function startRename() {
		renameName = String(detailArtifact().name ?? detail?.name ?? '');
		renameError = '';
		renaming = true;
	}
	async function saveRename() {
		const artifactId = String(detailArtifact().artifact_id ?? detail?.artifact_id ?? '');
		const name = renameName.trim();
		if (!name || name.length > 240) { renameError = 'Enter a name between 1 and 240 characters.'; return; }
		renameBusy = true; renameError = '';
		try {
			const renamed = await modelCatalogClient.renameArtifact(artifactId, name);
			if (detail && String(detailArtifact().artifact_id ?? detail.artifact_id) === artifactId) {
				detail = { ...detail, name: renamed.name, artifact: { ...detailArtifact(), name: renamed.name } };
				renaming = false;
			}
		} catch (error) { renameError = error instanceof Error ? error.message : 'Could not rename model run.'; }
		finally { renameBusy = false; }
	}
	async function addTags() {
		const tags = tagInput.split(',').map((tag) => tag.trim()).filter(Boolean);
		if (!tags.length || !selected.size) return;
		try { await modelCatalogClient.assignArtifactTags([...selected], tags); tagInput = ''; await Promise.all([load(), loadSchema()]); }
		catch (error) { onfailure(error instanceof Error ? error.message : 'Could not assign tags.'); }
	}
	async function refreshFacts() {
		reindexing = true; reindexNotice = '';
		try {
			const result = await modelCatalogClient.reindexArtifactCatalog(selected.size ? [...selected] : undefined);
			reindexNotice = `${result.refreshed.length} catalog ${result.refreshed.length === 1 ? 'record' : 'records'} refreshed from sealed evidence. Artifact files were not changed.`;
			await Promise.all([load(), loadSchema()]);
		} catch (error) { onfailure(error instanceof Error ? error.message : 'Could not refresh catalog facts.'); }
		finally { reindexing = false; }
	}
	function inferenceId(run: RecordValue | null): string {
		const nested = asRecord(run?.inference_run ?? run?.run);
		return String(run?.inference_run_id ?? run?.run_id ?? run?.id ?? nested.inference_run_id ?? nested.run_id ?? nested.id ?? '');
	}
	function inferenceStatus(run: RecordValue | null): string {
		const status = String(run?.status ?? 'submitted');
		return ['completed', 'failed', 'cancelled'].includes(status) ? status : String(run?.job_status ?? status);
	}
	function inferenceHref(runId: string) {
		return inferenceResultHref?.(runId) ?? modelDetailPath(String(detailArtifact().artifact_id), 'inference', null, undefined, runId);
	}
	async function openInference() {
		inferenceOpen = true;
		inferenceError = '';
		inferenceRun = null;
		inferenceInputsLoading = true;
		inferenceName = `Inference: ${text(detailArtifact().name ?? detailArtifact().artifact_id ?? 'model')}`;
		try {
			const [datasets, pools] = await Promise.all([api.datasets(), api.workerPools()]);
			inferenceDatasets = datasets.datasets;
			workerPoolsForInference = pools.pools;
			await tick();
			if (!frozenDatasetOptions.some((dataset) => String(dataset.dataset_id ?? dataset.id) === inferenceDatasetId)) {
				inferenceDatasetId = String(frozenDatasetOptions[0]?.dataset_id ?? frozenDatasetOptions[0]?.id ?? '');
			}
			const eligible = enabledInferencePools(pools.pools);
			if (!eligible.some((pool) => String(pool.pool_id ?? pool.id) === inferencePoolId)) {
				inferencePoolId = String(eligible[0]?.pool_id ?? eligible[0]?.id ?? '');
			}
		} catch (error) {
			inferenceError = error instanceof Error ? error.message : 'Could not load inference inputs.';
		} finally { inferenceInputsLoading = false; }
	}
	async function submitInference() {
		const modelArtifactId = String(detailArtifact().artifact_id ?? detail?.artifact_id ?? '');
		if (!modelArtifactId || !inferenceDatasetId || !inferencePoolId) { inferenceError = 'Choose a frozen dataset and an inference-capable worker pool.'; return; }
		inferenceBusy = true;
		inferenceError = '';
		try {
			const created = await api.createInferenceRun({ name: inferenceName, model_artifact_id: modelArtifactId, dataset_id: inferenceDatasetId, worker_pool_id: inferencePoolId, split: inferenceSplit, parallel_gpu: inferenceParallelGpu });
			const runId = inferenceId(created);
			if (!runId) throw new Error('The Orchestrator did not return an inference run ID.');
			inferenceRun = asRecord(created.inference_run ?? created);
			await startCreatedInference(runId);
		} catch (error) { inferenceError = error instanceof Error ? error.message : 'Could not submit inference.'; }
		finally { inferenceBusy = false; }
	}
	async function startCreatedInference(runId: string) {
		inferenceBusy = true;
		inferenceError = '';
		try {
			const started = await api.startInferenceRun(runId);
			inferenceRun = asRecord(started.inference_run ?? started);
		} catch (error) {
			inferenceError = error instanceof Error ? error.message : 'Could not start inference.';
		} finally {
			inferenceBusy = false;
			inferenceRefresh += 1;
		}
	}
	async function refreshInference() {
		const runId = inferenceId(inferenceRun);
		if (!runId) return;
		inferenceBusy = true;
		inferenceError = '';
		try {
			const result = await api.inferenceRun(runId);
			inferenceRun = asRecord(result.inference_run ?? result);
			inferenceRefresh += 1;
		} catch (error) { inferenceError = error instanceof Error ? error.message : 'Could not refresh inference status.'; }
		finally { inferenceBusy = false; }
	}
	async function cancelInference() {
		const runId = inferenceId(inferenceRun);
		if (!runId) return;
		inferenceBusy = true;
		inferenceError = '';
		try {
			const result = await api.cancelInferenceRun(runId);
			inferenceRun = asRecord(result.inference_run ?? result);
			inferenceRefresh += 1;
		} catch (error) { inferenceError = error instanceof Error ? error.message : 'Could not cancel inference.'; }
		finally { inferenceBusy = false; }
	}
	async function openPosthoc() {
		posthocOpen = true; posthocError = ''; posthocCompareError = ''; posthocRun = null; posthocCompareRuns = []; posthocEvents = [];
		posthocName = `${text(detailArtifact().name ?? 'Model')} + post-hoc`;
		posthocSettings = { ...posthocSettings, enabled: true };
		posthocInputsLoading = true;
		try {
			const [datasets, pools] = await Promise.all([api.datasets(), api.workerPools()]);
			inferenceDatasets = datasets.datasets; workerPoolsForInference = pools.pools;
			await tick();
			const sourceDatasetId = String(detailArtifact().dataset_id ?? '');
			posthocDatasetId = posthocDatasetOptions.some((dataset) => String(dataset.dataset_id) === sourceDatasetId)
				? sourceDatasetId : String(posthocDatasetOptions[0]?.dataset_id ?? '');
			posthocPoolId = String(posthocPoolOptions[0]?.pool_id ?? '');
		} catch (error) { posthocError = error instanceof Error ? error.message : 'Could not load fitting inputs.'; }
		finally { posthocInputsLoading = false; }
	}
	async function submitPosthoc() {
		const modelArtifactId = String(detailArtifact().artifact_id ?? detail?.artifact_id ?? '');
		if (!modelArtifactId || !posthocDatasetId || !posthocPoolId) { posthocError = 'Choose a frozen classification dataset and a training worker pool.'; return; }
		if (posthocValidationPercent <= 0 || posthocTestPercent <= 0 || posthocValidationPercent + posthocTestPercent >= 100) { posthocError = 'Validation and test percentages must be positive and total less than 100%.'; return; }
		posthocBusy = true; posthocError = '';
		try {
			const created = await api.createPosthocRun({ name: posthocName, model_artifact_id: modelArtifactId, dataset_id: posthocDatasetId, worker_pool_id: posthocPoolId, validation_split: posthocValidationPercent / 100, test_split: posthocTestPercent / 100, split_strategy: posthocSplitStrategy, posthoc: posthocSettings });
			const runId = String(created.posthoc_run.posthoc_run_id ?? '');
			if (!runId) throw new Error('The Orchestrator did not return a post-hoc run ID.');
			await api.startPosthocRun(runId);
			posthocRun = (await api.posthocRun(runId)).posthoc_run;
			posthocEvents = (await api.jobEvents(runId).catch(() => ({ events: [] as RecordValue[] }))).events;
		} catch (error) { posthocError = error instanceof Error ? error.message : 'Could not start post-hoc fitting.'; }
		finally { posthocBusy = false; }
	}
	function sharedPosthocSettings(estimator: string): RecordValue {
		const { classifier_options: _ignored, ...shared } = posthocSettings;
		return { ...shared, estimator, classifier_options: {} };
	}
	async function comparePosthoc() {
		const modelArtifactId = String(detailArtifact().artifact_id ?? detail?.artifact_id ?? '');
		if (!modelArtifactId || !posthocDatasetId || !posthocPoolId) { posthocError = 'Choose a frozen classification dataset and a training worker pool.'; return; }
		if (posthocValidationPercent <= 0 || posthocTestPercent <= 0 || posthocValidationPercent + posthocTestPercent >= 100) { posthocError = 'Validation and test percentages must be positive and total less than 100%.'; return; }
		posthocBusy = true; posthocError = ''; posthocCompareError = ''; posthocCompareRuns = [];
		const estimators = ['logistic_regression', 'linear_svm', 'gradient_boosting', 'shallow_mlp'];
		for (const estimator of estimators) {
			try {
				const created = await api.createPosthocRun({ name: `${posthocName} · ${estimator.replaceAll('_', ' ')}`, model_artifact_id: modelArtifactId, dataset_id: posthocDatasetId, worker_pool_id: posthocPoolId, validation_split: posthocValidationPercent / 100, test_split: posthocTestPercent / 100, split_strategy: posthocSplitStrategy, posthoc: sharedPosthocSettings(estimator) });
				const run = created.posthoc_run;
				posthocCompareRuns = [...posthocCompareRuns, run];
				await api.startPosthocRun(String(run.posthoc_run_id));
			} catch (error) { posthocCompareError = `${posthocCompareError ? `${posthocCompareError} ` : ''}${estimator.replaceAll('_', ' ')}: ${error instanceof Error ? error.message : 'submission failed.'}`; }
		}
		posthocBusy = false;
	}
	async function refreshComparePosthoc() {
		posthocBusy = true;
		try { posthocCompareRuns = await Promise.all(posthocCompareRuns.map(async (run) => (await api.posthocRun(String(run.posthoc_run_id))).posthoc_run)); }
		catch (error) { posthocCompareError = error instanceof Error ? error.message : 'Could not refresh comparison runs.'; }
		finally { posthocBusy = false; }
	}
	async function cancelComparePosthoc() {
		posthocBusy = true;
		try { posthocCompareRuns = await Promise.all(posthocCompareRuns.map(async (run) => ['indexed', 'completed', 'failed', 'cancelled'].includes(String(run.status)) ? run : (await api.cancelPosthocRun(String(run.posthoc_run_id))).posthoc_run)); }
		catch (error) { posthocCompareError = error instanceof Error ? error.message : 'Could not cancel comparison runs.'; }
		finally { posthocBusy = false; }
	}
	function compareArtifactIds() { return posthocCompareRuns.map((run) => String(run.output_artifact_id ?? '')).filter(Boolean); }
	async function refreshPosthoc() {
		const runId = String(posthocRun?.posthoc_run_id ?? ''); if (!runId) return;
		posthocBusy = true;
		try {
			const [run, eventResult] = await Promise.all([api.posthocRun(runId), api.jobEvents(runId).catch(() => ({ events: posthocEvents }))]);
			posthocRun = run.posthoc_run;
			posthocEvents = eventResult.events;
			if (posthocRun?.status === 'indexed') await load();
		}
		catch (error) { posthocError = error instanceof Error ? error.message : 'Could not refresh fit status.'; }
		finally { posthocBusy = false; }
	}
	async function cancelPosthoc() {
		const runId = String(posthocRun?.posthoc_run_id ?? ''); if (!runId) return;
		posthocBusy = true;
		try { posthocRun = (await api.cancelPosthocRun(runId)).posthoc_run; }
		catch (error) { posthocError = error instanceof Error ? error.message : 'Could not cancel fitting.'; }
		finally { posthocBusy = false; }
	}
	function upgradeJobId(job: RecordValue | null): string { return String(job?.job_id ?? job?.upgrade_job_id ?? job?.id ?? ''); }
	function upgradeStatus(job: RecordValue | null): string { return String(job?.status ?? job?.state ?? 'queued'); }
	function upgradeTerminal(job: RecordValue | null): boolean { return ['completed', 'indexed', 'failed', 'cancelled', 'canceled'].includes(upgradeStatus(job).toLowerCase()); }
	async function openUpgrade() {
		const artifactId = String(detailArtifact().artifact_id ?? detail?.artifact_id ?? '');
		if (!artifactId) return;
		upgradeOpen = true; upgradeInfo = null; upgradeJob = null; upgradeError = ''; upgradeLoading = true;
		upgradeName = String(detailArtifact().name ?? detail?.name ?? '');
		try {
			const [info, datasets, pools] = await Promise.all([api.artifactUpgradeInfo(artifactId), api.datasets(), api.workerPools()]);
			upgradeInfo = info; inferenceDatasets = datasets.datasets; workerPoolsForInference = pools.pools;
			const sourceDatasetId = String(info.dataset_id ?? detailArtifact().dataset_id ?? '');
			const sourceDataset = datasets.datasets.find((dataset) => String(dataset.dataset_id ?? dataset.id) === sourceDatasetId && String(dataset.lifecycle ?? dataset.status ?? '').toLowerCase() === 'frozen');
			const trainPools = pools.pools.filter((pool) => Array.isArray(pool.allowed_actions) && pool.allowed_actions.map(String).includes('train') && pool.enabled !== false);
			upgradeDatasetId = sourceDataset ? sourceDatasetId : '';
			upgradePoolId = String(trainPools[0]?.pool_id ?? trainPools[0]?.id ?? '');
		} catch (error) { upgradeError = error instanceof Error ? error.message : 'Could not load artifact upgrade options.'; }
		finally { upgradeLoading = false; }
	}
	async function submitUpgrade() {
		const artifactId = String(detailArtifact().artifact_id ?? detail?.artifact_id ?? '');
		if (!artifactId || !upgradePoolId) { upgradeError = 'Choose a training worker pool.'; return; }
		if (Boolean(upgradeInfo?.pca_requires_dataset) && !upgradeDatasetId) { upgradeError = 'Choose the original frozen dataset to add PCA support.'; return; }
		if (!Number.isInteger(upgradeBatchSize) || upgradeBatchSize < 1) { upgradeError = 'Batch size must be a positive whole number.'; return; }
		upgradeBusy = true; upgradeError = '';
		try {
			const body: RecordValue = { worker_pool_id: upgradePoolId, batch_size: upgradeBatchSize, name: upgradeName.trim() || undefined };
			if (Boolean(upgradeInfo?.pca_requires_dataset)) body.dataset_id = upgradeDatasetId;
			upgradeJob = await api.upgradeArtifact(artifactId, body);
		} catch (error) { upgradeError = error instanceof Error ? error.message : 'Could not queue artifact upgrade.'; }
		finally { upgradeBusy = false; }
	}
	async function refreshUpgrade() {
		const jobId = upgradeJobId(upgradeJob); if (!jobId) return;
		upgradeBusy = true;
		try { upgradeJob = await api.artifactUpgrade(jobId); if (upgradeJob?.output_artifact_id) await load(); }
		catch (error) { upgradeError = error instanceof Error ? error.message : 'Could not refresh artifact upgrade status.'; }
		finally { upgradeBusy = false; }
	}
	$: graph = asRecord(architecture?.architecture ?? architecture);
	$: ssl = sslSummary(detail);
	$: modules = [
		...(Array.isArray(graph.modules) ? graph.modules : ['Input', 'Encoder', 'Embedding', 'Classifier'])
			.map(moduleRecord)
			.filter((module) => String(module.id) !== 'posthoc' || Boolean(detail?.posthoc)),
		...(ssl ? [{ id: 'self_supervised', label: 'Representation pretraining' }] : [])
	];
	$: selectedModule = modules.find((module) => String(module.id) === insight?.key) ?? {};
	function detailArtifact(): RecordValue { return asRecord(detail?.artifact); }
	function derivedLineage(): RecordValue { return asRecord(asRecord(detail?.manifest).lineage); }
	function isDerivedPosthoc(): boolean { return Boolean(derivedLineage().source_model_artifact_id); }
	function neuralTestMetrics(): RecordValue {
		return asRecord(detail?.neural_evaluation ?? (isDerivedPosthoc() ? null : detailArtifact().metrics));
	}
	function posthocTestMetrics(): RecordValue { return asRecord(asRecord(detail?.posthoc).metrics); }
	function posthocValidationMetrics(): RecordValue { return asRecord(asRecord(detail?.posthoc).validation_metrics); }
	function posthocCandidates(): RecordValue[] { const candidates = asRecord(detail?.posthoc).candidates; return Array.isArray(candidates) ? candidates.map(asRecord) : []; }
	function posthocRequested(): boolean { return asRecord(detail?.posthoc_config ?? asRecord(detail?.config).posthoc).enabled === true; }
	function sslSummary(modelDetail: RecordValue | null): RecordValue | null {
		const summary = asRecord(modelDetail?.self_supervised);
		return summary.enabled === true || summary.status === 'complete' || Number(summary.completed_epochs) > 0 ? summary : null;
	}
	function neuralDatasetId(): unknown { return detail?.neural_dataset_id ?? derivedLineage().original_neural_dataset_id ?? (isDerivedPosthoc() ? null : detailArtifact().dataset_id); }
	function posthocDatasetIdForDetail(): unknown { return asRecord(asRecord(detail?.posthoc).training_dataset).dataset_id ?? derivedLineage().posthoc_dataset_id ?? detailArtifact().dataset_id; }
	function latestNeuralValidation(key: string): unknown { return [...history].reverse().find((row) => typeof row[`val_${key}`] === 'number')?.[`val_${key}`]; }
	function detailFacts(): RecordValue { return asRecord(asRecord(detail?.facts).facts); }
	function detailValue(key: string): unknown { return value(detailFacts(), key) ?? value(detailArtifact(), key) ?? value(asRecord(detail), key); }
	function fieldSource(row: RecordValue, key: string): RecordValue { return asRecord(asRecord(row.field_sources)[key]); }
	function catalogScoreSplit(row: RecordValue, key: string) {
		const source = fieldSource(row, key);
		if (source.source === 'training_history') return source.split ? `${metricSplitLabel(source.split)} · epoch` : 'Epoch · split unrecorded';
		return metricSplitLabel(asRecord(row.protocol).split);
	}
	function neuralScoreSplit() {
		return metricSplitLabel(isDerivedPosthoc() ? 'test' : asRecord(detailArtifact().protocol).split ?? 'test');
	}
	function sourceTitle(row: RecordValue, key: string): string {
		const source = fieldSource(row, key);
		return source.status ? `${text(value(row, key), key)} · ${String(source.status).replaceAll('_', ' ')} from ${String(source.source).replaceAll('_', ' ')}` : text(value(row, key), key);
	}
	function detailSources(): [string, RecordValue][] { return Object.entries(asRecord(detailFacts().field_sources)).map(([key, source]) => [key, asRecord(source)]); }
	function detailRuntime(): unknown { return value(asRecord(detail), 'training_seconds') ?? value(asRecord(detailArtifact().runtime), 'training_time_seconds') ?? value(asRecord(detail), 'runtime_seconds'); }
	function modelInspection(): RecordValue { return asRecord(detail?.model_inspection); }
	function resolvedConfig(): RecordValue { return asRecord(detail?.config); }
	function modelConfig(): RecordValue { return asRecord(resolvedConfig().model); }
	function chartKeys(): string[] {
		const keys = new Set(history.flatMap((row) => Object.keys(row).filter((key) => !['epoch', 'step', 'batch'].includes(key) && history.some((item) => typeof item[key] === 'number' && Number.isFinite(item[key] as number))).map((key) => key.replace(/^val_/, ''))));
		const priority = (key: string) => { const index = ['loss', 'accuracy', 'macro_f1'].indexOf(key); return index < 0 ? 100 : index; };
		return [...keys].sort((left, right) => priority(left) - priority(right) || left.localeCompare(right));
	}
	function canonicalMetric(key: string): string {
		const name = key.replace(/^val_/, '');
		const match = name.match(/^(f1|precision|recall)_(micro|macro|weighted)$/);
		return match ? `${match[2]}_${match[1]}` : name;
	}
	function matchingChart(key: string): string | null { return chartKeys().find((item) => canonicalMetric(item) === canonicalMetric(key)) ?? null; }
	function moduleRecord(module: unknown): RecordValue { return typeof module === 'string' ? { id: module.toLowerCase(), label: module } : asRecord(module); }
	function stemLayer(): RecordValue { const layers = Array.isArray(modelInspection().layers) ? modelInspection().layers as RecordValue[] : []; return layers.find((layer) => String(layer.name).includes('stem_conv')) ?? layers.find((layer) => String(layer.class_name) === 'Conv2D') ?? {}; }
	function moduleDetails(module: RecordValue): [string, unknown][] {
		// The selected architecture stage is the authority here.  Falling back to
		// the resolved run configuration is useful for older artifacts, but must
		// never replace values recorded on the stage itself.
		const config = { ...asRecord(module.settings), ...asRecord(module.config) };
		if (module.id === 'stem') {
			const stem = asRecord(resolvedConfig().stem);
			const layer = stemLayer();
			return [['Kernel size', config.kernel_size ?? layer.kernel_size ?? stem.kernel_size ?? modelConfig().stem_kernel_size], ['Stride', config.stride ?? config.strides ?? layer.strides ?? stem.stride ?? modelConfig().stem_stride], ['Filters', config.filters ?? config.width ?? layer.filters ?? stem.width ?? modelConfig().stem_filters ?? modelConfig().base_filters], ['Pooling', config.pool ?? config.pooling ?? stem.pool ?? modelConfig().stem_pool]];
		}
		return Object.entries(config).filter(([, item]) => item !== null && item !== undefined).slice(0, 12);
	}
	function modelFacts(): [string, unknown][] {
		const encoder = asRecord(resolvedConfig().encoder);
		return ([['Architecture', detailArtifact().architecture ?? encoder.family ?? asRecord(resolvedConfig().run).model], ['Variant', detailArtifact().variant ?? encoder.variant ?? modelConfig().variant], ['Layers', modelInspection().layer_count ?? (Array.isArray(modelInspection().layers) ? (modelInspection().layers as unknown[]).length : null)], ['Model parameters', modelInspection().parameter_count], ['Trainable parameters', modelInspection().trainable_parameter_count], ['Non-trainable parameters', modelInspection().non_trainable_parameter_count], ['Optimizer state parameters', modelInspection().optimizer_parameter_count], ['Framework', modelInspection().framework]] as [string, unknown][]).filter(([, item]) => item !== null && item !== undefined);
	}
	function fieldContext(key: string): string {
		if (key === 'training_set') return 'Frozen dataset used to train this model. Its identity is recorded in the sealed configuration.';
		if (key === 'stem_size') return 'The stem is the first convolution stage. Open its architecture chip for kernel, stride, and filter details.';
		if (key === 'macro_f1') return 'Macro F1 gives every class equal weight when averaging class F1 scores.';
		if (key === 'loss') return 'The optimization objective. A lower value is usually better for the same task and protocol.';
		if (key === 'accuracy') return 'Fraction of correctly classified examples on the recorded evaluation split.';
		if (key === 'balanced_accuracy') return 'Average recall across classes. Each class contributes equally even when class sizes differ.';
		if (key === 'macro_precision') return 'Precision averaged equally across classes.';
		if (key === 'macro_recall') return 'Recall averaged equally across classes.';
		if (key === 'macro_average_precision') return 'Average precision from prediction scores, averaged equally across classes.';
		if (key === 'mean_dice') return 'Average overlap between predicted and reference masks, measured with the Dice coefficient.';
		if (key === 'mean_iou') return 'Average intersection over union between predicted and reference masks.';
		return 'This value comes from the artifact catalog. Its provenance is shown below when available.';
	}
	onMount(() => {
		if (inspectorOnly && focusArtifactId) {
			void inspect({ artifact_id: focusArtifactId });
		} else {
			search = new URLSearchParams(window.location.search).get('search') ?? '';
			void Promise.all([loadSchema(), load(), loadPretraining()]);
		}
		void api.datasets().then((result) => inferenceDatasets = result.datasets).catch(() => {});
		const unsubscribe = subscribeOperationalRefresh((reason) => {
			if (!inspectorOnly && reason === 'manual' && !loading) void load(true);
		});
		const timer = window.setInterval(() => {
			if (posthocOpen && posthocRun && !posthocBusy && !['indexed', 'failed', 'cancelled'].includes(String(posthocRun.status))) void refreshPosthoc();
			if (posthocOpen && posthocCompareRuns.some((run) => !['indexed', 'failed', 'cancelled'].includes(String(run.status))) && !posthocBusy) void refreshComparePosthoc();
			if (upgradeOpen && upgradeJob && !upgradeBusy && !upgradeTerminal(upgradeJob)) void refreshUpgrade();
		}, 3000);
		return () => { unsubscribe(); window.clearInterval(timer); window.clearTimeout(searchTimer); };
	});
</script>

{#if !inspectorOnly}
<section class="runs-toolbar" aria-label="Model run controls">
	<form class="search" on:submit|preventDefault={submitSearch}>
		<label><span>Search models</span><input type="search" value={search} on:input={(event) => scheduleSearch(event.currentTarget.value)} placeholder="Name, architecture, dataset, tag…" /></label>
	</form>
	<button class="secondary" aria-expanded={showAdvanced} aria-controls="model-advanced-filters" on:click={() => showAdvanced = !showAdvanced}>
		Advanced filters{Object.keys(filters).length ? ` (${Object.keys(filters).length})` : ''}
	</button>
	<div class="column-picker"><button class="secondary" aria-expanded={showingColumns} on:click={() => showingColumns = !showingColumns}>Columns ({visible.length})</button>{#if showingColumns}<div class="column-menu">{#each fields as field}<label><input type="checkbox" checked={visible.includes(field.key)} on:change={() => toggleColumn(field.key)} /> {field.label ?? readable(field.key)}</label>{/each}<button class="quiet-button small" disabled={reindexing || loading} on:click={refreshFacts}>Refresh catalog facts</button></div>{/if}</div>
</section>

{#if reindexNotice}<p class="catalog-note" role="status">{reindexNotice}</p>{/if}

{#if showAdvanced}
	<form id="model-advanced-filters" class="runs-toolbar advanced-filters" on:submit|preventDefault={applyFilter}>
		<label><span>Field</span><select bind:value={filterField} on:change={() => { filterValue = ''; filterOperator = ''; }}>
			{#each fields as field}<option value={field.key}>{field.label ?? readable(field.key)}</option>{/each}
		</select></label>
		{#if currentField?.options}
			<label><span>Value</span><select bind:value={filterValue} required><option value="" disabled>Choose a value</option>
				{#each currentField.options as choice, index}<option value={String(index)}>{choice.label}</option>{/each}
			</select></label>
		{:else if currentField}
			<label><span>Operator</span><select bind:value={filterOperator}>
				{#each filterOperators as op}<option value={op}>{operatorLabels[op]}</option>{/each}
			</select></label>
			<label><span>Value</span>
				{#if currentField.type === 'number'}<input type="number" step="any" value={filterValue} on:input={(event) => filterValue = event.currentTarget.value} required />
				{:else if currentField.type === 'datetime'}<input type="datetime-local" bind:value={filterValue} required />
				{:else}<input type="text" bind:value={filterValue} required />{/if}
			</label>
		{/if}
		<button type="submit" disabled={!currentField || !filterValue.trim()}>{filterField in filters ? 'Update filter' : 'Add filter'}</button>
	</form>
{/if}
{#if Object.keys(filters).length}<div class="filter-chips" aria-label="Active model filters">{#each Object.entries(filters) as [key, item]}<button class="filter-chip" on:click={() => removeFilter(key)} aria-label={`Remove ${readable(key)} filter: ${item.label}`}>{readable(key)}: {item.label} ×</button>{/each}<button class="quiet-button small" on:click={() => { filters = {}; submitSearch(); }}>Clear filters</button></div>{/if}

{#if selected.size}<section class="selection-bar"><strong>{selected.size} selected</strong><label><span>Tags (comma separated)</span><input bind:value={tagInput} placeholder="baseline, reviewed" /></label><button class="secondary" on:click={addTags}>Add tags</button><button disabled={selected.size < 2} on:click={() => oncompare([...selected])}>Compare selected</button><button class="quiet-button small" disabled={reindexing || loading} on:click={refreshFacts}>Refresh catalog facts</button><button class="quiet-button" on:click={() => selected = new Set()}>Clear</button></section>{/if}

<div class="catalog-panes">
	<section class="catalog-results" aria-label="Model results">
		<div class="runs-table-wrap">
			{#if loading}
				<p class="empty" role="status">Loading models…</p>
			{:else if catalogError}
				<p class="empty" role="alert">{catalogError}</p>
			{:else if !rows.length}
				<p class="empty">No models match these filters.</p>
			{:else}
				<table>
					<thead>
						<tr>
							<th><input class="selection-box" type="checkbox" aria-label="Select all visible models" checked={rows.every((row) => selected.has(id(row)))} on:change={() => selected = new Set(rows.every((row) => selected.has(id(row))) ? [] : rows.map(id))} /></th>
							{#each visible as column}
								<th aria-sort={sort?.field === column ? (sort.direction === 'asc' ? 'ascending' : 'descending') : undefined}>
									<button class="sort-button" on:click={() => setSort(column)}>{readable(column)} {sort?.field === column ? (sort.direction === 'asc' ? '↑' : '↓') : ''}</button>
								</th>
							{/each}
							<th>Inspect</th>
						</tr>
					</thead>
					<tbody>
						{#each rows as row (id(row))}
							{@const artifactId = id(row)}
							{@const name = text(value(row, 'name') ?? artifactId)}
							<tr class:selected={selected.has(artifactId)} class:focused={row === focusedRow} on:focusin={() => focusedArtifactId = artifactId}>
								<td><input class="selection-box" type="checkbox" aria-label={`Select ${name}`} checked={selected.has(artifactId)} on:change={() => toggle(row)} /></td>
								{#each visible as column}
									<td title={sourceTitle(row, column)}>
										{#if column === 'name'}
											<button class="preview-link" aria-current={row === focusedRow ? 'true' : undefined} aria-controls="model-preview" on:click={() => focusedArtifactId = artifactId}>{name}</button>
										{:else if column === 'status' || column === 'lifecycle'}
											<span class="status {String(value(row, column))}">{text(value(row, column), column)}</span>
										{:else if column === 'evaluation_head'}
											<span class="metric-head-label {String(value(row, column) ?? 'neural')}">{value(row, column) === 'posthoc' ? 'Post-hoc' : 'Neural'}</span>
										{:else if (column === 'accuracy' || column === 'macro_f1') && value(row, column) != null}
											<div class="catalog-score">{text(value(row, column))}<small>{catalogScoreSplit(row, column)}</small></div>
										{:else}
											{text(column === 'training_set' ? (row.dataset_name ?? value(row, column)) : value(row, column), column)}
										{/if}
									</td>
								{/each}
								<td><a class="details-link" href={modelPath(artifactId, search)}>Details<span class="sr-only"> for {name}</span></a></td>
							</tr>
						{/each}
					</tbody>
				</table>
			{/if}
		</div>

		{#if !loading && !catalogError && total > 0}
			<div class="catalog-pagination">
				<span role="status">{total > pageSize ? `${offset + 1}–${Math.min(offset + rows.length, total)} of ${total}` : total} {total === 1 ? 'model' : 'models'}</span>
				{#if total > pageSize}
					<button class="secondary small" disabled={offset === 0} on:click={() => { offset = Math.max(0, offset - pageSize); void load(); }}>Previous</button>
					<button class="secondary small" disabled={offset + pageSize >= total} on:click={() => { offset += pageSize; void load(); }}>Next</button>
				{/if}
			</div>
		{/if}
	</section>

	{#if focusedRow && !catalogError}
		<section id="model-preview" class="catalog-preview" aria-labelledby="model-preview-title">
			<header>
				<h2 id="model-preview-title" aria-live="polite">{text(value(focusedRow, 'name') ?? id(focusedRow))}</h2>
				<a class="details-link" href={modelPath(id(focusedRow), search)}>Open full details</a>
			</header>
			<dl>
				{#each previewFields as [field, label]}
					<div>
						<dt>{label}{#if (field === 'accuracy' || field === 'macro_f1') && value(focusedRow, field) != null}{` · ${catalogScoreSplit(focusedRow, field)}`}{/if}</dt>
						<dd>{text(field === 'training_set' ? (focusedRow.dataset_name ?? value(focusedRow, field)) : value(focusedRow, field), field)}</dd>
					</div>
				{/each}
			</dl>
		</section>
	{/if}
</div>

<details class="pretraining-catalog" aria-label="Pretraining results">
	<summary><span><strong>Pretraining results</strong><small>{pretrainingResults.length} checkpoints</small></span></summary>
	<div class="pretraining-heading"><button class="secondary small" disabled={pretrainingLoading} on:click={loadPretraining}>Refresh pretraining results</button></div>
	{#if pretrainingLoading}<p class="empty" role="status">Loading pretraining results…</p>{:else if pretrainingError}<p class="inline-error" role="alert">Could not load pretraining results: {pretrainingError}</p>{:else if !pretrainingResults.length}<p class="empty">No pretraining results have been published yet.</p>{:else}<div class="pretraining-list">{#each pretrainingResults as result}<article><div class="pretraining-result-heading"><strong>{text(result.name || result.artifact_id)}</strong><span class="status">{text(result.status)}</span></div><dl><div><dt>Artifact</dt><dd><code>{text(result.artifact_id)}</code></dd></div><div><dt>Source run</dt><dd><code>{text(result.run_id)}</code></dd></div><div><dt>Dataset</dt><dd>{text(result.dataset_name || referenceLabel(result.dataset_ref))}</dd></div><div><dt>Task / architecture</dt><dd>{text(result.task)} · {text(result.architecture)}</dd></div><div><dt>Method</dt><dd>{text(result.method)}</dd></div><div><dt>Published</dt><dd>{text(result.published_at, 'published_at')}</dd></div></dl><details><summary>Inspect source provenance</summary><pre>{JSON.stringify({ dataset: result.dataset_ref, configuration: result.configuration_ref, artifact: result.artifact_ref, specification_id: result.specification_id, queued_run_id: result.queued_run_id }, null, 2)}</pre></details></article>{/each}</div>{/if}
</details>

{/if}

{#if inspectorOnly && detail}
	<section class="model-inspector" aria-label="Model details">
		<header>
			<div>
				<h1>{detailLoading ? 'Model details' : text(detailArtifact().name ?? detail.name ?? detailArtifact().artifact_id ?? detail.artifact_id)}</h1>
				{#if !detailLoading && !detailError}<p>{[detailArtifact().architecture ?? detail.architecture, detailArtifact().task ?? detail.task].filter(Boolean).join(' · ')}</p>{/if}
			</div>
			<div class="modal-actions">{#if !detailLoading && !detailError && (detailArtifact().artifact_id ?? detail.artifact_id)}{#if !detailLoading && detail.artifact}{#key detailArtifact().artifact_id}<CopyModelDescription {detail} {architecture} />{/key}{/if}<button class="secondary small" disabled={detailLoading || renameBusy} on:click={startRename}>Rename</button><a class="secondary small" href={api.artifactDownloadUrl(String(detailArtifact().artifact_id ?? detail.artifact_id))}>Download archive</a><button class="secondary small" disabled={detailLoading} on:click={openUpgrade}>Update to latest version</button>{#if String(detailArtifact().task ?? detail.task) === 'classification'}<button class="secondary small" on:click={openPosthoc}>Fit post-hoc head</button>{/if}<button class="secondary small" on:click={openInference}>Run inference</button>{/if}</div></header>{#if !detailLoading && !detailError}<nav class="detail-tabs" aria-label="Model detail sections">
	{#each detailTabs as tab}
		{#if sectionHref}
			<a class:active={detailTab === tab} aria-current={detailTab === tab ? 'page' : undefined} href={sectionHref(tab)}>{detailSections[tab].label}</a>
		{:else}
			<button class:active={detailTab === tab} aria-current={detailTab === tab ? 'page' : undefined} on:click={() => selectDetailTab(tab)}>{detailSections[tab].label}</button>
		{/if}
	{/each}
</nav>{/if}
	{#if inferenceOpen}
		<section class="inference-panel">
			<div class="panel-head"><div><h3>Run inference</h3></div><button class="icon-button" aria-label="Close inference form" on:click={() => inferenceOpen = false}>×</button></div>
			{#if inferenceError}<p class="inline-error" role="alert">{inferenceError}</p>{/if}
			{#if inferenceInputsLoading}<p role="status">Loading datasets and pools…</p>
			{:else if !inferenceRun}
				{#if !inferencePoolOptions.length && !inferenceError}<p role="status">No enabled pool accepts batch inference.</p>{/if}
				<div class="inference-form">
					<label><span>Name</span><input bind:value={inferenceName} /></label>
					<label><span>Frozen dataset</span><select bind:value={inferenceDatasetId}><option value="">Choose frozen dataset</option>{#each frozenDatasetOptions as dataset}<option value={String(dataset.dataset_id ?? dataset.id)}>{text(dataset.name ?? dataset.dataset_id ?? dataset.id)}</option>{/each}</select></label>
					<label><span>Inference worker pool</span><select bind:value={inferencePoolId}><option value="">Choose inference pool</option>{#each inferencePoolOptions as pool}<option value={String(pool.pool_id ?? pool.id)}>{text(pool.name ?? pool.pool_id ?? pool.id)}</option>{/each}</select></label>
					<label><span>Execution</span><select bind:value={inferenceParallelGpu}><option value={true}>Parallel GPUs</option><option value={false}>One worker at a time</option></select></label>
					<label><span>Dataset scope</span><select bind:value={inferenceSplit}>
						<option value="all">All records</option>
						{#if inferenceDatasetId === detailArtifact().dataset_id}
							<option value="train">Training split</option><option value="validation">Validation split</option><option value="test">Test split</option>
						{/if}
					</select></label>
				</div>
				<button disabled={inferenceBusy || !inferenceDatasetId || !inferencePoolId || !inferenceName.trim()} on:click={submitInference}>{inferenceBusy ? 'Submitting…' : 'Queue inference'}</button>
			{:else}
				<div class="inference-result">
					<div><span>Status</span><strong class="status {inferenceStatus(inferenceRun)}">{inferenceStatus(inferenceRun)}</strong></div>
					{#if Number(inferenceRun.shard_count) > 0}
						<div><span>Shards complete</span><strong>{String(inferenceRun.completed_shards)} / {String(inferenceRun.shard_count)}</strong></div>
					{/if}
					<div class="modal-actions">
						<button class="secondary small" disabled={inferenceBusy} on:click={refreshInference}>Refresh status</button>
						{#if inferenceRun.status === 'ready'}
							<button disabled={inferenceBusy} on:click={() => startCreatedInference(inferenceId(inferenceRun))}>Start inference</button>
						{/if}
						{#if !['completed', 'published', 'failed', 'cancelled', 'canceled'].includes(inferenceStatus(inferenceRun).toLowerCase())}
							<button class="secondary small" disabled={inferenceBusy} on:click={cancelInference}>Cancel</button>
						{/if}
						{#if inferenceRun.output_ref}
							<a href={inferenceHref(inferenceId(inferenceRun))}>Review results</a>
							<a href={api.inferenceDownloadUrl(inferenceId(inferenceRun))}>Download results</a>
						{:else}<a href={inferenceHref('')}>Inference runs</a>{/if}
					</div>
				</div>
				{#if inferenceRun.job_error ?? inferenceRun.error}<p role="alert">{text(inferenceRun.job_error ?? inferenceRun.error)}</p>{/if}
			{/if}
		</section>
	{/if}
{#if renaming}<form class="rename-form" on:submit|preventDefault={saveRename}><label><span>Model run name</span><input aria-label="Model run name" maxlength="240" bind:value={renameName} disabled={renameBusy} /></label><button type="submit" disabled={renameBusy || !renameName.trim()}>{renameBusy ? 'Saving…' : 'Save name'}</button><button type="button" class="secondary" disabled={renameBusy} on:click={() => { renaming = false; renameError = ''; }}>Cancel</button>{#if renameError}<p class="inline-error" role="alert">{renameError}</p>{/if}</form>{/if}{#if detailLoading}<p class="empty" role="status">Loading model…</p>{:else if detailError}<p class="inline-error" role="alert">{detailError}</p>{:else}<div class="detail-grid" hidden={detailTab !== 'overview' && detailTab !== 'evaluation'}>
				{#if detailArtifact().task !== 'embedding'}<article class="head-results" hidden={detailTab !== 'evaluation' || (reviewSplit != null && reviewSplit !== 'test')}><h3>Classifier metrics</h3>
					{#if !detail.posthoc && posthocRequested()}<p class="dataset-notice" role="status">This run requested a post-hoc head. Use Fit post-hoc head to evaluate one.</p>{/if}
					{#if detail.posthoc && String(neuralDatasetId()) !== String(posthocDatasetIdForDetail())}<p class="dataset-notice">The neural and post-hoc scores use different test datasets.</p>{/if}
					<div class="head-results-grid">
						<section class="head-result" aria-label="Neural classifier metrics">
							<h4>Neural classifier</h4><p>{neuralScoreSplit()} · {text(neuralDatasetId() ?? 'Dataset not recorded')}</p>
							<ClassifierMetrics metrics={neuralTestMetrics()} label={readable} format={text}
								empty="No neural evaluation scores were recorded."
								selected={insight?.kind === 'metric' && insight.head === 'neural' ? insight.key : undefined}
								onselect={(key) => selectInsight('metric', key, 'neural')} />
						</section>
						{#if detail.posthoc}
							{@const baseline = asRecord(asRecord(detail.posthoc).neural_baseline)}
							<section class="head-result" aria-label="Post-hoc classifier metrics">
								<h4>Post-hoc classifier</h4><p>Held-out test · {text(posthocDatasetIdForDetail() ?? 'Dataset not recorded')}</p>
								<ClassifierMetrics metrics={posthocTestMetrics()} label={readable} format={text}
									empty="No post-hoc test scores were retained."
									selected={insight?.kind === 'metric' && insight.head === 'posthoc' ? insight.key : undefined}
									onselect={(key) => selectInsight('metric', key, 'posthoc')} />
							</section>
							{#if baseline.status === 'complete'}
								<section class="head-result" aria-label="Neural baseline on the same test examples">
									<h4>Neural baseline</h4><p>Same test examples and label vocabulary as the post-hoc head</p>
									<ClassifierMetrics metrics={asRecord(baseline.metrics)} label={readable} format={text}
										empty="No neural baseline scores were retained." />
								</section>
							{/if}
						{/if}
					</div>
				</article>{:else if detailTab === 'evaluation'}<p class="empty">This embedding model has no classifier metrics.</p>{/if}
				<article class="training-data" hidden={detailTab !== 'overview'}><h3>Training & data</h3><div class="key-value"><span>{derivedLineage().source_model_artifact_id ? 'Post-hoc dataset' : 'Dataset'}</span><strong>{text(detailValue('training_set') ?? detailArtifact().dataset_id)}</strong></div>{#if derivedLineage().source_model_artifact_id}<div class="key-value"><span>Original neural dataset</span><strong>{text(neuralDatasetId())}</strong></div><div class="key-value"><span>Immediate source model</span><strong>{text(derivedLineage().source_model_artifact_id)}</strong></div>{/if}{#if detailRuntime()}<div class="key-value"><span>Runtime</span><strong>{text(detailRuntime())}</strong></div>{/if}{#if text(detailArtifact().tags ?? detail.tags) !== '—'}<div class="key-value"><span>Tags</span><strong>{text(detailArtifact().tags ?? detail.tags)}</strong></div>{/if}</article>
			</div>
			<article class="module-map" hidden={detailTab !== 'architecture'}><h3>Architecture modules</h3><div class="module-track"><button class:active={insight?.kind === 'model'} on:click={() => selectInsight('model', 'model')}>Model overview</button>{#each modules as module (module.id)}<button class:active={insight?.kind === 'module' && insight.key === module.id} on:click={() => selectInsight('module', String(module.id))}>{text(module.label ?? module.name ?? module.type)}</button>{/each}</div></article>
			{#if detailSources().length}<article class="field-evidence" hidden={detailTab !== 'provenance'}><h3>Catalog field evidence</h3><p>Inferred values use catalog fallbacks.</p><div>{#each detailSources() as [key, source]}<button class:active={insight?.kind === 'field' && insight.key === key} on:click={() => selectInsight('field', key)}><strong>{readable(key)}</strong><small class:inferred={source.status === 'inferred'}>{text(detailValue(key))} · {text(source.status).replaceAll('_', ' ')} from {text(source.source).replaceAll('_', ' ')}</small></button>{/each}</div></article>{/if}
			{#if insight}<article class="insight-panel" bind:this={insightElement} aria-live="polite"><div class="insight-head"><div><h3>{insight.kind === 'model' ? 'Model overview' : insight.kind === 'module' ? text(selectedModule.label ?? insight.key) : readable(insight.key)}</h3></div><button class="secondary small" on:click={() => insight = null}>Close detail</button></div>
				{#if insight.kind === 'model'}<div class="insight-facts">{#each modelFacts() as [label, item]}<div><span>{label}</span><strong>{text(item)}</strong></div>{/each}</div>{#if !modelInspection().parameter_count}<p class="inspect-hint">Detailed parameter counts were not recorded for this artifact.</p>{/if}
				{:else if insight.kind === 'module' && selectedModule.id === 'self_supervised' && ssl}
					<SslResults summary={ssl} artifactId={String(detailArtifact().artifact_id ?? detail.artifact_id ?? '')} embedded />
				{:else if insight.kind === 'module'}<div class="insight-facts">{#each moduleDetails(selectedModule) as [label, item]}<div><span>{readable(label)}</span><strong>{typeof item === 'object' && item !== null ? JSON.stringify(item) : text(item)}</strong></div>{:else}<p>No module-specific values were recorded.</p>{/each}</div>{#if Object.keys(asRecord(selectedModule.config)).length}<details><summary>Full module configuration</summary><pre>{JSON.stringify(selectedModule.config, null, 2)}</pre></details>{/if}
				{:else if insight.kind === 'metric'}
					<p>{fieldContext(insight.key)}</p>
					{#if insight.head === 'posthoc'}
						<p class="inspect-hint"><strong>Post-hoc classifier · held-out test on {text(posthocDatasetIdForDetail())}:</strong> {text(posthocTestMetrics()[insight.key])}</p>
						{#if posthocValidationMetrics()[insight.key] !== undefined}<p class="inspect-hint"><strong>Post-hoc validation:</strong> {text(posthocValidationMetrics()[insight.key])}</p>{/if}
						<p class="inspect-hint">This head was fitted after neural training. It has validation and test scores, but no epoch training series.</p>
						{#if posthocCandidates().length}<details open><summary>Classifier tuning on validation data</summary><div class="insight-facts">{#each posthocCandidates() as candidate}<div><span>{JSON.stringify(asRecord(candidate).parameters ?? { C: asRecord(candidate).C })}</span><strong>Macro F1 {text(asRecord(candidate).validation_macro_f1)}</strong></div>{/each}</div></details>{/if}
					{:else}
						<p class="inspect-hint"><strong>Neural classifier · {neuralScoreSplit()} on {text(neuralDatasetId())}:</strong> {text(neuralTestMetrics()[insight.key])}</p>
						{#if latestNeuralValidation(matchingChart(insight.key) ?? insight.key) !== undefined}<p class="inspect-hint"><strong>Last neural validation epoch:</strong> {text(latestNeuralValidation(matchingChart(insight.key) ?? insight.key))}</p>{/if}
						{#if matchingChart(insight.key)}<div class="insight-chart"><PairedMetricPlot points={history} metric={matchingChart(insight.key) ?? ''} title={`Neural ${readable(insight.key)}`} mode="epoch" /></div><p class="inspect-hint">Neural training and validation values are plotted by epoch. The evaluation score above uses the indicated split.</p>{:else}<p class="inspect-hint">No neural epoch series was recorded for this metric.</p>{/if}
					{/if}
				{:else}<p>{fieldContext(insight.key)}</p><p class="inspect-hint">Value: <strong>{text(detailValue(insight.key))}</strong> · {text(fieldSource(detailFacts(), insight.key).status)} from {text(fieldSource(detailFacts(), insight.key).source)}.</p>{/if}</article>{/if}
			{#if detailTab === 'history'}
			{#if detailArtifact().task !== 'embedding'}<article class="training-charts"><div><h3>Neural classifier training history</h3><p class="inspect-hint">{detail.history_provenance ? `These epoch metrics belong to the original neural model ${text(detail.neural_artifact_id ?? derivedLineage().source_model_artifact_id)} on dataset ${text(neuralDatasetId())}. The post-hoc head was fitted separately.` : 'The same epoch metrics used by the live dashboard, preserved in this artifact.'}</p></div>{#if historyLoading}<p class="empty">Loading recorded epoch metrics…</p>{:else if historyError}<p class="empty">{historyError}</p>{:else if chartKeys().length}<label class="history-metric-picker"><span>Plot a metric</span><select bind:value={selectedHistoryMetric}><option value="">Choose any recorded metric</option>{#each chartKeys() as key}<option value={key}>{readable(key)}</option>{/each}</select></label>{#if selectedHistoryMetric}<div class="training-chart"><h4>{readable(selectedHistoryMetric)}</h4><PairedMetricPlot points={history} metric={selectedHistoryMetric} title={readable(selectedHistoryMetric)} mode="epoch" /></div>{/if}<div class="training-chart-grid">{#each ['loss', 'accuracy', 'macro_f1'].filter((key) => chartKeys().includes(key)) as key}<div class="training-chart"><h4>{readable(key)}</h4><PairedMetricPlot points={history} metric={key} title={readable(key)} mode="epoch" /></div>{/each}</div>{#if chartKeys().some((key) => !['loss', 'accuracy', 'macro_f1'].includes(key))}<details><summary>Additional training metrics</summary><div class="training-chart-grid">{#each chartKeys().filter((key) => !['loss', 'accuracy', 'macro_f1'].includes(key)) as key}<div class="training-chart"><h4>{readable(key)}</h4><PairedMetricPlot points={history} metric={key} title={readable(key)} mode="epoch" /></div>{/each}</div></details>{/if}{:else}<p class="empty">No epoch history was recorded for this artifact.</p>{/if}</article>{:else if ssl}<p class="empty">Open Representation pretraining in Architecture to inspect the saved learning curves.</p>{:else}<p class="empty">No epoch history was recorded for this artifact.</p>{/if}
			{/if}

			{#if detailTab === 'evaluation' && (detailArtifact().task ?? detail.task) === 'classification'}
				{#key reviewSplit}
					<ClassificationReview artifactId={String(detailArtifact().artifact_id ?? detail.artifact_id)} requestedSplit={reviewSplit} {splitHref} />
				{/key}
			{/if}

			{#if detailTab === 'evaluation' && (!reviewSplit || reviewSplit === 'test') && detail.posthoc}<article class="insight-panel"><h3>Post-hoc classifier</h3><div class="insight-facts"><div><span>Estimator</span><strong>{text(asRecord(detail.posthoc).estimator)}</strong></div><div><span>Representation</span><strong>{text(asRecord(detail.posthoc).representation)}</strong></div><div><span>Scaling</span><strong>{text(asRecord(detail.posthoc).scaling)}</strong></div><div><span>PCA output</span><strong>{asRecord(detail.posthoc).pca_enabled ? `${text(asRecord(detail.posthoc).pca_components)} dimensions` : 'Disabled'}</strong></div><div><span>Calibration</span><strong>{text(asRecord(detail.posthoc).calibration_method ?? asRecord(detail.posthoc).calibration)}</strong></div>{#each Object.entries(asRecord(asRecord(detail.posthoc).selected_parameters)) as [key, item]}<div><span>{readable(key)}</span><strong>{text(item)}</strong></div>{/each}{#each Object.entries(asRecord(asRecord(detail.posthoc).validation_metrics)) as [key, item]}<div><span>Validation {readable(key)}</span><strong>{text(item)}</strong></div>{/each}{#each Object.entries(asRecord(asRecord(detail.posthoc).metrics)) as [key, item]}<div><span>Test {readable(key)}</span><strong>{text(item)}</strong></div>{/each}</div></article>{/if}
			<details hidden={detailTab !== 'provenance'}><summary>Complete sealed metadata</summary><pre>{JSON.stringify(detail, null, 2)}</pre></details>{/if}
		{#if upgradeOpen}<section class="inference-panel"><div class="panel-head"><div><h3>Update to latest version</h3><p>Updates this artifact in place, retains its ID, and advances its revision. The prior revision remains recoverable.</p></div><button class="icon-button" aria-label="Close artifact upgrade" on:click={() => upgradeOpen = false}>×</button></div>{#if upgradeError}<p class="inline-error" role="alert">{upgradeError}</p>{/if}{#if upgradeLoading}<p class="inspect-hint" role="status">Loading upgrade requirements and eligible worker pools…</p>{:else if upgradeInfo}{#if !upgradeJob}<p class="inspect-hint">Current artifact {text(upgradeInfo.artifact_id)} · Builder {text(upgradeInfo.current_builder_version)} → {text(upgradeInfo.latest_builder_version)} · artifact revision {text(upgradeInfo.artifact_revision)}.</p>{#if Array.isArray(upgradeInfo.missing_capabilities) && upgradeInfo.missing_capabilities.length}<p class="dataset-notice">This update adds: {text(upgradeInfo.missing_capabilities)}.</p>{/if}{#if !upgradeTrainPools.length}<p class="dataset-notice" role="status">No train-enabled worker pool is available for this update.</p>{/if}{#if Boolean(upgradeInfo.pca_requires_dataset) && !upgradeSourceDataset}<p class="dataset-notice" role="status">The original frozen dataset is not registered, so this PCA update cannot be queued.</p>{/if}<div class="inference-form"><label><span>Model name</span><input bind:value={upgradeName} /></label><label><span>Training worker pool</span><select bind:value={upgradePoolId}><option value="">Choose a pool</option>{#each upgradeTrainPools as pool}<option value={String(pool.pool_id ?? pool.id)}>{text(pool.name ?? pool.pool_id ?? pool.id)}</option>{/each}</select></label>{#if Boolean(upgradeInfo.pca_requires_dataset)}<label><span>Original frozen dataset</span><select bind:value={upgradeDatasetId} disabled={!upgradeSourceDataset}><option value="">Original frozen dataset unavailable</option>{#if upgradeSourceDataset}<option value={String(upgradeSourceDataset.dataset_id ?? upgradeSourceDataset.id)}>{text(upgradeSourceDataset.name ?? upgradeSourceDataset.dataset_id ?? upgradeSourceDataset.id)}</option>{/if}</select></label>{/if}<label><span>Batch size</span><input type="number" min="1" step="1" bind:value={upgradeBatchSize} /></label></div><button disabled={upgradeBusy || !Boolean(upgradeInfo.upgrade_available) || !upgradePoolId || !upgradeTrainPools.length || (Boolean(upgradeInfo.pca_requires_dataset) && (!upgradeDatasetId || !upgradeSourceDataset))} on:click={submitUpgrade}>{upgradeBusy ? 'Queueing…' : upgradeInfo.upgrade_available ? 'Queue update' : 'Already up to date'}</button>{:else}<div class="inference-result"><div><span>Status</span><strong class="status {upgradeStatus(upgradeJob)}">{upgradeStatus(upgradeJob)}</strong></div><div><span>Upgrade job</span><strong>{upgradeJobId(upgradeJob)}</strong></div>{#if upgradeJob.output_artifact_id}<div><span>Updated artifact</span><strong>{text(upgradeJob.output_artifact_id)}</strong></div>{/if}<div class="modal-actions"><button class="secondary small" disabled={upgradeBusy} on:click={refreshUpgrade}>Refresh</button>{#if upgradeJob.output_artifact_id}<a class="details-link" href={modelPath(String(upgradeJob.output_artifact_id))}>Inspect updated model</a>{/if}</div></div>{#if upgradeJob.error}<p class="inline-error" role="alert">{text(upgradeJob.error)}</p>{/if}{/if}{/if}</section>{/if}
		{#if posthocOpen}<section class="inference-panel"><div class="panel-head"><div><h3>Fit a head to this model</h3><p>Reuse the sealed neural model. Every estimator produces class probabilities and its own held-out metrics. Linear SVM probabilities use sigmoid calibration.</p></div><button class="icon-button" aria-label="Close post-hoc form" on:click={() => posthocOpen = false}>×</button></div>{#if posthocError}<p class="inline-error" role="alert">{posthocError}</p>{/if}{#if posthocInputsLoading}<p class="inspect-hint" role="status">Loading frozen datasets and training pools…</p>{:else if !posthocDatasetOptions.length || !posthocPoolOptions.length}<p class="inspect-hint" role="status">{!posthocDatasetOptions.length ? "No frozen classification datasets are registered." : "No training worker pool is available."}</p>{/if}{#if !posthocRun}<div class="inference-form"><label><span>New model name</span><input bind:value={posthocName} /></label><label><span>Frozen classification dataset</span><select bind:value={posthocDatasetId}><option value="">Choose a dataset</option>{#each posthocDatasetOptions as dataset}<option value={String(dataset.dataset_id ?? dataset.id)}>{text(dataset.name ?? dataset.dataset_id ?? dataset.id)}</option>{/each}</select></label><label><span>Training worker pool</span><select bind:value={posthocPoolId}><option value="">Choose a pool</option>{#each posthocPoolOptions as pool}<option value={String(pool.pool_id ?? pool.id)}>{text(pool.name ?? pool.pool_id ?? pool.id)}</option>{/each}</select></label><label><span>Split strategy</span><select bind:value={posthocSplitStrategy}><option value="auto">Auto: respect source partitions</option><option value="class_stratified">Class stratified</option><option value="source_partitions">Source partitions only</option></select></label><label><span>Validation %</span><input type="number" min="1" max="98" bind:value={posthocValidationPercent} /></label><label><span>Test %</span><input type="number" min="1" max="98" bind:value={posthocTestPercent} /></label></div><PosthocControls compact settings={posthocSettings} on:change={(event) => posthocSettings = event.detail.settings} /><button disabled={posthocBusy || posthocInputsLoading || !posthocDatasetOptions.length || !posthocPoolOptions.length} on:click={submitPosthoc}>{posthocBusy ? 'Submitting…' : 'Fit post-hoc head'}</button>{:else}<div class="inference-result"><div><span>Status</span><strong class="status {String(posthocRun.job_status ?? posthocRun.status)}">{text(posthocRun.job_status ?? posthocRun.status)}</strong></div><div><span>Run</span><strong>{text(posthocRun.posthoc_run_id)}</strong></div>{#if posthocRun.output_artifact_id}<div><span>New model</span><strong>{text(posthocRun.output_artifact_id)}</strong></div>{/if}<div class="modal-actions"><button class="secondary small" disabled={posthocBusy} on:click={refreshPosthoc}>Refresh</button>{#if posthocRun.output_artifact_id && posthocRun.status === 'indexed'}<a class="details-link" href={modelPath(String(posthocRun.output_artifact_id))}>Inspect new model</a>{/if}{#if !['indexed', 'completed', 'failed', 'cancelled'].includes(String(posthocRun.status))}<button class="secondary small" disabled={posthocBusy} on:click={cancelPosthoc}>Cancel</button>{/if}</div></div>
		{#if posthocRun.job_error ?? posthocRun.error}<p class="inline-error" role="alert">{text(posthocRun.job_error ?? posthocRun.error)}</p>{/if}
		<section class="posthoc-progress" aria-label="Post-hoc fitting progress">
			<strong>Fit activity</strong>
			<p role="status">{text(latestPosthocEvent?.message, 'Waiting for a worker to start the fit.')}</p>
			{#if Number.isFinite(posthocProgressFraction)}<progress max="100" value={Math.max(0, Math.min(100, posthocProgressFraction * 100))} aria-label="Post-hoc classifier fitting progress"></progress>{/if}
			{#if posthocEvents.length}<ol>{#each [...posthocEvents].reverse().filter((event) => String(event.event_type ?? '').startsWith('worker.posthoc_')).slice(0, 6) as event}<li><span>{text(event.message)}</span><small>{text(event.timestamp ? new Date(String(event.timestamp)).toLocaleTimeString() : '')}</small></li>{/each}</ol>{/if}
		</section>{/if}{#if posthocCompareRuns.length}<section class="posthoc-progress"><strong>Classifier comparison</strong>{#if posthocCompareError}<p class="inline-error" role="alert">{posthocCompareError}</p>{/if}<ol>{#each posthocCompareRuns as run}<li><span>{text(asRecord(run.posthoc).estimator ?? run.name ?? run.posthoc_run_id)} · {text(run.status)}</span>{#if run.output_artifact_id}<a class="details-link" href={modelPath(String(run.output_artifact_id))}>Inspect</a>{/if}</li>{/each}</ol><div class="modal-actions"><button class="secondary small" disabled={posthocBusy} on:click={refreshComparePosthoc}>Refresh all</button>{#if posthocCompareRuns.some((run) => !['indexed', 'completed', 'failed', 'cancelled'].includes(String(run.status)))}<button class="secondary small" disabled={posthocBusy} on:click={cancelComparePosthoc}>Cancel active</button>{/if}{#if compareArtifactIds().length > 1}<button class="secondary small" on:click={() => oncompare(compareArtifactIds())}>Compare results</button>{/if}</div></section>{/if}</section>{/if}
	{#if detailTab === 'inference' && !detailLoading && !detailError && detail}
		<InferenceResults artifactId={String(detailArtifact().artifact_id)} runId={inferenceResultId}
			resultHref={inferenceHref} refreshKey={inferenceRefresh} />
	{/if}
</section>{/if}

{#if posthocOpen && !posthocRun && !posthocCompareRuns.length}<div class="posthoc-compare-action"><button class="secondary" disabled={posthocBusy || posthocInputsLoading || !posthocDatasetOptions.length || !posthocPoolOptions.length} on:click={comparePosthoc}>{posthocBusy ? 'Submitting comparison…' : 'Compare all four classifiers'}</button><small>Queues four heads with the same dataset, split strategy, seed, scaling, PCA, and calibration settings.</small></div>{/if}



<style>
	.pretraining-catalog{margin:1rem 0;padding:1.1rem;background:white;border:1px solid var(--line);border-radius:10px}.pretraining-catalog>summary{display:flex;justify-content:space-between;cursor:pointer;color:#1d464c}.pretraining-catalog>summary span{display:grid;gap:.15rem}.pretraining-catalog>summary small{color:var(--muted);font-size:.72rem;font-weight:400}.pretraining-heading,.pretraining-result-heading{display:flex;justify-content:space-between;align-items:start;gap:1rem}.pretraining-list{display:grid;gap:.6rem}.pretraining-list article{padding:.8rem;border:1px solid var(--line);border-radius:8px;background:#f9fbfa;min-width:0}.pretraining-result-heading strong,.pretraining-list dd{overflow-wrap:anywhere}.pretraining-list dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:.6rem;margin:.8rem 0}.pretraining-list dt{color:var(--muted);font-size:.68rem;font-weight:700;text-transform:uppercase}.pretraining-list dd{margin:.2rem 0 0;font-size:.75rem}.pretraining-list summary{cursor:pointer;font-size:.75rem;font-weight:700}.pretraining-list pre{max-height:220px;overflow:auto;padding:.7rem;background:#102a35;color:#dceced;border-radius:7px;font-size:.7rem}
	.catalog-pagination{display:flex;justify-content:flex-end;align-items:center;gap:.5rem;margin:.75rem 0;color:var(--muted);font-size:.75rem}.catalog-pagination span{margin-right:auto}
	.detail-tabs{display:flex;flex-wrap:wrap;gap:.35rem;margin:1rem 0;border-bottom:1px solid var(--line);padding-bottom:.65rem}.detail-tabs button{padding:.38rem .6rem;color:var(--muted);background:transparent;border:1px solid transparent;font-size:.72rem}.detail-tabs button:hover,.detail-tabs button.active{color:var(--teal-dark);background:var(--teal-soft);border-color:#9bcec5}
	.model-inspector [hidden]{display:none}

	.rename-form{display:flex;flex-wrap:wrap;align-items:end;gap:.5rem;margin:.8rem 0;padding:.8rem;border:1px solid var(--line);border-radius:8px;background:#f9fbfa}.rename-form label{display:grid;gap:.25rem;flex:1;min-width:180px}.rename-form label span{font-size:.72rem;font-weight:700}.rename-form .inline-error{flex-basis:100%;margin:0}
	.posthoc-progress{margin-top:.9rem;padding:.85rem 1rem;border:1px solid var(--line);border-radius:8px;background:#fff}.posthoc-progress>strong{font-size:.8rem}.posthoc-progress p{margin:.4rem 0;color:var(--ink)}.posthoc-progress progress{display:block;width:100%;height:.5rem;accent-color:var(--teal)}.posthoc-progress ol{margin:.65rem 0 0;padding-left:1.25rem;display:grid;gap:.3rem}.posthoc-progress li{font-size:.72rem;color:var(--muted)}.posthoc-progress li small{margin-left:.5rem;color:var(--muted)}
	.posthoc-compare-action{display:flex;flex-wrap:wrap;align-items:center;gap:.6rem;margin:1rem 0}.posthoc-compare-action small{color:var(--muted);font-size:.7rem}
	.inference-panel{margin-top:1rem;padding:1rem;border:1px solid #bdebdc;border-radius:9px;background:#f4fbf8}.inference-panel .panel-head{display:flex;justify-content:space-between;gap:1rem}.inference-panel h3{margin:.1rem 0}.inference-panel p{margin:.25rem 0;color:var(--muted);font-size:.8rem}.inference-form{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.7rem;margin:.8rem 0}.inference-form label{display:grid;gap:.25rem}.inference-form span,.inference-result span{font-size:.67rem;color:var(--muted);font-weight:700;text-transform:uppercase}.inference-result{display:flex;flex-wrap:wrap;align-items:end;gap:1rem;margin-top:.8rem}.inference-result>div{display:grid;gap:.2rem}.inference-result .modal-actions{display:flex;align-items:center;margin-left:auto}.inference-result a{text-decoration:none}@media(max-width:650px){.inference-form{grid-template-columns:1fr}.inference-result .modal-actions{margin-left:0}}
	.runs-toolbar,.selection-bar{display:flex;flex-wrap:wrap;align-items:end;gap:.65rem;margin-bottom:.75rem;padding:1rem;background:#fff;border:1px solid var(--line);border-radius:10px}.runs-toolbar label,.selection-bar label{gap:.25rem;min-width:130px}.runs-toolbar label span,.selection-bar label span{font-size:.67rem;color:var(--muted);font-weight:700;text-transform:uppercase}.runs-toolbar .search{flex:1;min-width:min(220px,100%)}.advanced-filters{background:var(--surface-soft)}.column-picker{position:relative}.column-menu{position:absolute;z-index:4;right:0;top:calc(100% + .4rem);display:grid;gap:.35rem;min-width:220px;max-height:300px;overflow:auto;padding:.7rem;background:white;border:1px solid var(--line);border-radius:8px;box-shadow:var(--shadow)}.column-menu label{display:flex;align-items:center;gap:.45rem;font-size:.78rem;font-weight:500}.column-menu input{width:auto;min-height:0}.filter-chips{display:flex;flex-wrap:wrap;gap:.4rem;margin-bottom:.75rem}.filter-chip{padding:.35rem .55rem;color:#17675d;background:var(--teal-soft);font-size:.7rem}.catalog-note{margin:-.25rem 0 .75rem;padding:.55rem .7rem;color:#17675d;background:#edfdf8;border:1px solid #bdebdc;border-radius:7px;font-size:.75rem}.selection-bar{position:sticky;top:.5rem;z-index:3;align-items:center}.selection-bar label{flex:1;min-width:180px}.selection-bar input{min-height:2.15rem}.runs-table-wrap{overflow:auto;background:white;border:1px solid var(--line);border-radius:10px;box-shadow:var(--shadow)}.runs-table-wrap table{min-width:850px}.sort-button{padding:0;color:inherit;background:transparent;font-size:inherit;letter-spacing:inherit;text-transform:inherit}.sort-button:hover{color:var(--teal);background:transparent}.runs-table-wrap tr.selected{background:#edf8f5}.model-inspector header,.modal-actions{display:flex;align-items:flex-start;justify-content:space-between;gap:1rem}.modal-actions{align-items:center}.modal-actions a{text-decoration:none}.detail-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.8rem;margin:1rem 0}.detail-grid article,.module-map,.field-evidence{padding:1rem;border:1px solid var(--line);border-radius:9px;background:#f9fbfa}.key-value{display:flex;justify-content:space-between;gap:1rem;padding:.42rem 0;border-bottom:1px solid #e4ebe9;font-size:.78rem}.key-value span{color:var(--muted)}.module-track{display:flex;flex-wrap:wrap;align-items:center;gap:.45rem}.field-evidence{margin-top:.8rem}.field-evidence h3{margin:0 0 .25rem}.field-evidence p{margin:.25rem 0 .7rem;color:var(--muted);font-size:.74rem}.field-evidence>div{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:.45rem}.field-evidence strong{font-size:.68rem}.field-evidence small{color:#17675d;font-size:.65rem}.field-evidence small.inferred{color:#9a5a12}.model-inspector details{margin-top:1rem}.model-inspector pre{max-height:260px;overflow:auto;padding:.75rem;background:#102a35;color:#dceced;border-radius:7px;font-size:.7rem}@media(max-width:650px){.detail-grid{grid-template-columns:1fr}.runs-toolbar{align-items:stretch}.runs-toolbar>*{width:100%}}
	.history-metric-picker{display:flex;align-items:center;gap:.7rem;margin:.6rem 0 1rem;font-size:.76rem;font-weight:700}.history-metric-picker select{max-width:310px}
	.head-results{grid-column:1/-1}.training-data{grid-column:1/-1;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));column-gap:1rem}.training-data h3{grid-column:1/-1}
	.field-evidence>div{align-content:start}
	.inspect-hint{margin:.3rem 0 .7rem;color:var(--muted);font-size:.75rem;line-height:1.45}
	.module-track button{padding:.4rem .65rem;color:#17675d;background:#e7f5f1;border:1px solid transparent;border-radius:99px;font-size:.72rem;font-weight:700}
	.module-track button:hover,.module-track button.active{background:#d2eee4;border-color:#76bba8}
	.field-evidence>div>button{display:grid;gap:.12rem;padding:.5rem;text-align:left;background:#fff;color:var(--ink);border:1px solid #e4ebe9;border-radius:6px}
	.field-evidence>div>button:hover,.field-evidence>div>button.active{background:#edf8f5;border-color:#76bba8}
	.metric-head-label{display:inline-block;padding:.2rem .45rem;border-radius:99px;background:#e9f1fc;color:#295b85;font-size:.68rem;font-weight:700;white-space:nowrap}.metric-head-label.posthoc{background:#e6f6ee;color:#1f7657}
	.head-results-grid { display: grid; gap: .75rem; }
	.head-result { min-width: 0; padding-block: .35rem; }
	.head-result + .head-result { border-top: 1px solid var(--line); padding-top: .65rem; }
	.head-result h4 { margin: 0; color: var(--ink); font-size: .85rem; }
	.head-result p { margin: .14rem 0 .55rem; font-size: .72rem; color: var(--muted); overflow-wrap: anywhere; }
	.dataset-notice { margin: .25rem 0 .5rem; font-size: .75rem; color: var(--muted); }
	@media(max-width:650px){.training-data{grid-template-columns:1fr}}
	.insight-panel,.training-charts{margin-top:.8rem;padding:1rem;border:1px solid var(--line);border-radius:9px;background:#f9fbfa}
	.insight-head{display:flex;justify-content:space-between;align-items:start;gap:1rem}
	.insight-head h3,.training-charts h3{margin:.1rem 0 .35rem}
	.insight-panel>p{font-size:.78rem;line-height:1.5}
	.insight-facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:.5rem;margin:.75rem 0}
	.insight-facts>div{display:grid;gap:.2rem;padding:.65rem;background:white;border:1px solid #e4ebe9;border-radius:7px;min-width:0}
	.insight-facts span{font-size:.67rem;font-weight:700;color:var(--muted);text-transform:uppercase}
	.insight-facts strong{overflow-wrap:anywhere;font-size:.82rem}
	.insight-chart{max-width:680px;margin:.8rem auto}
	.training-chart-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.7rem;margin-top:.8rem}
	.training-chart{min-width:0;padding:.8rem;background:white;border:1px solid #e4ebe9;border-radius:8px}
	.training-chart h4{margin:0 0 .4rem;font-size:.8rem}
	@media(max-width:650px){.training-chart-grid{grid-template-columns:1fr}.insight-head{flex-wrap:wrap}}

	.runs-toolbar, .selection-bar { padding: 0; }
	.runs-toolbar, .selection-bar, .runs-table-wrap, .pretraining-catalog {
		background: transparent; border: 0; border-radius: 0; box-shadow: none;
	}
	.runs-table-wrap { border-block: 1px solid var(--line); }
	.runs-table-wrap th, .runs-table-wrap td { padding-block: .32rem; }
	.advanced-filters, .pretraining-catalog { padding: .7rem 0; border-top: 1px solid var(--line); }
	.pretraining-list article { padding-inline: 0; background: transparent; border: 0; border-bottom: 1px solid var(--line); border-radius: 0; }
	.pretraining-heading { padding-block: .65rem; }
	.catalog-score small { display: block; margin: 0; color: var(--muted); font-size: .68rem; }
	.details-link { color: var(--teal-dark); font-weight: 650; }
	.model-inspector > header { flex-wrap: wrap; }
	.model-inspector h1 { margin: 0; font-size: clamp(1.4rem, 3vw, 2rem); overflow-wrap: anywhere; }
	.model-inspector > header p { margin: .25rem 0 0; color: var(--muted); }
	.model-inspector > header .modal-actions { flex-wrap: wrap; justify-content: start; gap: .35rem; }
	.detail-tabs { gap: 1rem; padding: 0; margin: 1rem 0; }
	.detail-tabs :is(button, a) { color: var(--muted); text-decoration: none; font-weight: 650; padding: .45rem 0; border: 0; border-bottom: 2px solid transparent; border-radius: 0; font-size: .84rem; }
	.detail-tabs :is(button, a):is(.active, :hover) { color: var(--teal-dark); background: transparent; border-bottom-color: currentColor; }
	.detail-grid article, .module-map, .field-evidence, .insight-panel, .training-charts,
	.training-chart, .rename-form, .inference-panel, .posthoc-progress {
		padding-inline: 0; background: transparent; border: 0; border-radius: 0;
	}
	.detail-grid article.head-results { padding-block: .15rem; }
	.model-inspector h3 { margin: 0 0 .45rem; }
	.insight-panel, .inference-panel, .posthoc-progress { border-top: 1px solid var(--line); }
	.key-value strong { overflow-wrap: anywhere; text-align: right; }
	.insight-facts, .field-evidence > div { grid-template-columns: minmax(0, 1fr); gap: 0; }
	.insight-facts > div, .field-evidence > div > button {
		grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); align-items: baseline; gap: 1rem;
		padding: .4rem 0; background: transparent; border: 0; border-bottom: 1px solid var(--line); border-radius: 0;
	}
	.insight-facts span { font-size: .78rem; font-weight: 500; text-transform: none; }
	.insight-facts strong, .field-evidence small { text-align: right; }
	.module-track button { background: transparent; border-radius: 4px; }
	.module-track button:hover, .module-track button.active { background: var(--teal-soft); }

	.catalog-panes { display: grid; grid-template-columns: minmax(0, 1fr); }
	.catalog-results { min-width: 0; }
	.runs-table-wrap { max-height: clamp(13rem, 44vh, 38rem); }
	.runs-table-wrap th { position: sticky; top: 0; z-index: 1; background: var(--surface-soft); }
	.runs-table-wrap tbody tr.focused { background: var(--teal-soft); }
	.runs-table-wrap tbody tr.focused td:first-child { box-shadow: inset 2px 0 var(--teal); }
	.preview-link {
		padding: 0; background: transparent; border: 0; border-radius: 0;
		color: var(--ink); font: inherit; font-weight: 650; text-align: left;
	}
	.preview-link:hover { color: var(--teal-dark); background: transparent; text-decoration: underline; transform: none; }
	.catalog-preview { padding-block: .8rem .35rem; border-top: 1px solid var(--line); }
	.catalog-preview header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: .4rem 1rem; }
	.catalog-preview h2 { margin: 0; font-size: 1rem; overflow-wrap: anywhere; }
	.catalog-preview dl { display: flex; flex-wrap: wrap; gap: .55rem 1.5rem; margin: .6rem 0 0; }
	.catalog-preview dt { color: var(--muted); font-size: .74rem; }
	.catalog-preview dd { margin: .15rem 0 0; font-size: .86rem; overflow-wrap: anywhere; }
</style>
