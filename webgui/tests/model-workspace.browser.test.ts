// @vitest-environment jsdom

import { afterEach, expect, it, vi } from 'vitest';
import { mount, tick, unmount } from 'svelte';

const apiMock = vi.hoisted(() => ({
	modelDefinitions: vi.fn(),
	modelDefinitionTemplates: vi.fn(),
	modelDefinition: vi.fn(),
	configurationSchema: vi.fn(),
	datasets: vi.fn(),
	workerPools: vi.fn(),
	createInferenceRun: vi.fn(),
	startInferenceRun: vi.fn(),
	inferenceRuns: vi.fn(),
	inferenceRun: vi.fn(),
	inferenceReview: vi.fn(),
	inferenceReviewRois: vi.fn(),
	inferenceReviewImage: vi.fn(),
	inferenceDownloadUrl: vi.fn(),
	updateModelDefinition: vi.fn(),
	pretrainingInitializations: vi.fn(),
	artifactHistory: vi.fn(),
	artifactDownloadUrl: vi.fn(),
	artifactEvidence: vi.fn(),
	classificationReview: vi.fn(),
	classificationReviewDownloadUrl: vi.fn()
}));
const catalogMock = vi.hoisted(() => ({
	artifactCatalogQuery: vi.fn(),
	artifactFilterSchema: vi.fn(),
	artifactDetail: vi.fn(),
	artifactArchitectureView: vi.fn(),
	comparisonGroups: vi.fn(),
	comparisonGroup: vi.fn(),
	createComparisonGroup: vi.fn()
}));

vi.mock('$lib/api', () => ({ api: apiMock }));
vi.mock('$lib/models/catalog-client', () => ({ modelCatalogClient: catalogMock }));

import ClassificationReview from '$lib/models/ClassificationReview.svelte';
import InferenceResults from '$lib/models/InferenceResults.svelte';
import { modelDetailPath } from '$lib/models/model-detail-paths';
import ModelConstructionView from '$lib/ModelConstructionView.svelte';
import ModelRunsView from '$lib/models/ModelRunsView.svelte';
import ModelComparisonView from '$lib/models/ModelComparisonView.svelte';

const mounted: Array<ReturnType<typeof mount>> = [];

Object.defineProperty(HTMLDialogElement.prototype, 'showModal', {
	configurable: true,
	value(this: HTMLDialogElement) { this.open = true; }
});
Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', {
	configurable: true,
	value() {}
});

afterEach(async () => {
	for (const component of mounted.splice(0)) await unmount(component);
	document.body.replaceChildren();
	vi.unstubAllGlobals();
});

function click(root: ParentNode, title: string) {
	const button = [...root.querySelectorAll('button')].find((item) => item.textContent?.trim() === title);
	expect(button, title).toBeDefined();
	button!.click();
}

it('shows and edits ROI metadata in the draft without saving', async () => {
	const config = { run: { task: 'classification' }, metadata: { fields: [] } };
	const definition = { definition_id: 'model-1', name: 'ROI classifier', revision: 1, config };
	apiMock.modelDefinitions.mockResolvedValue({ definitions: [definition] });
	apiMock.modelDefinitionTemplates.mockResolvedValue({ templates: [] });
	apiMock.modelDefinition.mockResolvedValue(definition);
	apiMock.configurationSchema.mockResolvedValue({ fields: [], defaults: {} });
	apiMock.datasets.mockResolvedValue({ datasets: [] });
	mounted.push(mount(ModelConstructionView, {
		target: document.body,
		props: { onnotice: vi.fn(), onfailure: vi.fn(), ontrain: vi.fn() }
	}));

	await vi.waitFor(() => expect(document.querySelector('.definition-name')).toBeTruthy());
	document.querySelector<HTMLButtonElement>('.definition-name')!.click();
	await vi.waitFor(() => expect(document.querySelector('.ordered-editor')).toBeTruthy());
	const editor = document.querySelector('.ordered-editor')!;
	const names = () => [...editor.querySelectorAll<HTMLInputElement>('input[aria-label="Metadata field name"]')].map((input) => input.value);

	click(editor, 'Add ROI area + aspect ratio');
	await tick();
	expect(names()).toEqual(['roi_area', 'roi_aspect_ratio']);
	expect(document.querySelector('.construction-footer strong')?.textContent).toBe('Unsaved changes');

	click(editor, 'Add ROI area + aspect ratio');
	await tick();
	expect(names()).toEqual(['roi_area', 'roi_aspect_ratio']);
	editor.querySelector<HTMLButtonElement>('button[aria-label="Remove field"]')!.click();
	await tick();
	expect(names()).toEqual(['roi_aspect_ratio']);
	expect(apiMock.updateModelDefinition).not.toHaveBeenCalled();
});

it('switches model detail sections and replaces settings when changing architecture modules', async () => {
	const artifact = { artifact_id: 'artifact-1', name: 'Trained ROI classifier', task: 'classification' };
	apiMock.artifactDownloadUrl.mockReturnValue('/download');
	apiMock.pretrainingInitializations.mockResolvedValue({ initializations: [] });
	apiMock.artifactHistory.mockResolvedValue({ rows: [{ epoch: 1, loss: 0.8, val_loss: 0.9 }] });
	apiMock.datasets.mockResolvedValue({ datasets: [] });
	catalogMock.artifactCatalogQuery.mockResolvedValue({ artifacts: [artifact] });
	catalogMock.artifactFilterSchema.mockResolvedValue({ fields: [] });
	catalogMock.artifactDetail.mockResolvedValue({ artifact, config: { paths: { dataset_path: '/private/data.sqlite' } }, neural_evaluation: { accuracy: 0.75 }, self_supervised: { enabled: true, method: 'byol', planned_epochs: 4, completed_epochs: 4, history_available: false } });
	catalogMock.artifactArchitectureView.mockResolvedValue({ architecture: { modules: [
		{ id: 'input', label: 'Input geometry', config: { resize_policy: 'aspect-padding' } },
		{ id: 'encoder', label: 'Convolutional encoder', config: { filter_count: 32 } }
	] } });
	vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} });
	mounted.push(mount(ModelRunsView, { target: document.body, props: { inspectorOnly: true, focusArtifactId: artifact.artifact_id } }));
	await vi.waitFor(() => expect(document.querySelector('.training-data')).toBeTruthy());
	const inspector = document.querySelector<HTMLElement>('.model-inspector')!;
	const sections = inspector.querySelector('.detail-tabs')!;
	expect(inspector.querySelector<HTMLElement>('.training-data')?.hidden).toBe(false);
	expect(inspector.querySelector<HTMLElement>('.module-map')?.hidden).toBe(true);
	expect(document.querySelector('dialog')).toBeNull();
	expect(inspector.querySelector('.ssl-results')).toBeNull();

	const writeText = vi.fn().mockResolvedValue(undefined);
	Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
	try {
		click(inspector, 'Copy model JSON');
		await vi.waitFor(() => expect(inspector.querySelector('[role="status"]')?.textContent).toBe('Model description copied.'));
		const copied = JSON.parse(writeText.mock.calls[0][0]);
		expect(copied.model).toMatchObject({ artifact_id: 'artifact-1', name: 'Trained ROI classifier' });
		expect(copied.architecture_modules[0].settings).toEqual({ resize_policy: 'aspect-padding' });
		expect(copied.evaluation.metrics).toEqual({ accuracy: 0.75 });
		expect(writeText.mock.calls[0][0]).not.toContain('/private/data.sqlite');
	} finally {
		Reflect.deleteProperty(navigator, 'clipboard');
	}


	click(sections, 'Architecture');
	await tick();
	expect(inspector.querySelector<HTMLElement>('.detail-grid')?.hidden).toBe(true);
	expect(inspector.querySelector<HTMLElement>('.module-map')?.hidden).toBe(false);
	click(inspector, 'Input geometry');
	await tick();
	expect(inspector.querySelector('.insight-facts')?.textContent).toContain('aspect-padding');
	click(inspector, 'Convolutional encoder');
	await tick();
	expect(inspector.querySelector('.insight-head h3')?.textContent).toBe('Convolutional encoder');
	expect(inspector.querySelector('.insight-facts')?.textContent).toContain('Filter Count32');
	expect(inspector.querySelector('.insight-facts')?.textContent).not.toContain('aspect-padding');

	click(inspector, 'Representation pretraining');
	await tick();
	expect(inspector.querySelector('.ssl-results')?.textContent).toContain('byol');

	click(sections, 'Learning curves');
	await tick();
	expect(inspector.querySelector('.training-charts')?.textContent).toContain('Plot a metric');
	expect(inspector.querySelector('.insight-panel')).toBeNull();
	click(sections, 'Evaluation');
	await tick();
	expect(inspector.querySelector<HTMLElement>('.head-results')?.hidden).toBe(false);
	expect(inspector.querySelector('.head-results')?.textContent).toContain('0.75');
	expect(inspector.querySelector('.training-charts')).toBeNull();
	click(sections, 'Provenance');
	await tick();
	expect(inspector.querySelector<HTMLElement>('details:has(summary)')?.hidden).toBe(false);
	expect(inspector.querySelector<HTMLElement>('.detail-grid')?.hidden).toBe(true);
	expect(catalogMock.artifactDetail).toHaveBeenCalledTimes(1);
});

it('groups held-out scores while keeping each classifier’s metric details available', async () => {
	const artifact = { artifact_id: 'grouped-metrics', name: 'ROI classifier', task: 'classification', dataset_id: 'source-test' };
	catalogMock.artifactDetail.mockResolvedValue({
		artifact,
		neural_evaluation: { accuracy: 0.75, macro_f1: 0.71, top_3_accuracy: 0.9, log_loss: 0, legacy_score: 12 },
		posthoc: {
			training_dataset: { dataset_id: 'posthoc-test' },
			metrics: { macro_f1: 0.7 },
			neural_baseline: { status: 'complete', metrics: { macro_f1: 0.69 } }
		}
	});
	catalogMock.artifactArchitectureView.mockResolvedValue({ architecture: { modules: [] } });
	apiMock.artifactHistory.mockResolvedValue({ rows: [] });
	apiMock.artifactEvidence.mockResolvedValue({});
	apiMock.classificationReview.mockResolvedValue({ rows: [], total: 0, preview_dataset_id: null });
	mounted.push(mount(ModelRunsView, { target: document.body, props: {
		inspectorOnly: true, focusArtifactId: artifact.artifact_id, routeTab: 'evaluation'
	} }));
	const neural = () => document.querySelector('[aria-label="Neural classifier metrics"]');
	await vi.waitFor(() => expect(neural()?.querySelector('caption')?.textContent).toBe('Precision, recall & F1'));
	expect(neural()?.querySelector('tbody th')?.textContent).toBe('Macro');
	expect([...neural()!.querySelectorAll('h5')].map((title) => title.textContent)).toEqual([
		'Summary', 'Ranking', 'Calibration & agreement', 'Other metrics'
	]);
	expect(neural()?.querySelector('[aria-label="Log Loss: 0"]')).toBeTruthy();
	expect(neural()?.querySelector('[aria-label="Legacy Score: 12"]')).toBeTruthy();
	const posthoc = document.querySelector('[aria-label="Post-hoc classifier metrics"]');
	posthoc?.querySelector<HTMLButtonElement>('[aria-label="Macro F1: 0.7"]')?.click();
	await vi.waitFor(() => expect(document.querySelector('.insight-panel')?.textContent).toContain('Post-hoc classifier · held-out test on posthoc-test'));
	const baseline = document.querySelector('[aria-label="Neural baseline on the same test examples"]');
	expect(baseline?.textContent).toContain('0.69');
	expect(baseline?.querySelector('button')).toBeNull();
});

it('renders a focused inspector without the catalog for a shareable artifact route', async () => {
	const artifact = { artifact_id: 'artifact / encoded', name: 'Shared model', task: 'classification' };
	apiMock.pretrainingInitializations.mockResolvedValue({ initializations: [] });
	apiMock.artifactHistory.mockResolvedValue({ rows: [] });
	apiMock.datasets.mockResolvedValue({ datasets: [] });
	catalogMock.artifactFilterSchema.mockResolvedValue({ fields: [] });
	catalogMock.artifactCatalogQuery.mockResolvedValue({ artifacts: [] });
	catalogMock.artifactDetail.mockResolvedValue({ artifact });
	catalogMock.artifactArchitectureView.mockResolvedValue({ architecture: { modules: [] } });
	mounted.push(mount(ModelRunsView, { target: document.body, props: { inspectorOnly: true, focusArtifactId: artifact.artifact_id } }));
	await vi.waitFor(() => expect(document.querySelector('.model-inspector')).toBeTruthy());
	expect(document.querySelector('.runs-table-wrap')).toBeNull();
	expect(document.querySelector('.model-inspector')?.textContent).toContain('Shared model');
	expect(document.querySelector('.model-inspector h1')?.textContent).toBe('Shared model');
	expect(catalogMock.artifactCatalogQuery).not.toHaveBeenCalled();
	expect(catalogMock.artifactDetail).toHaveBeenCalledWith(artifact.artifact_id);
	Object.defineProperty(navigator, 'clipboard', { configurable: true, value: undefined });
	const copy = vi.fn().mockReturnValueOnce(true).mockReturnValueOnce(false);
	Object.defineProperty(document, 'execCommand', { configurable: true, value: copy });
	try {
		click(document.body, 'Copy model JSON');
		await vi.waitFor(() => expect(document.querySelector('[role="status"]')?.textContent).toBe('Model description copied.'));
		expect(copy).toHaveBeenCalledWith('copy');
		click(document.body, 'Copy model JSON');
		await vi.waitFor(() => expect(document.querySelector('textarea[aria-label="Model description JSON"]')).toBeTruthy());
		const fallback = document.querySelector<HTMLTextAreaElement>('textarea[aria-label="Model description JSON"]')!;
		expect(JSON.parse(fallback.value).model.artifact_id).toBe(artifact.artifact_id);
		expect(fallback.selectionEnd).toBe(fallback.value.length);
	} finally {
		Reflect.deleteProperty(navigator, 'clipboard');
		Reflect.deleteProperty(document, 'execCommand');
	}

});

it('separates sortable comparison evidence into architecture, metrics, benchmarks, and plots', async () => {
	const artifacts = {
		first: { latest_training_epoch: { epoch: 4, accuracy: 0.8, val_loss: 0.45 }, artifact: { artifact_id: 'first', name: 'Small model', architecture: 'cnn', metrics: { accuracy: 0.81 }, facts: { input_shape: [32, 32, 4], trainable_parameters: 1200 } }, performance: { batch_size: 16, input_shape: [32, 32, 4], model_parameters: { total: 1300, trainable: 1200 }, benchmark: { approximate_sample_latency_ms: 6 }, physical_devices: [{ name: 'GPU A' }] } },
		second: { latest_training_epoch: { epoch: 6, accuracy: 0.87, val_loss: 0.32 }, artifact: { artifact_id: 'second', name: 'Large model', architecture: 'resnet', metrics: { accuracy: 0.91 }, facts: { input_shape: [64, 32, 4], trainable_parameters: 12000 } }, performance: { batch_size: 32, input_shape: [64, 32, 4], model_parameters: { total: 12500, trainable: 12000 }, benchmark: { approximate_sample_latency_ms: 11 }, physical_devices: [{ name: 'GPU B' }] } }
	};
	catalogMock.comparisonGroups.mockResolvedValue({ comparison_groups: [] });
	catalogMock.artifactDetail.mockImplementation((id: keyof typeof artifacts) => Promise.resolve(artifacts[id]));
	catalogMock.artifactArchitectureView.mockImplementation((id: string) => Promise.resolve({ architecture: { modules: [{ label: `${id} encoder` }] } }));
	mounted.push(mount(ModelComparisonView, { target: document.body, props: { artifactIds: ['first', 'second'] } }));
	await vi.waitFor(() => expect(document.body.textContent).toContain('Training metrics'));
	expect(document.body.textContent).toContain('Small model');
	click(document.body, 'Architecture');
	await tick();
	expect(document.body.textContent).toContain('first encoder');
	click(document.body, 'Benchmarks');
	await tick();
	expect(document.body.textContent).toContain('Trainable parameters');
	click(document.body, 'Visual analysis');
	await tick();
	expect(document.querySelector('.scatter')).toBeTruthy();
	click(document.body, 'Training metrics');
	await tick();
	const metricHeader = [...document.querySelectorAll<HTMLButtonElement>('thead button')].find((button) => button.textContent?.startsWith('accuracy'))!;
	expect(metricHeader).toBeTruthy();
	metricHeader.click();
	await tick();
	const firstSorted = document.querySelector('tbody tr strong')?.textContent;
	expect(['Small model', 'Large model']).toContain(firstSorted);
	metricHeader.click();
	await tick();
	expect(document.querySelector('tbody tr strong')?.textContent).not.toBe(firstSorted);
	const evidence = [...document.querySelectorAll('label')].find((item) => item.textContent?.startsWith('Evidence'))!.querySelector('select')!;
	evidence.value = 'epoch';
	evidence.dispatchEvent(new Event('change', { bubbles: true }));
	await tick();
	expect(document.querySelector('thead')?.textContent).toContain('Validation loss');
	expect(document.querySelector('tbody')?.textContent).toContain('Epoch 7');
});

it('searches the entire catalog and combines search with dropdown and numeric filters', async () => {
	const artifact = { artifact_id: 'result-1', name: 'Visible result', architecture: 'resnet18', accuracy: 0.81 };
	apiMock.pretrainingInitializations.mockResolvedValue({ initializations: [] });
	apiMock.datasets.mockResolvedValue({ datasets: [] });
	catalogMock.artifactCatalogQuery.mockResolvedValue({ artifacts: [artifact], total: 150 });
	catalogMock.artifactFilterSchema.mockResolvedValue({ fields: [
		{ key: 'architecture', label: 'Architecture', type: 'text', operators: ['eq'],
			options: [{ value: 'resnet18', label: 'ResNet 18' }] },
		{ key: 'accuracy', label: 'Accuracy', type: 'number', operators: ['eq', 'gte', 'lte'] }
	] });
	mounted.push(mount(ModelRunsView, { target: document.body }));
	await vi.waitFor(() => expect(document.querySelector('.runs-table-wrap tbody tr')).toBeTruthy());
	expect(document.querySelector('#model-advanced-filters')).toBeNull();
	click(document.body, 'Next');
	await vi.waitFor(() => expect(catalogMock.artifactCatalogQuery.mock.lastCall?.[0]).toMatchObject({ offset: 50 }));
	const search = document.querySelector<HTMLInputElement>('input[type="search"]')!;
	search.value = 'arctic reviewed';
	search.dispatchEvent(new Event('input', { bubbles: true }));
	await vi.waitFor(() => expect(catalogMock.artifactCatalogQuery.mock.lastCall?.[0]).toMatchObject({
		offset: 0, filters: { search: 'arctic reviewed' }
	}));
	// Search may match server-side dataset or tag metadata absent from the projected row.
	await vi.waitFor(() => expect(document.querySelector('.runs-table-wrap tbody')?.textContent).toContain('Visible result'));

	click(document.body, 'Advanced filters');
	await tick();
	const advanced = document.querySelector('#model-advanced-filters')!;
	const [field, choice] = [...advanced.querySelectorAll('select')];
	expect(choice.options[1].textContent).toBe('ResNet 18');
	choice.value = '0';
	choice.dispatchEvent(new Event('change', { bubbles: true }));
	await tick();
	click(advanced, 'Add filter');
	await vi.waitFor(() => expect(catalogMock.artifactCatalogQuery.mock.lastCall?.[0]).toMatchObject({
		filters: { search: 'arctic reviewed', architecture: 'resnet18' }
	}));
	field.value = 'accuracy';
	field.dispatchEvent(new Event('change', { bubbles: true }));
	await tick();
	const operator = advanced.querySelectorAll('select')[1];
	operator.value = 'gte';
	operator.dispatchEvent(new Event('change', { bubbles: true }));
	const number = advanced.querySelector<HTMLInputElement>('input[type="number"]')!;
	number.value = '0.8';
	number.dispatchEvent(new Event('input', { bubbles: true }));
	await tick();
	click(advanced, 'Add filter');
	await vi.waitFor(() => expect(catalogMock.artifactCatalogQuery.mock.lastCall?.[0]).toMatchObject({
		filters: { search: 'arctic reviewed', architecture: 'resnet18', accuracy: { gte: 0.8 } }
	}));
	click(document.body, 'Clear filters');
	await vi.waitFor(() => expect(catalogMock.artifactCatalogQuery.mock.lastCall?.[0].filters).toEqual({ search: 'arctic reviewed' }));
});


it('finds models by dataset name when an older catalog searches dataset IDs only', async () => {
	const artifact = { artifact_id: 'model-legacy', name: 'ResNet run', dataset_id: 'frozen-id' };
	apiMock.datasets.mockResolvedValue({ datasets: [{ dataset_id: 'frozen-id', name: 'training_enhansed_subset' }] });
	apiMock.pretrainingInitializations.mockResolvedValue({ initializations: [] });
	catalogMock.artifactFilterSchema.mockResolvedValue({ fields: [] });
	catalogMock.artifactCatalogQuery.mockImplementation(async ({ filters }) => {
		if (filters.search) return { artifacts: [], total: 0 };
		return { artifacts: [artifact], total: 1 };
	});
	mounted.push(mount(ModelRunsView, { target: document.body }));
	await vi.waitFor(() => expect(document.querySelector('.runs-table-wrap tbody tr')).toBeTruthy());
	const search = document.querySelector<HTMLInputElement>('input[type="search"]')!;
	search.value = 'enhansed';
	search.dispatchEvent(new Event('input', { bubbles: true }));
	await vi.waitFor(() => expect(catalogMock.artifactCatalogQuery.mock.lastCall?.[0]).toMatchObject({
		offset: 0, filters: { dataset_id: ['frozen-id'] }
	}));
	await vi.waitFor(() => expect(document.querySelector('.runs-table-wrap tbody')?.textContent).toContain('ResNet run'));
	const details = document.querySelector<HTMLAnchorElement>('.runs-table-wrap a')!;
	expect(details.textContent).toContain('Details');
	expect(details.pathname).toBe('/models/model-legacy');
	expect(details.search).toBe('?search=enhansed');
	expect(document.querySelector('.model-inspector')).toBeNull();
});

it('keeps the catalog visible while previewing a different model', async () => {
	const artifacts = [
		{
			artifact_id: 'first', name: 'First classifier', architecture: 'resnet',
			accuracy: 0.93, macro_f1: 0.88, protocol: { split: 'test' },
			field_sources: { macro_f1: { source: 'training_history', split: 'validation' } }
		},
		{ artifact_id: 'second', name: 'Second classifier', architecture: 'simple_cnn' }
	];
	apiMock.datasets.mockResolvedValue({ datasets: [] });
	apiMock.pretrainingInitializations.mockResolvedValue({ initializations: [] });
	catalogMock.artifactFilterSchema.mockResolvedValue({ fields: [] });
	catalogMock.artifactCatalogQuery.mockResolvedValue({ artifacts, total: 2 });
	mounted.push(mount(ModelRunsView, { target: document.body }));
	await vi.waitFor(() => expect(document.querySelector('#model-preview h2')?.textContent).toBe('First classifier'));
	expect(Array.from(document.querySelectorAll('.runs-table-wrap .catalog-score small'), (item) => item.textContent))
		.toEqual(['Validation · epoch', 'Held-out test']);
	expect(document.querySelector('#model-preview')?.textContent).toContain('Macro F1 · Validation · epoch');
	click(document.body, 'Second classifier');
	await vi.waitFor(() => expect(document.querySelector('#model-preview h2')?.textContent).toBe('Second classifier'));
	expect(document.querySelector('#model-preview a')?.getAttribute('href')).toBe('/models/second');
	expect(document.querySelectorAll('.runs-table-wrap tbody tr')).toHaveLength(2);
	expect(catalogMock.artifactDetail).not.toHaveBeenCalled();
});

it('opens the ROIs for a matrix cell and exports only the selected items', async () => {
	apiMock.artifactEvidence.mockResolvedValue({ classification: { confusion_matrix: {
		labels: [3, 8], class_names: ['Copepod', 'Diatom'], matrix: [[4, 1], [0, 2]]
	} } });
	apiMock.classificationReview.mockResolvedValue({ rows: [], total: 0, preview_dataset_id: 'frozen' });
	apiMock.classificationReviewDownloadUrl.mockImplementation((id, ids) => `/export/${id}?items=${ids.join(',')}`);
	mounted.push(mount(ClassificationReview, { target: document.body, props: { artifactId: 'model' } }));
	const cell = () => document.querySelector<HTMLButtonElement>('button[aria-label="Copepod predicted as Diatom: 1 ROIs"]');
	await vi.waitFor(() => expect(cell()).toBeTruthy());
	apiMock.classificationReview.mockResolvedValue({ total: 1, preview_dataset_id: 'frozen', rows: [
		{ item_id: 'roi-1', true_class: 3, predicted_class: 8, confidence: 0.76, split: 'test' }
	] });
	cell()!.click();
	await vi.waitFor(() => expect(apiMock.classificationReview).toHaveBeenLastCalledWith('model', {
		actual: 3, predicted: 8, mistakesOnly: false, offset: 0, limit: 24
	}));
	await vi.waitFor(() => expect(document.querySelector('[aria-label="Select ROI roi-1"]')).toBeTruthy());
	expect(document.querySelector('img')?.getAttribute('src')).toContain('/v1/datasets/frozen/previews/roi-1');
	(document.querySelector('[aria-label="Select ROI roi-1"]') as HTMLInputElement).click();
	await vi.waitFor(() => expect(document.querySelector('a[download]')?.getAttribute('href')).toBe('/export/model?items=roi-1'));
});

it('renders every confusion matrix class in one focusable viewport', async () => {
	const labels = Array.from({ length: 13 }, (_, index) => index + 100);
	const names = labels.map((label) => `Class ${label}`);
	const matrix = labels.map((actual) => labels.map((predicted) => actual === 112 && predicted === 111 ? 7 : 0));
	apiMock.artifactEvidence.mockResolvedValue({ classification: { confusion_matrix: { labels, class_names: names, matrix } } });
	apiMock.classificationReview.mockResolvedValue({ rows: [], total: 0, preview_dataset_id: null });
	mounted.push(mount(ClassificationReview, { target: document.body, props: { artifactId: 'full-matrix' } }));
	const viewport = () => document.querySelector<HTMLElement>('[role="region"][aria-label="Confusion matrix"]');
	await vi.waitFor(() => expect(viewport()?.querySelectorAll('thead th')).toHaveLength(14));
	expect(viewport()?.tabIndex).toBe(0);
	expect(viewport()?.querySelectorAll('tbody tr')).toHaveLength(13);
	const zeroCells = viewport()?.querySelectorAll('td.zero-count');
	expect(zeroCells).toHaveLength(168);
	expect(zeroCells?.[0]?.textContent).toBe('0');
	expect(zeroCells?.[0]?.querySelector('button')).toBeNull();
	const lastRowCount = viewport()?.querySelector<HTMLButtonElement>('button[aria-label="Class 112 predicted as Class 111: 7 ROIs"]');
	expect(lastRowCount).toBeTruthy();
	lastRowCount!.click();
	await vi.waitFor(() => expect(apiMock.classificationReview).toHaveBeenLastCalledWith('full-matrix', {
		actual: 112, predicted: 111, mistakesOnly: false, offset: 0, limit: 24
	}));
	expect(lastRowCount?.getAttribute('aria-pressed')).toBe('true');
});

it('groups recorded class paths without changing matrix cell or ROI class identities', async () => {
	apiMock.artifactEvidence.mockResolvedValue({ classification: {
		confusion_matrix: { labels: [2, 5], class_names: ['Flat label', 'Nested label'], matrix: [[0, 3], [7, 0]] },
		class_hierarchy: [{ class_index: 5, name: 'Nested label', path: ['Parent group', 'Nested label'] }]
	} });
	apiMock.classificationReview.mockResolvedValue({ rows: [], total: 0, preview_dataset_id: null });
	mounted.push(mount(ClassificationReview, { target: document.body, props: { artifactId: 'hierarchy' } }));
	const rows = () => [...document.querySelectorAll('.matrix tbody th')].map((header) => header.textContent?.trim());
	await vi.waitFor(() => expect(rows()).toEqual(['Parent group / Nested label', 'Flat label']));
	const cell = document.querySelector<HTMLButtonElement>('button[aria-label="Nested label predicted as Flat label: 7 ROIs"]')!;
	cell.click();
	await vi.waitFor(() => expect(apiMock.classificationReview).toHaveBeenLastCalledWith('hierarchy', {
		actual: 5, predicted: 2, mistakesOnly: false, offset: 0, limit: 24
	}));
	const grouping = [...document.querySelectorAll('label')].find((label) => label.textContent?.includes('Group by taxonomy'));
	grouping?.querySelector('input')?.click();
	await vi.waitFor(() => expect(rows()).toEqual(['Flat label', 'Nested label']));
	expect(cell.getAttribute('aria-pressed')).toBe('true');
});

it('starts collapsed and keeps taxonomy subtotals on both axes when expanded', async () => {
	apiMock.artifactEvidence.mockResolvedValue({
		artifact: { protocol: { split: 'test' } },
		classification: {
			confusion_matrix: {
				labels: [3, 4, 8], class_names: ['Alpha', 'Beta', 'Other'],
				matrix: [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
			},
			class_hierarchy: [
				{ class_index: 3, name: 'Alpha', path: ['Shared', 'Subgroup', 'Alpha'] },
				{ class_index: 4, name: 'Beta', path: ['Shared', 'Subgroup', 'Beta'] }
			]
		}
	});
	apiMock.classificationReview.mockResolvedValue({ rows: [], total: 0, preview_dataset_id: null });
	mounted.push(mount(ClassificationReview, { target: document.body, props: { artifactId: 'taxonomy-test' } }));
	const rows = () => document.querySelectorAll('.matrix tbody tr');
	const headers = () => document.querySelectorAll('.matrix thead th');
	await vi.waitFor(() => expect(rows()).toHaveLength(2));
	expect(document.body.textContent).toContain('Held-out test split');
	expect(headers()).toHaveLength(3);
	expect(document.querySelector('[aria-label="Expand Shared"]')).toBeTruthy();
	expect(document.querySelector('[aria-label="Expand Shared / Subgroup"]')).toBeNull();
	const aggregate = document.querySelector<HTMLButtonElement>('[aria-label="Shared predicted as Shared: 12 ROIs"]');
	expect(aggregate?.textContent).toBe('12');
	expect(document.querySelector('[aria-label="Shared predicted as Other: 9 ROIs"]')).toBeTruthy();
	expect(document.querySelector('[aria-label="Other predicted as Shared: 15 ROIs"]')).toBeTruthy();
	aggregate!.click();
	await vi.waitFor(() => expect(apiMock.classificationReview).toHaveBeenLastCalledWith('taxonomy-test', {
		actual: undefined, predicted: undefined, actualGroup: [3, 4], predictedGroup: [3, 4],
		mistakesOnly: false, offset: 0, limit: 24
	}));
	document.querySelector<HTMLButtonElement>('[aria-label="Expand Shared"]')!.click();
	await vi.waitFor(() => expect(rows()).toHaveLength(3));
	expect(headers()).toHaveLength(4);
	expect(document.activeElement?.getAttribute('aria-label')).toBe('Collapse Shared');
	document.querySelector<HTMLButtonElement>('[aria-label="Expand Shared / Subgroup"]')!.click();
	await vi.waitFor(() => expect(rows()).toHaveLength(5));
	expect(headers()).toHaveLength(6);
	expect([...rows()].map((row) => row.querySelector('th')?.textContent?.trim())).toEqual([
		'▾ Shared', '▾ Subgroup', 'Alpha', 'Beta', 'Other',
	]);
	expect(document.querySelectorAll('.matrix .subtotal-row')).toHaveLength(2);
	expect(document.querySelectorAll('.matrix thead .subtotal')).toHaveLength(2);
	expect(aggregate?.isConnected).toBe(true);
	expect(aggregate?.getAttribute('aria-pressed')).toBe('true');
	expect(Number(aggregate?.style.getPropertyValue('--intensity'))).toBeCloseTo(12 / 21);
	const child = document.querySelector<HTMLButtonElement>('[aria-label="Alpha predicted as Beta: 2 ROIs"]')!;
	expect(Number(child.style.getPropertyValue('--intensity'))).toBeCloseTo(2 / 6);
	child.click();
	await vi.waitFor(() => expect(apiMock.classificationReview).toHaveBeenLastCalledWith('taxonomy-test', {
		actual: 3, predicted: 4, mistakesOnly: false, offset: 0, limit: 24
	}));
	document.querySelector<HTMLButtonElement>('[aria-label="Collapse Shared"]')!.click();
	await vi.waitFor(() => expect(rows()).toHaveLength(2));
	expect(document.activeElement?.getAttribute('aria-label')).toBe('Expand Shared');
});

it('opens a shared validation URL with matching matrix and ROI links', async () => {
	const matrix = (testCount: number, split: string) => ({
		artifact: { protocol: { split: 'test' } },
		classification: {
			matrix_split: split, available_splits: ['test', 'validation', 'combined'],
			confusion_matrix: { labels: [0], class_names: ['Copepod'], matrix: [[testCount]] }
		}
	});
	apiMock.artifactEvidence.mockImplementation(async (_id, split) => split === 'validation' ? matrix(7, 'validation') : matrix(5, 'test'));
	apiMock.classificationReview.mockResolvedValue({ rows: [], total: 0, preview_dataset_id: null });
	mounted.push(mount(ClassificationReview, {
		target: document.body,
		props: { artifactId: 'shared model', requestedSplit: 'validation',
			splitHref: (split) => modelDetailPath('shared model', 'evaluation', 'enhansed', split) }
	}));
	await vi.waitFor(() => expect(document.querySelector('.matrix-count')?.textContent).toBe('7'));
	expect(document.querySelector('nav[aria-label="Evaluation split"] a[aria-current]')?.textContent).toBe('Validation');
	expect([...document.querySelectorAll('nav[aria-label="Evaluation split"] a')].map((anchor) => anchor.getAttribute('href'))).toEqual([
		'/models/shared%20model/evaluation?search=enhansed&split=test',
		'/models/shared%20model/evaluation?search=enhansed&split=validation',
		'/models/shared%20model/evaluation?search=enhansed&split=combined',
	]);
	await vi.waitFor(() => expect(apiMock.classificationReview).toHaveBeenLastCalledWith(
		'shared model', expect.objectContaining({ split: 'validation' })
	));
});

it('preselects only the enabled inference pool and submits through the model inspector', async () => {
	const artifact = { artifact_id: 'model-infer', name: 'Model', task: 'classification' };
	catalogMock.artifactDetail.mockResolvedValue({ artifact });
	catalogMock.artifactArchitectureView.mockResolvedValue({ architecture: { modules: [] } });
	apiMock.datasets.mockResolvedValue({ datasets: [{ dataset_id: 'external', name: 'External', lifecycle: 'frozen' }] });
	apiMock.pretrainingInitializations.mockResolvedValue({ initializations: [] });
	apiMock.workerPools.mockResolvedValue({ pools: [
		{ pool_id: 'retired', name: 'Retired', allowed_actions: ['infer'], enabled: 0 },
		{ pool_id: 'server', name: 'Server', allowed_actions: ['infer', 'train'], enabled: 1 },
	] });
	apiMock.createInferenceRun.mockResolvedValue({ inference_run: { inference_run_id: 'run', status: 'ready' } });
	apiMock.startInferenceRun.mockResolvedValue({ inference_run: { inference_run_id: 'run', status: 'queued' } });
	mounted.push(mount(ModelRunsView, { target: document.body, props: { inspectorOnly: true, focusArtifactId: artifact.artifact_id } }));
	await vi.waitFor(() => expect(document.querySelector('.training-data')).toBeTruthy());
	click(document, 'Run inference');
	const panel = () => document.querySelector('.inference-panel')!;
	await vi.waitFor(() => expect(panel().querySelector<HTMLSelectElement>('select:has(option[value="server"])')?.value).toBe('server'));
	expect(panel().querySelector('option[value="retired"]')).toBeNull();
	click(panel(), 'Queue inference');
	await vi.waitFor(() => expect(apiMock.createInferenceRun).toHaveBeenLastCalledWith(expect.objectContaining({
		worker_pool_id: 'server', dataset_id: 'external', split: 'all'
	})));
	await vi.waitFor(() => expect(panel().textContent).toContain('queued'));
	expect(panel().textContent).not.toContain('Download results');
});

it('opens the matching inference ROIs and sorts the filtered gallery', async () => {
	apiMock.inferenceRuns.mockResolvedValue({ inference_runs: [{
		inference_run_id: 'run', name: 'Review', dataset_name: 'New labels', output_ref: {}
	}] });
	apiMock.inferenceReview.mockResolvedValue({
		mode: 'mapping', model_artifact_id: 'model', total: 7, unlabeled: 1, actual_labels: ['Original', null],
		predicted_labels: [{ id: 2, name: 'Model category', count: 7 }],
		counts: [{ actual: 'Original', predicted: 2, count: 6 }, { actual: null, predicted: 2, count: 1 }]
	});
	apiMock.inferenceReviewRois.mockResolvedValue({ rows: [
		{ item_id: 'roi-1', actual: 'Original', predicted: 2, confidence: .875, split: 'inference' }
	], total: 6 });
	mounted.push(mount(InferenceResults, { target: document.body, props: { artifactId: 'model', runId: 'run' } }));
	const count = () => document.querySelector<HTMLButtonElement>('[aria-label="Original → Model category: 6 ROIs"]');
	await vi.waitFor(() => expect(count()).toBeTruthy());
	count()!.click();
	await vi.waitFor(() => expect(apiMock.inferenceReviewRois).toHaveBeenLastCalledWith('run',
		expect.objectContaining({ actual: 'Original', predicted: 2, sort: 'confidence', descending: true }), expect.anything()
	));
	const gallery = document.querySelector('[aria-label="ROI gallery"]')!;
	const select = gallery.querySelector<HTMLSelectElement>('select')!;
	select.value = 'predicted';
	select.dispatchEvent(new Event('change', { bubbles: true }));
	click(gallery, 'Descending ↓');
	await vi.waitFor(() => expect(apiMock.inferenceReviewRois).toHaveBeenLastCalledWith('run',
		expect.objectContaining({ actual: 'Original', predicted: 2, sort: 'predicted', descending: false }), expect.anything()
	));
	expect(gallery.querySelector('figcaption')?.textContent).toContain('Model category');
});
