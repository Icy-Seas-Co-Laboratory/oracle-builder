// @vitest-environment jsdom

import { afterEach, expect, it, vi } from 'vitest';
import { mount, tick, unmount } from 'svelte';

const apiMock = vi.hoisted(() => ({
	modelDefinitions: vi.fn(),
	modelDefinitionTemplates: vi.fn(),
	modelDefinition: vi.fn(),
	configurationSchema: vi.fn(),
	datasets: vi.fn(),
	updateModelDefinition: vi.fn(),
	pretrainingInitializations: vi.fn(),
	artifactHistory: vi.fn(),
	artifactDownloadUrl: vi.fn()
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
		{ artifact_id: 'first', name: 'First classifier', architecture: 'resnet' },
		{ artifact_id: 'second', name: 'Second classifier', architecture: 'simple_cnn' }
	];
	apiMock.datasets.mockResolvedValue({ datasets: [] });
	apiMock.pretrainingInitializations.mockResolvedValue({ initializations: [] });
	catalogMock.artifactFilterSchema.mockResolvedValue({ fields: [] });
	catalogMock.artifactCatalogQuery.mockResolvedValue({ artifacts, total: 2 });
	mounted.push(mount(ModelRunsView, { target: document.body }));
	await vi.waitFor(() => expect(document.querySelector('#model-preview h2')?.textContent).toBe('First classifier'));
	click(document.body, 'Second classifier');
	await vi.waitFor(() => expect(document.querySelector('#model-preview h2')?.textContent).toBe('Second classifier'));
	expect(document.querySelector('#model-preview a')?.getAttribute('href')).toBe('/models/second');
	expect(document.querySelectorAll('.runs-table-wrap tbody tr')).toHaveLength(2);
	expect(catalogMock.artifactDetail).not.toHaveBeenCalled();
});
