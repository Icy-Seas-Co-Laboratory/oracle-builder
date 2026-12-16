// @vitest-environment jsdom

import { afterEach, describe, expect, it, vi } from 'vitest';
import { mount, tick, unmount } from 'svelte';

const entries = [
	{
		catalog_id: 'catalog-a',
		family_id: 'family-a',
		training_set_family: 'Frozen family A',
		training_set_version: '1.0',
		status: 'frozen',
		item_count: 2,
		class_count: 1,
		path: '/datasets/a.sqlite',
		dataset_info: { dataset_id: 'dataset-a', revision_id: 'revision-a' }
	},
	{
		catalog_id: 'catalog-b',
		family_id: 'family-b',
		training_set_family: 'PNG family B',
		training_set_version: '2.0',
		status: 'frozen',
		item_count: 3,
		class_count: 1,
		path: '/datasets/b.sqlite',
		dataset_info: { dataset_id: 'dataset-b', revision_id: 'revision-b' }
	}
];

const apiMock = vi.hoisted(() => ({
	trainingCatalogEntries: vi.fn(async () => ({ entries })),
	trainingCatalogDetail: vi.fn(async (id: string) => ({
		entry: entries.find((entry) => entry.catalog_id === id),
		classes: [{ name: id === 'catalog-a' ? 'old-class' : 'png-class', item_count: id === 'catalog-a' ? 2 : 3 }]
	})),
	trainingCatalogPreviews: vi.fn(async (id: string) => ({
		items: [{ preview_url: `/preview/${id}.png`, label: id === 'catalog-a' ? 'old-preview' : 'png-preview' }]
	})),
	datasetDownloadUrl: vi.fn((id: string) => `/api/v1/datasets/${id}:download`),
	scheduleTrainingCatalogFreeze: vi.fn(async (_id: string, _cutoff?: number) => ({
		operation: { operation_id: 'filtered-operation' }
	})),
	operation: vi.fn(async (_id: string) => ({
		status: 'completed',
		result: { entry: { catalog_id: 'catalog-filtered' } }
	}))
}));

vi.mock('$lib/api', () => ({ api: apiMock }));

import TrainingSetCatalogView from '$lib/TrainingSetCatalogView.svelte';

const mounted: Array<ReturnType<typeof mount>> = [];

afterEach(async () => {
	for (const component of mounted.splice(0)) await unmount(component);
	vi.clearAllMocks();
	document.body.innerHTML = '';
});

async function waitFor(assertion: () => void) {
	let lastError: unknown;
	for (let attempt = 0; attempt < 50; attempt += 1) {
		try {
			assertion();
			return;
		} catch (error) {
			lastError = error;
			await new Promise((resolve) => setTimeout(resolve, 0));
			await tick();
		}
	}
	throw lastError;
}

describe('TrainingSetCatalogView selected revision identity', () => {
	it('updates every identity and action after selecting a second family', async () => {
		const target = document.createElement('div');
		document.body.append(target);
		const onuse = vi.fn();
		mounted.push(mount(TrainingSetCatalogView, { target, props: { onuse, onchanged: undefined, onfailure: undefined } }));

		await waitFor(() => {
			expect(target.querySelector('.catalog-detail h2')?.textContent).toBe('Frozen family A');
			expect(target.querySelector('.catalog-samples img')?.getAttribute('alt')).toContain('old-preview');
		});

		const familyB = [...target.querySelectorAll<HTMLButtonElement>('button.catalog-name')]
			.find((button) => button.textContent?.includes('PNG family B'));
		expect(familyB).toBeDefined();
		familyB!.click();

		await waitFor(() => {
			expect(target.querySelector('.catalog-detail h2')?.textContent).toBe('PNG family B');
			expect(target.querySelector<HTMLSelectElement>('.catalog-detail select')?.value).toBe('catalog-b');
			expect(target.querySelector('.catalog-detail option:checked')?.textContent).toContain('2.0');
			expect(target.querySelector<HTMLAnchorElement>('.detail-actions a')?.getAttribute('href'))
				.toBe('/api/v1/datasets/dataset-b:download');
			expect([...target.querySelectorAll('.identity-grid code')].map((node) => node.textContent))
				.toEqual(['dataset-b', 'revision-b']);
			expect(target.querySelector('.catalog-samples img')?.getAttribute('src')).toBe('/preview/catalog-b.png');
			expect(target.querySelector('.catalog-samples img')?.getAttribute('alt')).toContain('png-preview');
		});

		const useButton = [...target.querySelectorAll<HTMLButtonElement>('.detail-actions button')]
			.find((button) => button.textContent === 'Use for training');
		expect(useButton).toBeDefined();
		useButton!.click();
		expect(onuse).toHaveBeenCalledOnce();
		expect(onuse.mock.calls[0][0]).toMatchObject({
			catalog_id: 'catalog-b',
			dataset_info: { dataset_id: 'dataset-b', revision_id: 'revision-b' }
		});
	});
});

it('previews the cutoff and opens the separately frozen copy after completion', async () => {
	const target = document.createElement('div');
	document.body.append(target);
	const source = {
		...entries[0], task: 'classification', status: 'working', class_count: 2, item_count: 15,
		classes: [{ name: 'retained', item_count: 12 }, { name: 'rare', item_count: 3 }]
	};
	const filtered = {
		...entries[0], catalog_id: 'catalog-filtered', training_set_family: 'Filtered copy',
		status: 'frozen', task: 'classification', class_count: 1, item_count: 12,
		dataset_info: { dataset_id: 'filtered-dataset', revision_id: 'filtered-revision' }
	};
	apiMock.trainingCatalogEntries.mockResolvedValueOnce({ entries: [source] });
	apiMock.trainingCatalogEntries.mockResolvedValueOnce({ entries: [source, filtered] });
	apiMock.trainingCatalogDetail.mockResolvedValueOnce({ entry: source, classes: source.classes });
	const onchanged = vi.fn();
	mounted.push(mount(TrainingSetCatalogView, { target, props: { onuse: undefined, onchanged, onfailure: undefined } }));

	await waitFor(() => expect(target.querySelector('.filtered-freeze p')?.textContent).toContain('12 labeled images across 1 class. Excludes 1 class.'));
	const field = target.querySelector<HTMLInputElement>('.filtered-freeze input')!;
	field.value = '13';
	field.dispatchEvent(new Event('input', { bubbles: true }));
	await tick();
	expect(target.querySelector<HTMLButtonElement>('.filtered-freeze button')?.disabled).toBe(true);
	field.value = '10';
	field.dispatchEvent(new Event('input', { bubbles: true }));
	await tick();
	target.querySelector<HTMLButtonElement>('.filtered-freeze button')!.click();

	await waitFor(() => expect(target.querySelector('.catalog-detail h2')?.textContent).toBe('Filtered copy'));
	expect(apiMock.scheduleTrainingCatalogFreeze).toHaveBeenCalledWith('catalog-a', 10);
	expect(onchanged).toHaveBeenCalledWith('Filtered training set frozen and registered for training.');
});
