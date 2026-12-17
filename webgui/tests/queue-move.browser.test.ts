// @vitest-environment jsdom

import { afterEach, expect, it, vi } from 'vitest';
import { mount, tick, unmount } from 'svelte';

const apiMock = vi.hoisted(() => ({
	workerPools: vi.fn(),
	registeredWorkers: vi.fn(),
	workerLeases: vi.fn(),
	modelDefinitions: vi.fn(),
	datasets: vi.fn(),
	queuedRuns: vi.fn(),
	pretrainingInitializations: vi.fn(),
	workerDeploymentProfiles: vi.fn(),
	workerDeployments: vi.fn(),
	moveQueuedRun: vi.fn()
}));
vi.mock('$lib/api', () => ({ api: apiMock }));

import WorkerFleetView from '$lib/WorkerFleetView.svelte';

const mounted: Array<ReturnType<typeof mount>> = [];

afterEach(async () => {
	for (const view of mounted.splice(0)) await unmount(view);
	document.body.replaceChildren();
	vi.resetAllMocks();
});

it('moves an unclaimed run to a selected training pool and refreshes its row', async () => {
	const queued = {
		queued_run_id: 'queued-run',
		specification_id: 'source-spec',
		worker_pool_id: 'source',
		name: 'ResNet',
		status: 'queued',
		latest_job_status: 'queued',
		start_authorized: true,
		can_move: true
	};
	const running = { ...queued, queued_run_id: 'running-run', name: 'Active run', status: 'running', can_move: false };
	const moved = { ...queued, specification_id: 'destination-spec', worker_pool_id: 'target', status: 'verifying' };
	apiMock.workerPools.mockResolvedValue({ pools: [
		{ pool_id: 'source', name: 'Source', enabled: 1, allowed_actions: ['train'] },
		{ pool_id: 'target', name: 'Destination GPU', enabled: 1, allowed_actions: ['train'] },
		{ pool_id: 'infer', name: 'Inference pool', enabled: 1, allowed_actions: ['infer'] }
	] });
	apiMock.registeredWorkers.mockResolvedValue({ workers: [] });
	apiMock.workerLeases.mockResolvedValue({ leases: [] });
	apiMock.modelDefinitions.mockResolvedValue({ definitions: [] });
	apiMock.datasets.mockResolvedValue({ datasets: [] });
	apiMock.pretrainingInitializations.mockResolvedValue({ initializations: [] });
	apiMock.queuedRuns.mockResolvedValue({ queued_runs: [queued, running] });
	apiMock.moveQueuedRun.mockImplementation(async () => {
		apiMock.queuedRuns.mockResolvedValue({ queued_runs: [moved, running] });
		return moved;
	});
	mounted.push(mount(WorkerFleetView, { target: document.body }));
	const getButton = () => document.querySelector<HTMLButtonElement>('button[aria-label="Move ResNet"]');
	await vi.waitFor(() => expect(getButton()).toBeTruthy());
	expect(document.querySelector('button[aria-label="Move Active run"]')).toBeNull();
	getButton()!.click();
	await tick();
	const form = document.querySelector<HTMLFormElement>('.queue-move-form')!;
	const selector = form.querySelector('select')!;
	await vi.waitFor(() => expect(document.activeElement).toBe(selector));
	expect([...selector.options].map((option) => option.value)).toEqual(['', 'target']);
	const submit = form.querySelector<HTMLButtonElement>('button[type="submit"]')!;
	expect(submit.disabled).toBe(true);
	selector.value = 'target';
	selector.dispatchEvent(new Event('change'));
	await tick();
	submit.click();
	await vi.waitFor(() => expect(apiMock.moveQueuedRun).toHaveBeenCalledWith('queued-run', 'target', 'source-spec'));
	await vi.waitFor(() => expect(document.querySelector('.queue-result')?.textContent).toContain('Moved ResNet to Destination GPU'));
	expect(getButton()?.closest('tr')?.textContent).toContain('Destination GPU');
	expect(document.querySelector('.queue-move-form')).toBeNull();
});

it('keeps the fleet table mounted and ignores background refresh events', async () => {
	const { publishOperationalRefresh } = await import('$lib/operational-refresh');
	apiMock.workerPools.mockResolvedValue({ pools: [] });
	apiMock.registeredWorkers.mockResolvedValue({ workers: [
		{ worker_id: 'worker', name: 'Example worker', state: 'idle', last_seen_at: new Date().toISOString() }
	] });
	apiMock.workerLeases.mockResolvedValue({ leases: [] });
	apiMock.modelDefinitions.mockResolvedValue({ definitions: [] });
	apiMock.datasets.mockResolvedValue({ datasets: [] });
	apiMock.queuedRuns.mockResolvedValue({ queued_runs: [] });
	apiMock.workerDeploymentProfiles.mockResolvedValue({ profiles: [] });
	apiMock.workerDeployments.mockResolvedValue({ deployments: [] });
	mounted.push(mount(WorkerFleetView, { target: document.body, props: { mode: 'workers' } }));
	await vi.waitFor(() => expect(document.querySelector('.fleet-table')).toBeTruthy());
	const table = document.querySelector('.fleet-table');
	publishOperationalRefresh('poll');
	await tick();
	expect(apiMock.registeredWorkers).toHaveBeenCalledTimes(1);
	let finish!: (value: { workers: unknown[] }) => void;
	apiMock.registeredWorkers.mockReturnValueOnce(new Promise((resolve) => { finish = resolve; }));
	publishOperationalRefresh('manual');
	await tick();
	expect(apiMock.registeredWorkers).toHaveBeenCalledTimes(2);
	expect(document.querySelector('.fleet-table')).toBe(table);
	expect(document.body.textContent).not.toContain('Loading worker fleet');
	finish({ workers: [] });
	await tick();
});
