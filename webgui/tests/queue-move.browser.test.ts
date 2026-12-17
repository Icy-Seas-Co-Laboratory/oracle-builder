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
	moveQueuedRun: vi.fn(),
	setWorkerPoolAdmission: vi.fn(),
	setWorkerAdmission: vi.fn(),
	startWorkerDeployment: vi.fn(),
	stopWorkerDeployment: vi.fn()
}));
vi.mock('$lib/api', () => ({ api: apiMock }));
const confirmAction = vi.hoisted(() => vi.fn());
vi.mock('$lib/confirm', () => ({ confirmAction }));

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

it('pauses and resumes pool and worker admission and stops or starts a deployment', async () => {
	const pool = { pool_id: 'gpu', name: 'GPU pool', enabled: 1, accepting_work: 1, allowed_actions: ['train'] };
	const worker = { worker_id: 'worker', pool_id: 'gpu', name: 'GPU worker', state: 'leased',
		accepting_work: 1, last_seen_at: new Date().toISOString() };
	const deployment = { deployment_id: 'dep', pool_id: 'gpu', profile_id: 'node', name: 'GPU process',
		state: 'running', desired_state: 'running' };
	apiMock.workerPools.mockResolvedValue({ pools: [pool] });
	apiMock.registeredWorkers.mockResolvedValue({ workers: [worker] });
	apiMock.workerLeases.mockResolvedValue({ leases: [{ lease_id: 'lease', worker_id: 'worker', status: 'active' }] });
	apiMock.queuedRuns.mockResolvedValue({ queued_runs: [] });
	apiMock.workerDeploymentProfiles.mockResolvedValue({ profiles: [{ profile_id: 'node', actions: ['train'] }] });
	apiMock.workerDeployments.mockResolvedValue({ deployments: [deployment] });
	apiMock.setWorkerPoolAdmission.mockImplementation(async (_id, state: boolean) => ({ accepting_work: state }));
	apiMock.setWorkerAdmission.mockImplementation(async (_id, state: boolean) => ({ accepting_work: state }));
	apiMock.stopWorkerDeployment.mockImplementation(async () => {
		const result = { ...deployment, state: 'stopped', desired_state: 'stopped' };
		apiMock.workerDeployments.mockResolvedValue({ deployments: [result] });
		return result;
	});
	apiMock.startWorkerDeployment.mockImplementation(async () => {
		apiMock.workerDeployments.mockResolvedValue({ deployments: [deployment] });
		return deployment;
	});
	confirmAction.mockResolvedValueOnce(false).mockResolvedValueOnce(true);
	mounted.push(mount(WorkerFleetView, { target: document.body, props: { mode: 'workers' } }));
	const button = (label: string) => document.querySelector<HTMLButtonElement>(`button[aria-label="${label}"]`);

	await vi.waitFor(() => expect(button('Pause pool GPU pool')).toBeTruthy());
	button('Pause pool GPU pool')!.click();
	await vi.waitFor(() => expect(button('Resume pool GPU pool')).toBeTruthy());
	expect(apiMock.setWorkerPoolAdmission).toHaveBeenCalledWith('gpu', false);
	expect(document.body.textContent).toContain('Pool paused');

	button('Pause worker GPU worker')!.click();
	await vi.waitFor(() => expect(button('Resume worker GPU worker')).toBeTruthy());
	expect(apiMock.setWorkerAdmission).toHaveBeenCalledWith('worker', false);
	button('Resume pool GPU pool')!.click();
	await vi.waitFor(() => expect(button('Pause pool GPU pool')).toBeTruthy());
	expect(button('Resume worker GPU worker')).toBeTruthy();
	button('Resume worker GPU worker')!.click();
	await vi.waitFor(() => expect(button('Pause worker GPU worker')).toBeTruthy());

	button('Stop GPU process')!.click();
	await vi.waitFor(() => expect(confirmAction).toHaveBeenCalledTimes(1));
	expect(apiMock.stopWorkerDeployment).not.toHaveBeenCalled();
	await vi.waitFor(() => expect(button('Stop GPU process')?.disabled).toBe(false));
	button('Stop GPU process')!.click();
	await vi.waitFor(() => expect(button('Start GPU process')).toBeTruthy());
	expect(apiMock.stopWorkerDeployment).toHaveBeenCalledWith('dep');
	button('Start GPU process')!.click();
	await vi.waitFor(() => expect(button('Stop GPU process')).toBeTruthy());
	expect(apiMock.startWorkerDeployment).toHaveBeenCalledWith('dep');
});

it('pages lease history without changing fleet totals and clamps the page after refresh', async () => {
	const { publishOperationalRefresh } = await import('$lib/operational-refresh');
	const leases = Array.from({ length: 23 }, (_, index) => ({
		lease_id: `lease-${23 - index}`, status: index === 22 ? 'active' : 'released',
		output_ref: index === 21 ? { kind: 'model', artifact_id: 'old-output' } : null
	}));
	apiMock.workerPools.mockResolvedValue({ pools: [] });
	apiMock.registeredWorkers.mockResolvedValue({ workers: [] });
	apiMock.workerLeases.mockResolvedValue({ leases });
	apiMock.queuedRuns.mockResolvedValue({ queued_runs: [] });
	apiMock.workerDeploymentProfiles.mockResolvedValue({ profiles: [] });
	apiMock.workerDeployments.mockResolvedValue({ deployments: [] });
	mounted.push(mount(WorkerFleetView, { target: document.body, props: { mode: 'workers' } }));

	const history = () => document.querySelector<HTMLElement>('section[aria-labelledby="lease-history-title"]')!;
	const rows = () => [...history().querySelectorAll('tbody tr')].map((row) => row.querySelector('td')?.textContent);
	const controls = () => history().querySelectorAll<HTMLButtonElement>('nav button');
	await vi.waitFor(() => expect(rows().length).toBe(10));
	expect(rows()[0]).toBe('lease-23');
	expect(controls()[0].disabled).toBe(true);
	expect(document.querySelector('.fleet-stats')?.textContent).toContain('Active leases1');
	expect(document.querySelector('.fleet-stats')?.textContent).toContain('Published outputs1');

	controls()[1].click();
	await tick();
	expect(rows()[0]).toBe('lease-13');
	expect(history().textContent).toContain('Showing 11–20 of 23');
	controls()[1].click();
	await tick();
	expect(rows()).toEqual(['lease-3', 'lease-2', 'lease-1']);
	expect(history().textContent).toContain('old-output');
	expect(controls()[1].disabled).toBe(true);

	apiMock.workerLeases.mockResolvedValue({ leases: leases.slice(0, 12) });
	publishOperationalRefresh('manual');
	await vi.waitFor(() => expect(rows()).toEqual(['lease-13', 'lease-12']));
	expect(history().textContent).toContain('Showing 11–12 of 12');
	controls()[0].click();
	await tick();
	expect(rows()[0]).toBe('lease-23');
});
