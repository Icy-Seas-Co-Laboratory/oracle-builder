// @vitest-environment jsdom

import { afterEach, expect, it, vi } from 'vitest';
import { mount, tick, unmount } from 'svelte';

const apiMock = vi.hoisted(() => ({
	workerDeploymentProfiles: vi.fn(),
	workerDeployments: vi.fn(),
	createWorkerDeployment: vi.fn(),
	startWorkerDeployment: vi.fn()
}));
vi.mock('$lib/api', async (original) => ({ ...(await original<typeof import('$lib/api')>()), api: apiMock }));

import WorkerDeployments from '$lib/WorkerDeployments.svelte';

const mounted: Array<ReturnType<typeof mount>> = [];
afterEach(async () => {
	for (const view of mounted.splice(0)) await unmount(view);
	document.body.replaceChildren();
	vi.resetAllMocks();
});

it('launches the selected remote profile in its approved pool and shows registration separately', async () => {
	const remote = { profile_id: 'plankline-9-gpu-0', node: 'Plankline 9', actions: ['train'], pool_id: 'compute' };
	const pools = [
		{ pool_id: 'compute', name: 'server-compute', max_workers: 6, allowed_actions: ['train'], enabled: true },
		{ pool_id: 'other', name: 'Other', allowed_actions: ['train'], enabled: true }
	];
	apiMock.workerDeploymentProfiles.mockResolvedValue({ profiles: [remote] });
	apiMock.workerDeployments.mockResolvedValue({ deployments: [] });
	const deployment = {
		deployment_id: 'deployment-1', name: 'gpu-extra', profile_id: remote.profile_id, pool_id: 'compute', state: 'running'
	};
	apiMock.createWorkerDeployment.mockResolvedValue(deployment);
	apiMock.startWorkerDeployment.mockImplementation(async () => {
		apiMock.workerDeployments.mockResolvedValue({ deployments: [deployment] });
		return deployment;
	});

	mounted.push(mount(WorkerDeployments, { target: document.body, props: { pools } }));
	await vi.waitFor(() => expect(document.querySelectorAll('select')).toHaveLength(2));
	const [node, pool] = [...document.querySelectorAll('select')];
	node.value = remote.profile_id;
	node.dispatchEvent(new Event('change', { bubbles: true }));
	await tick();
	expect([...pool.options].map((option) => option.value)).toEqual(['', 'compute']);
	expect(pool.value).toBe('compute');
	const name = document.querySelector('input')!;
	name.value = 'gpu-extra';
	name.dispatchEvent(new Event('input', { bubbles: true }));
	await tick();
	document.querySelector<HTMLButtonElement>('button[type="submit"]')!.click();

	await vi.waitFor(() => expect(apiMock.startWorkerDeployment).toHaveBeenCalledWith('deployment-1'));
	expect(apiMock.createWorkerDeployment).toHaveBeenCalledExactlyOnceWith({
		name: 'gpu-extra', pool_id: 'compute', profile_id: 'plankline-9-gpu-0'
	});
	await vi.waitFor(() => expect(document.querySelector('tbody')?.textContent).toContain('Waiting to register'));
});

it('shows a compatibility message when the Orchestrator lacks deployment profiles', async () => {
	const { ApiRequestError } = await import('$lib/api');
	apiMock.workerDeploymentProfiles.mockRejectedValue(new ApiRequestError('Not Found', 404));
	apiMock.workerDeployments.mockResolvedValue({ deployments: [] });
	mounted.push(mount(WorkerDeployments, { target: document.body }));
	await vi.waitFor(() => expect(document.body.textContent).toContain('does not support launching workers'));
	expect(document.querySelector('[role="alert"]')).toBeNull();
});
