<script lang="ts">
	import { onMount } from 'svelte';
	import { api, ApiRequestError, type RecordValue } from '$lib/api';
	import { confirmAction } from '$lib/confirm';
	import { subscribeOperationalRefresh } from '$lib/operational-refresh';

	export let pools: RecordValue[] = [];
	export let workers: RecordValue[] = [];
	export let onchanged: (message: string) => void = () => {};

	let profiles: RecordValue[] = [];
	let deployments: RecordValue[] = [];
	let profileId = '';
	let poolId = '';
	let name = '';
	let busy = false;
	let loaded = false;
	let loadError = '';
	let profilesUnavailable = false;
	let launchError = '';
	let feedback = '';

	const actions = (value: unknown) => Array.isArray(value) ? value.map(String) : [];

	$: profile = profiles.find((item) => item.profile_id === profileId);
	$: eligiblePools = profile ? pools.filter((pool) => pool.enabled
		&& (!profile.pool_id || profile.pool_id === pool.pool_id)
		&& actions(profile.actions).every((action) => actions(pool.allowed_actions).includes(action))) : [];
	$: if (!eligiblePools.some((pool) => pool.pool_id === poolId)) {
		poolId = eligiblePools.length === 1 ? String(eligiblePools[0].pool_id) : '';
	}

	function poolFull(pool: RecordValue, registered: RecordValue[]) {
		return pool.max_workers != null
			&& registered.filter((worker) => worker.pool_id === pool.pool_id).length >= Number(pool.max_workers);
	}

	function registration(deployment: RecordValue, registered: RecordValue[]) {
		const worker = registered.find((item) => item.name === deployment.name && item.pool_id === deployment.pool_id);
		if (!worker) return deployment.state === 'running' ? 'Waiting to register' : 'Awaiting start';
		return worker.state === 'offline' ? 'Offline' : worker.state === 'leased' ? 'Working' : 'Registered';
	}

	async function load() {
		try {
			const [profileList, deploymentList] = await Promise.all([api.workerDeploymentProfiles().catch((error: unknown) => {
				if (error instanceof ApiRequestError && error.status === 404) return null;
				throw error;
			}), api.workerDeployments()]);
			profilesUnavailable = profileList === null;
			profiles = profileList?.profiles ?? [];
			deployments = deploymentList.deployments;
			loadError = '';
		} catch (cause) {
			loadError = cause instanceof Error ? cause.message : 'Could not load deployment profiles.';
		} finally { loaded = true; }
	}

	async function launch(existing?: RecordValue) {
		if (busy) return;
		const pool = eligiblePools.find((item) => item.pool_id === poolId);
		if (!existing && (!name.trim() || !profileId || !pool || poolFull(pool, workers))) return;
		busy = true;
		feedback = '';
		launchError = '';
		try {
			const deployment = existing ?? await api.createWorkerDeployment({
				name: name.trim(), pool_id: poolId, profile_id: profileId
			});
			if (!existing) name = '';
			await api.startWorkerDeployment(String(deployment.deployment_id));
			feedback = `Launch requested for ${String(deployment.name)}.`;
			onchanged(feedback);
		} catch (cause) {
			launchError = cause instanceof Error ? cause.message : 'Could not start this worker.';
		} finally {
			await load();
			busy = false;
		}
	}

	async function stop(deployment: RecordValue) {
		if (busy) return;
		busy = true;
		try {
			if (!await confirmAction(`Stop ${String(deployment.name)}? Active work may need recovery. Pause new work and wait for active leases to finish if you want to drain the worker first.`, 'Stop worker')) return;
			feedback = '';
			launchError = '';
			await api.stopWorkerDeployment(String(deployment.deployment_id));
			feedback = `Stopped ${String(deployment.name)}.`;
			onchanged(feedback);
			await load();
		} catch (cause) {
			launchError = cause instanceof Error ? cause.message : 'Could not stop this worker.';
			await load();
		} finally {
			busy = false;
		}
	}

	onMount(() => {
		void load();
		return subscribeOperationalRefresh((reason) => { if (reason === 'manual' && !busy) void load(); });
	});
</script>

<section class="panel deployments">
	<div class="panel-head">
		<h2>Worker deployments</h2>
	</div>
	{#if loadError}
		<p class="deployment-error" role="alert">{loadError}</p>
		<button class="secondary small" on:click={load}>Retry</button>
	{:else if !loaded}
		<p role="status">Loading deployment profiles…</p>
	{:else if profiles.length}
		<form class="launch-form" on:submit|preventDefault={() => launch()}>
			<label>Node profile
				<select bind:value={profileId} disabled={busy} required>
					<option value="" disabled>Choose a profile</option>
					{#each profiles as option}
						<option value={String(option.profile_id)}>{option.node} · {option.profile_id}</option>
					{/each}
				</select>
			</label>
			<label>Worker pool
				<select bind:value={poolId} disabled={busy || !profile} required>
					<option value="" disabled>Choose a pool</option>
					{#each eligiblePools as option}
						<option value={String(option.pool_id)} disabled={poolFull(option, workers)}>
							{option.name}{poolFull(option, workers) ? ' · Full' : ''}
						</option>
					{/each}
				</select>
			</label>
			<label>Worker name<input bind:value={name} maxlength="120" placeholder="gpu-worker" disabled={busy} required /></label>
			<button type="submit" disabled={busy || !name.trim() || !profile || !eligiblePools.some((item) => item.pool_id === poolId && !poolFull(item, workers))}>Launch worker</button>
		</form>
		{#if profile && !eligiblePools.length}<p class="deployment-note">No enabled pool matches this profile.</p>
		{:else if eligiblePools.length && eligiblePools.every((item) => poolFull(item, workers))}<p class="deployment-note">The matching pools have reached their registration limits.</p>{/if}
	{:else}
		<p class="deployment-note">{profilesUnavailable ? 'This Orchestrator does not support launching workers from the Web GUI.' : 'No node profiles configured.'}</p>
	{/if}
	{#if launchError}<p class="deployment-error" role="alert">{launchError}</p>{/if}
	{#if feedback}<p role="status">{feedback}</p>{/if}

	{#if deployments.length}
		<div class="table-scroll">
			<table>
				<thead><tr><th>Deployment</th><th>Node profile</th><th>Pool</th><th>Process</th><th>Worker</th><th>Actions</th></tr></thead>
				<tbody>
					{#each deployments as deployment (deployment.deployment_id)}
						{@const configured = profiles.find((item) => item.profile_id === deployment.profile_id)}
						<tr>
							<td><strong>{deployment.name}</strong></td>
							<td>{configured?.node ?? deployment.profile_id}<small>{configured ? deployment.profile_id : 'Profile unavailable'}</small></td>
							<td>{pools.find((item) => item.pool_id === deployment.pool_id)?.name ?? deployment.pool_id}</td>
							<td class="process-state">{deployment.state}<small>{deployment.error ?? ''}</small></td>
							<td>{registration(deployment, workers)}</td>
							<td>
								{#if deployment.state === 'running' || deployment.desired_state === 'running'}
									<button class="secondary small" disabled={busy} aria-label={`Stop ${deployment.name}`} on:click={() => stop(deployment)}>Stop</button>
								{/if}
								{#if deployment.state !== 'running' && configured}
									<button class="secondary small" disabled={busy} aria-label={`Start ${deployment.name}`} on:click={() => launch(deployment)}>Start</button>
								{:else if deployment.state !== 'running' && deployment.desired_state !== 'running'}—{/if}
							</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	{/if}
</section>

<style>
	.launch-form { display:grid; grid-template-columns:repeat(auto-fit, minmax(min(100%, 12rem), 1fr)); gap:.75rem; align-items:end; }
	.launch-form label { display:grid; gap:.35rem; }
	.launch-form select, .launch-form input { width:100%; min-width:0; }
	.deployment-note, small { color:var(--muted); }
	.deployment-error { color:var(--danger, #a33); }
	.table-scroll { margin-top:1rem; }
	table { width:100%; }
	small { display:block; max-width:32ch; overflow-wrap:anywhere; }
	.process-state { text-transform:capitalize; }
	.process-state small { text-transform:none; }
	.deployments { padding: .65rem 0; background: transparent; border: 0; border-top: 1px solid var(--line); border-radius: 0; box-shadow: none; }
</style>
