<script lang="ts">
	import { onMount } from 'svelte';
	import TransientBanner from '$lib/TransientBanner.svelte';
	import { api, type RecordValue } from '$lib/api';
	import { type RefreshReason, publishOperationalRefresh } from '$lib/operational-refresh';
	import AppShell from '$lib/layout/AppShell.svelte';
	import { workspacePages, type WorkspacePage as Page } from '$lib/layout/navigation';
	import ModelRunsView from '$lib/models/ModelRunsView.svelte';
	import ModelComparisonView from '$lib/models/ModelComparisonView.svelte';
	import TrainingSetCatalogView from '$lib/TrainingSetCatalogView.svelte';
	import ModelConstructionView from '$lib/ModelConstructionView.svelte';
	import WorkerFleetView from '$lib/WorkerFleetView.svelte';
	import LiveDashboardView from '$lib/LiveDashboardView.svelte';
	import OperationsView from '$lib/OperationsView.svelte';
	let activePage: Page = 'models';
	let comparisonIds: string[] = [];
	let queuedDefinition: { id: string; revision: number } | null = null;
	let queuedDatasetId = '';
	let constructionView: { confirmLeave: () => Promise<boolean> } | undefined;
	let loading = true;
	let notice = '';
	let failure = '';
	let serverLogsOpen = false;
	let serverLogs: RecordValue[] = [];
	let serverLogsLoading = false;
	let serverLogsError = '';

	const pageMeta = workspacePages;
	const records = (value: unknown): RecordValue[] => Array.isArray(value) ? value as RecordValue[] : [];
	let serviceStatus = 'Connecting…';
	let serviceReady = false;

	async function refresh(reason: RefreshReason = 'manual') {
		// Page data refreshes in place on explicit request. Live monitoring has
		// its own lifecycle and never reloads the rest of the workspace.
		if (reason === 'manual') publishOperationalRefresh(reason);
		if (loading && reason !== 'initial') return;
		loading = true;
		try {
			const health = await api.health();
			serviceReady = health.database === 'ready';
			serviceStatus = serviceReady ? 'Orchestrator ready' : 'Orchestrator unavailable';
		} catch {
			serviceStatus = 'Orchestrator unavailable';
			serviceReady = false;
		} finally { loading = false; }
	}
	async function syncPageFromLocation() {
		if (typeof window === 'undefined') return;
		const page = window.location.hash.slice(1) as Page;
		if (!pageMeta.some((item) => item.id === page)) return;
		if (page !== activePage && activePage === 'construction' && !(await constructionView?.confirmLeave())) {
			window.history.replaceState(null, '', '#construction');
			return;
		}
		activePage = page;
	}
	async function navigate(page: Page) {
		if (page !== activePage && activePage === 'construction' && !(await constructionView?.confirmLeave())) return;
		activePage = page;
		if (typeof window !== 'undefined') window.history.replaceState(null, '', `#${page}`);
	}
	function compared(ids: string[]) { comparisonIds = ids; navigate('comparison'); }
	function useDraft(definitionId: string, revision: number) { queuedDefinition = { id: definitionId, revision }; navigate('queue'); }
	function useDataset(dataset: RecordValue) {
		const datasetId = String(dataset.dataset_id ?? dataset.id ?? '');
		if (datasetId) queuedDatasetId = datasetId;
		notice = '';
		navigate('queue');
	}
	function changed(message: string) { notice = message; failure = ''; }
	async function loadServerLogs() {
		serverLogsLoading = true; serverLogsError = '';
		try {
			const result = await api.serverLogs();
			serverLogs = records(result.logs);
		} catch (error) { serverLogsError = error instanceof Error ? error.message : 'Could not load server diagnostics.'; }
		finally { serverLogsLoading = false; }
	}
	function openServerLogs() { serverLogsOpen = true; void loadServerLogs(); }

	onMount(() => {
		if (window.location.hash === '#comparison') comparisonIds = new URLSearchParams(window.location.search).getAll('artifact');
		syncPageFromLocation();
		void refresh('initial');
		window.addEventListener('hashchange', syncPageFromLocation);
		window.addEventListener('popstate', syncPageFromLocation);
		return () => {
			window.removeEventListener('hashchange', syncPageFromLocation);
			window.removeEventListener('popstate', syncPageFromLocation);
		};
	});
</script>

<svelte:head><title>{pageMeta.find((page) => page.id === activePage)?.title ?? 'Workspace'} · Oracle Builder</title></svelte:head>

<AppShell {activePage} title={pageMeta.find((page) => page.id === activePage)?.title ?? 'Oracle Builder'}
	{serviceStatus} ready={serviceReady} refreshing={loading} onrefresh={['models', 'queue', 'workers'].includes(activePage) ? () => void refresh() : undefined}
	onnavigate={navigate} onlogs={activePage === 'operations' ? openServerLogs : undefined}>
			{#if failure}<TransientBanner message={failure} title="Action needed" tone="error" ondismiss={() => failure = ''} />{/if}
			{#if notice}<TransientBanner message={notice} title="Updated" tone="notice" ondismiss={() => notice = ''} />{/if}
			{#if activePage === 'models'}<ModelRunsView oncompare={compared} onfailure={(message) => failure = message} />
			{:else if activePage === 'comparison'}<ModelComparisonView artifactIds={comparisonIds} onback={() => navigate('models')} onfailure={(message) => failure = message} />
			{:else if activePage === 'datasets'}<TrainingSetCatalogView onuse={useDataset} onchanged={changed} onfailure={(message) => failure = message} />
			{:else if activePage === 'construction'}<ModelConstructionView bind:this={constructionView} onnotice={changed} onfailure={(message) => failure = message} ontrain={useDraft} />
			{:else if activePage === 'queue'}<WorkerFleetView mode="queue" preferredDefinitionId={queuedDefinition?.id ?? ''} preferredDefinitionRevision={queuedDefinition?.revision ?? 0} preferredDatasetId={queuedDatasetId} onchanged={changed} onfailure={(message) => failure = message} />
			{:else if activePage === 'workers'}<WorkerFleetView mode="workers" onchanged={changed} onfailure={(message) => failure = message} />
			{:else if activePage === 'dashboard'}<LiveDashboardView onfailure={(message) => failure = message} />
			{:else}<OperationsView onfailure={(message) => failure = message} />{/if}
</AppShell>

{#if serverLogsOpen}<div class="server-logs-backdrop" role="presentation" on:click={(event) => event.target === event.currentTarget && (serverLogsOpen = false)}><div class="server-logs-modal" role="dialog" aria-modal="true" aria-labelledby="server-logs-title" tabindex="-1"><header><div><h2 id="server-logs-title">Oracle Builder service logs</h2></div><div><button class="secondary small" disabled={serverLogsLoading} on:click={loadServerLogs}>{serverLogsLoading ? 'Refreshing…' : 'Refresh'}</button><button class="icon-button" aria-label="Close server logs" on:click={() => serverLogsOpen = false}>×</button></div></header>{#if serverLogsLoading && !serverLogs.length}<p class="empty">Loading service logs…</p>{:else if serverLogsError}<p class="server-logs-error">{serverLogsError}</p>{:else}<div class="server-log-grid">{#each serverLogs as log}<article><header><div><h3>{String(log.name ?? log.service ?? 'Service')}</h3><small>{log.available ? `${String(log.line_count ?? 0)} recent lines · ${String(log.updated_at ?? 'timestamp unavailable')}` : 'Unavailable'}</small></div><span class:available={Boolean(log.available)}>{log.available ? 'Available' : 'Unavailable'}</span></header>{#if log.available}<pre>{String(log.text ?? '') || 'No log output yet.'}</pre>{:else}<p>{String(log.message ?? 'No log file was found for this service.')}</p>{/if}</article>{/each}</div>{/if}</div></div>{/if}
