<script lang="ts">
	import { onMount, tick } from 'svelte';
	import { subscribeOperationalRefresh } from '$lib/operational-refresh';
	import { api, type RecordValue } from '$lib/api';
	import { confirmAction } from '$lib/confirm';
	import QueueActionIcon from '$lib/QueueActionIcon.svelte';
	import WorkerDeployments from '$lib/WorkerDeployments.svelte';

	export let onchanged: (message: string) => void = () => {};
	export let onfailure: (message: string) => void = () => {};
	export let mode: 'queue' | 'workers' = 'queue';
	export let preferredDefinitionId = '';
	export let preferredDefinitionRevision = 0;
	export let preferredDatasetId = '';

	let queuedRuns: RecordValue[] = [];
	let pretrainingInitializations: RecordValue[] = [];
	let pretrainingError = '';
	let pretrainingLoading = false;
	let pretrainingRequest = 0;
	let sourcePretrainingId = '';
	let originalPretrainingId = '';
	let selectedRunIds: string[] = [];
	let startAfterVerification = false;
	let queueAction = false;
	let queueActionMessage = '';
	let renamingRunId = '';
	let renamedRunName = '';
	let renameRunBusy = false;
	let renameRunError = '';
	let movingRun: RecordValue | null = null;
	let destinationPoolId = '';
	let moveError = '';
	let movePoolSelect: HTMLSelectElement;
	$: movePools = movingRun ? pools.filter((pool) => isMoveDestination(pool, movingRun?.worker_pool_id)) : [];

	function isMoveDestination(pool: RecordValue, sourcePoolId: unknown) {
		return pool.pool_id !== sourcePoolId && Boolean(pool.enabled) && actions(pool.allowed_actions).includes('train');
	}
	async function beginMove(run: RecordValue) {
		movingRun = run;
		destinationPoolId = '';
		moveError = '';
		await tick();
		movePoolSelect.focus();
	}
	async function moveRun() {
		if (queueAction || !movingRun || !destinationPoolId) return;
		queueAction = true;
		moveError = '';
		queueActionMessage = '';
		try {
			const result = await api.moveQueuedRun(String(movingRun.queued_run_id), destinationPoolId, String(movingRun.specification_id));
			const pool = movePools.find((choice) => choice.pool_id === destinationPoolId);
			queueActionMessage = `Moved ${text(result.name)} to ${text(pool?.name)}. ${result.start_authorized ? 'Training will start after verification passes.' : 'Start training after verification passes.'}`;
			movingRun = null;
			onchanged(queueActionMessage);
		} catch (error) { moveError = error instanceof Error ? error.message : 'Could not move this run.'; }
		finally { await load(); queueAction = false; }
	}
	const selectable = (run: RecordValue) => ['pending_verification', 'ready', 'needs_attention'].includes(String(run.status)) && !run.start_authorized;
	const canStartRun = (run: RecordValue) => run.status === 'ready' && run.preflight_status === 'valid' && !run.start_authorized;
	const activeJobStatuses = new Set(['queued', 'leased', 'acknowledged', 'running', 'uploading', 'publishing', 'publication_pending', 'publication_paused', 'cancel_requested', 'paused']);
	const canPauseRun = (run: RecordValue) => Boolean(run.latest_job_id) && (['publishing', 'publication_pending'].includes(String(run.latest_job_status)) || Boolean(run.latest_job_resumable) && ['queued', 'leased', 'acknowledged', 'running'].includes(String(run.latest_job_status)));
	const canResumeRun = (run: RecordValue) => Boolean(run.latest_job_id) && ['paused', 'publication_paused', 'publication_pending'].includes(String(run.latest_job_status));
	const canStopRun = (run: RecordValue) => Boolean(run.latest_job_id) && ['queued', 'leased', 'acknowledged', 'running', 'uploading', 'publishing', 'publication_pending', 'publication_paused', 'paused'].includes(String(run.latest_job_status));
	const canRestartPublication = (run: RecordValue) => Boolean(run.latest_job_id) && ['publishing', 'publication_pending', 'publication_paused'].includes(String(run.latest_job_status));
	const canRemoveRun = (run: RecordValue) => !activeJobStatuses.has(String(run.latest_job_status)) && (Boolean(run.can_edit) || Boolean(run.can_clear));
	const runStatus = (run: RecordValue) => run.waiting_for_storage ? 'Waiting for storage' : run.status === 'queued' && ['failed', 'cancelled', 'dispatch_failed', 'artifact_invalid'].includes(String(run.latest_job_status)) ? 'Previous attempt failed' : ({ pending_verification: 'Awaiting verification', verifying: 'Verifying', ready: 'Verified · ready', needs_attention: 'Needs verification', queued: 'Waiting to train', indexed: 'Complete' }[String(run.status)] ?? String(run.status).replaceAll('_', ' '));
	$: selectedRuns = queuedRuns.filter((run) => selectedRunIds.includes(String(run.queued_run_id)));
	$: displayedQueuedRuns = [...queuedRuns].sort((left, right) => {
		const priority = ['running', 'verifying', 'queued', 'waiting_for_resources', 'ready', 'pending_verification', 'needs_attention', 'failed', 'indexed'];
		const rank = (run: RecordValue) => { const index = priority.indexOf(String(run.status)); return index < 0 ? priority.length : index; };
		return rank(left) - rank(right);
	});
	$: canVerify = selectedRuns.length > 0 && selectedRuns.every(selectable);
	$: canStart = selectedRuns.length > 0 && selectedRuns.every(canStartRun);
	function toggleRun(id: string, checked: boolean) { selectedRunIds = checked ? [...selectedRunIds, id] : selectedRunIds.filter((value) => value !== id); }
	function beginRunRename(run: RecordValue) {
		renamingRunId = String(run.queued_run_id);
		renamedRunName = String(run.name ?? '');
		renameRunError = '';
	}
	async function saveRunName() {
		const name = renamedRunName.trim();
		if (!name || name.length > 240) { renameRunError = 'Enter a name between 1 and 240 characters.'; return; }
		renameRunBusy = true; renameRunError = '';
		try {
			await api.renameQueuedRun(renamingRunId, name);
			renamingRunId = '';
			await load();
			onchanged('Run name updated.');
		} catch (error) { renameRunError = error instanceof Error ? error.message : 'Could not rename this run.'; }
		finally { renameRunBusy = false; }
	}
	async function actOnSelection(action: 'verify' | 'start') {
		await actOnRuns(selectedRuns, action, startAfterVerification);
	}
	async function actOnRuns(runs: RecordValue[], action: 'verify' | 'start', startAfter = false) {
		if (!runs.length || queueAction) return;
		queueAction = true; queueActionMessage = '';
		try {
			if (action === 'verify') {
				await api.verifyQueuedRuns({ queued_run_ids: runs.map((run) => run.queued_run_id), start_after_verification: startAfter });
				queueActionMessage = startAfter ? 'Verification requested. Each passing run will start automatically.' : 'Verification requested. Passing runs will wait for you to start training.';
			} else {
				for (const poolId of new Set(runs.map((run) => String(run.worker_pool_id)))) {
					await api.authorizeQueuedRuns({ worker_pool_id: poolId, queued_run_ids: runs.filter((run) => String(run.worker_pool_id) === poolId).map((run) => run.queued_run_id) });
				}
				queueActionMessage = 'Training authorized. Runs will start when their verified worker is available.';
			}
			selectedRunIds = []; startAfterVerification = false;
			onchanged(queueActionMessage);
		} catch (error) { onfailure(error instanceof Error ? error.message : 'Queue action failed.'); }
		finally { queueAction = false; await load(); }
	}
	async function controlRun(run: RecordValue, action: 'pause' | 'resume' | 'stop_now') {
		if (queueAction || !run.latest_job_id) return;
		if (action === 'stop_now' && !await confirmAction(['publishing', 'publication_pending', 'publication_paused'].includes(String(run.latest_job_status))
			? `Stop ${text(run.name)}? The retained output archive will be discarded.` : run.status === 'verifying'
			? `Stop verification for ${text(run.name)}?`
			: `Stop ${text(run.name)}? Training progress in the current work unit may be lost.`)) return;
		queueAction = true; queueActionMessage = '';
		try {
			if (action === 'stop_now' && !run.latest_job_resumable) {
				await api.cancelJob(String(run.latest_job_id));
			} else {
				await api.issueJobCommand(String(run.latest_job_id), { action, reason: 'Requested from Queue', command_id: crypto.randomUUID() });
			}
			queueActionMessage = action === 'stop_now' ? 'Stop requested.' : action === 'pause' ? run.pause_boundary === 'self_supervised_phase' ? 'Pause requested after self-supervised pretraining finishes.' : 'Pause requested at the next safe boundary.' : 'Resume requested.';
			onchanged(queueActionMessage);
		} catch (error) { onfailure(error instanceof Error ? error.message : 'Could not control this run.'); }
		finally { queueAction = false; await load(); }
	}
	async function retryStorageBlockedRuns() {
		if (queueAction) return;
		queueAction = true;
		queueActionMessage = '';
		try {
			const { jobs } = await api.storageRetryCandidates();
			if (!jobs.length) {
				queueActionMessage = 'No failed runs are eligible for a storage retry.';
				return;
			}
			const batch = jobs.slice(0, 100);
			const names = batch.map((job) => `${job.name} (epoch ${job.completed_epoch})`).join(', ');
			if (!await confirmAction(`Retry ${batch.length} storage-blocked runs from their committed checkpoints? ${names}`)) return;
			const { results } = await api.retryStorageBlockedJobs(batch.map((job) => job.job_id));
			const rejected = results.filter((result) => result.status === 'rejected');
			queueActionMessage = `Recovery accepted for ${results.length - rejected.length} runs.`;
			if (rejected.length) {
				onfailure(rejected.map((result) => `${batch.find((job) => job.job_id === result.job_id)?.name}: ${result.reason}`).join(' '));
			}
			onchanged(queueActionMessage);
		} catch (error) {
			onfailure(error instanceof Error ? error.message : 'Could not retry storage-blocked runs.');
		} finally {
			queueAction = false;
			await load();
		}
	}
	async function restartFailedRun(run: RecordValue) {
		if (queueAction || !run.can_restart || !run.latest_job_id) return;
		const finalization = run.restart_phase === 'finalize';
		if (!await confirmAction(finalization
			? `Retry finalization for ${text(run.name)} from the committed training checkpoint? Training epochs will not run again.`
			: `Restart ${text(run.name)} from committed epoch ${text(run.restart_epoch, '0')}? The failed unit will run again.`)) return;
		queueAction = true; queueActionMessage = '';
		try {
			const result = await api.restartFailedJob(String(run.latest_job_id));
			queueActionMessage = ['completed', 'indexed'].includes(String(result.job.status))
				? 'Published output was recovered; this unit did not need to run again.'
				: finalization ? 'Finalization queued from the committed training checkpoint.' : 'Failed unit queued from its last committed checkpoint.';
			onchanged(queueActionMessage);
		} catch (error) { onfailure(error instanceof Error ? error.message : 'Could not restart this unit.'); }
		finally { queueAction = false; await load(); }
	}
	async function restartPublication(run: RecordValue) {
		if (queueAction || !canRestartPublication(run)) return;
		if (!await confirmAction(`Restart ${text(run.name)}? The retained output archive will be discarded and this unit will run again from its committed checkpoint.`)) return;
		queueAction = true; queueActionMessage = '';
		try {
			await api.issueJobCommand(String(run.latest_job_id), { action: 'restart', reason: 'Requested from Queue after publication failure', command_id: crypto.randomUUID() });
			queueActionMessage = 'Unit queued again from its last committed checkpoint.';
			onchanged(queueActionMessage);
		} catch (error) { onfailure(error instanceof Error ? error.message : 'Could not restart publication unit.'); }
		finally { queueAction = false; await load(); }
	}
	async function removeRun(run: RecordValue) {
		if (queueAction || !canRemoveRun(run) || !await confirmAction(`Remove ${text(run.name)} from the queue? Its execution history will be retained.`)) return;
		queueAction = true; queueActionMessage = '';
		try {
			const id = String(run.queued_run_id);
			if (['pending_verification', 'ready', 'needs_attention'].includes(String(run.status))) await api.cancelQueuedRun(id);
			await api.clearQueuedRun(id);
			selectedRunIds = selectedRunIds.filter((selected) => selected !== id);
			queueActionMessage = 'Run removed from the queue. Its execution history remains available.';
			onchanged(queueActionMessage);
		} catch (error) { onfailure(error instanceof Error ? error.message : 'Could not remove this run.'); }
		finally { queueAction = false; await load(); }
	}
	let pools: RecordValue[] = [];
	let fleetAction = '';
	let fleetFeedback = '';
	let fleetError = '';

	const acceptsWork = (row: RecordValue) => row.accepting_work !== false && row.accepting_work !== 0;

	async function setAdmission(scope: 'pool' | 'worker', row: RecordValue) {
		if (fleetAction) return;
		const id = String(scope === 'pool' ? row.pool_id : row.worker_id);
		const acceptingWork = !acceptsWork(row);
		fleetAction = id;
		fleetFeedback = '';
		fleetError = '';
		try {
			if (scope === 'pool') {
				const result = await api.setWorkerPoolAdmission(id, acceptingWork);
				pools = pools.map((pool) => String(pool.pool_id) === id ? { ...pool, ...result } : pool);
			} else {
				const result = await api.setWorkerAdmission(id, acceptingWork);
				workers = workers.map((worker) => String(worker.worker_id) === id ? { ...worker, ...result } : worker);
			}
			fleetFeedback = `${text(row.name)} ${acceptingWork ? 'can accept new work' : 'is paused for new work'}.`;
		} catch (cause) {
			fleetError = cause instanceof Error ? cause.message : 'Could not update work admission.';
		} finally { fleetAction = ''; }
	}
	let workers: RecordValue[] = [];
	let showPastWorkers = false;
	let showPastPools = true;
	let showOtherPoolChoices = false;
	const leasePageSize = 10;
	let leases: RecordValue[] = [];
	let leaseOffset = 0;
	let definitions: RecordValue[] = [];
	let selectedDefinitionDetail: RecordValue | null = null;
	let selectedDefinitionRequest = '';
	let definitionLoading = false;
	let definitionError = '';
	let datasets: RecordValue[] = [];
	let loading = false;
	let loaded = false;
	let loadError = '';
	let showRunForm = Boolean(preferredDatasetId || preferredDefinitionId);
	let appliedDatasetId = '';
	let appliedDefinitionKey = '';
	let creating = false;
	let showCreate = false;
	let poolName = '';
	let allowedActions = 'train';
	let maxWorkers = '';
	let issuedJoinToken = '';
	let selectedPoolId = '';
	let enqueuing = false;
	let queueName = '';
	let editingRunId = '';
	let editingDefinitionName = '';
	let editingOriginalDefinitionId = '';
	let editingRevision = 0;
	let useLatestRevision = false;
	let editingPoolNotice = '';
	let selectedDefinitionId = '';
	let pinnedDefinitionRevision = 0;
	let selectedDatasetId = '';
	let batchSizeMode: 'manual' | 'auto' = 'manual';
	let batchSize = 16;
	let maximumBatchSize = 256;
	let epochs = 10;
	let sslEpochs = 10;
	let gpuCount = 0;
	let queueFeedback: { state: 'working' | 'success' | 'error'; message: string; queueId?: string } | null = null;

	const records = (value: unknown): RecordValue[] => Array.isArray(value) ? value as RecordValue[] : [];
	const object = (value: unknown): RecordValue => value && typeof value === 'object' && !Array.isArray(value) ? value as RecordValue : {};
	const text = (value: unknown, fallback = '—') => value === undefined || value === null || value === '' ? fallback : String(value);
	const actions = (value: unknown): string[] => Array.isArray(value) ? value.map(String) : [];
	const output = (lease: RecordValue) => object(lease.output_ref);
	const isActive = (lease: RecordValue) => ['active', 'acknowledged', 'uploading'].includes(String(lease.status));
	const gpuCapacity = (worker: RecordValue) => {
		const ids = object(worker.capabilities).gpu_ids;
		return Array.isArray(ids) ? ids.length : 0;
	};
	const isCurrentWorker = (worker: RecordValue) => {
		const seen = Date.parse(String(worker.last_seen_at ?? ''));
		return worker.state !== 'offline' && worker.state !== 'disabled' && Number.isFinite(seen) && Date.now() - seen < 60_000;
	};
	const preferredPoolId = () => String(workers.find((worker) => isCurrentWorker(worker) && worker.state === 'idle' && actions(object(worker.capabilities).actions).includes('train'))?.pool_id
		?? workers.find((worker) => isCurrentWorker(worker) && actions(object(worker.capabilities).actions).includes('train'))?.pool_id
		?? pools[0]?.pool_id ?? '');
	const hasRecentCompatibleWorker = (run: RecordValue) => workers.some((worker) => {
		const seen = Date.parse(String(worker.last_seen_at ?? ''));
		const capabilities = object(worker.capabilities);
		return isCurrentWorker(worker) && acceptsWork(worker) && String(worker.pool_id) === String(run.worker_pool_id)
			&& Number.isFinite(seen) && Date.now() - seen < 90_000
			&& actions(capabilities.actions).includes('train')
			&& capabilities.training_verification_v1 === true
			&& capabilities.work_unit_v2 === true
			&& gpuCapacity(worker) >= Number(object(run.resources).gpu_count ?? 0);
	});
	const verificationWaitMessage = (run: RecordValue) => pools.some((pool) => pool.pool_id === run.worker_pool_id && !acceptsWork(pool))
		? 'This pool is paused. Verification will wait until the pool resumes.'
		: hasRecentCompatibleWorker(run)
		? 'Waiting for or checking on a verification-capable worker.'
		: `No active compatible worker in ${text(pools.find((pool) => String(pool.pool_id) === String(run.worker_pool_id))?.name, 'this pool')}. Restart a worker in this pool to continue verification.`;
	const workerSummary = (worker: RecordValue) => {
		const capabilities = object(worker.capabilities);
		const supported = actions(capabilities.actions).join(', ') || 'no actions';
		const gpuText = `${gpuCapacity(worker)} GPU${gpuCapacity(worker) === 1 ? '' : 's'}`;
		const cpu = typeof capabilities.cpu_capacity === 'number' ? ` · ${capabilities.cpu_capacity} CPU` : '';
		return `${supported} · ${gpuText}${cpu}`;
	};
	$: visibleLeases = leases.slice(leaseOffset, leaseOffset + leasePageSize);
	$: activeLeases = leases.filter(isActive);
	$: publishedOutputs = leases.filter((lease) => Object.keys(output(lease)).length > 0);
	$: activeWorkers = workers.filter(isCurrentWorker);
	$: pastWorkers = workers.filter((worker) => !isCurrentWorker(worker));
	$: displayedWorkers = showPastWorkers ? workers : activeWorkers;
	$: currentPoolIds = new Set([
		...activeWorkers.map((worker) => String(worker.pool_id)),
		...pools.filter((pool) => !acceptsWork(pool)).map((pool) => String(pool.pool_id)),
		...queuedRuns.filter((run) => ['pending_verification', 'verifying', 'ready', 'queued', 'running', 'paused', 'waiting_for_resources'].includes(String(run.status))).map((run) => String(run.worker_pool_id))
	]);
	$: currentPools = pools.filter((pool) => currentPoolIds.has(String(pool.pool_id)));
	$: pastPools = pools.filter((pool) => !currentPoolIds.has(String(pool.pool_id)));
	$: displayedPools = showPastPools ? pools : currentPools;
	$: availableWorkers = activeWorkers.filter((worker) => acceptsWork(worker) && pools.some((pool) => pool.pool_id === worker.pool_id && acceptsWork(pool) && pool.enabled));
	$: queuePools = [...pools].sort((left, right) => {
		const rank = (pool: RecordValue) => activeWorkers.some((worker) => String(worker.pool_id) === String(pool.pool_id)) ? 2 : currentPoolIds.has(String(pool.pool_id)) ? 1 : 0;
		return rank(right) - rank(left);
	});
	$: visibleQueuePools = queuePools.filter((pool) => showOtherPoolChoices || String(pool.pool_id) === selectedPoolId || activeWorkers.some((worker) => String(worker.pool_id) === String(pool.pool_id) && actions(object(worker.capabilities).actions).includes('train')));
	$: hiddenPoolChoiceCount = queuePools.length - visibleQueuePools.length;
	const workersForPool = (poolId: unknown) => activeWorkers.filter((worker) => String(worker.pool_id) === String(poolId));
	$: workerCountFor = (poolId: unknown) => activeWorkers.filter((worker) => String(worker.pool_id) === String(poolId)).length;
	$: selectedPool = pools.find((pool) => String(pool.pool_id) === selectedPoolId);
	$: selectedDefinition = definitions.find((definition) => String(definition.definition_id) === selectedDefinitionId);
	$: selectedDefinitionConfig = object(selectedDefinitionDetail?.config ?? selectedDefinition?.config);
	$: selectedTask = String(object(selectedDefinitionConfig.run).task ?? selectedDefinition?.task ?? 'classification');
	$: sslEnabled = Boolean(object(selectedDefinitionConfig.self_supervised).enabled);
	$: sslOnly = selectedTask === 'embedding';
	$: canSelectPretraining = sslEnabled && ['classification', 'segmentation'].includes(selectedTask);
	$: selectedPoolWorkers = workers.filter((worker) => String(worker.pool_id) === selectedPoolId);
	$: poolAllowsTraining = selectedPool?.enabled !== false && actions(selectedPool?.allowed_actions).includes('train');
	$: trainingWorkers = selectedPoolWorkers.filter((worker) => isCurrentWorker(worker) && acceptsWork(worker) && actions(object(worker.capabilities).actions).includes('train'));
	$: gpuWorkers = trainingWorkers.filter((worker) => gpuCapacity(worker) >= gpuCount && object(worker.capabilities).training_verification_v1 === true && object(worker.capabilities).work_unit_v2 === true);
	$: selectedWorkerMessage = !selectedPool
		? 'Choose a worker pool.'
		: !acceptsWork(selectedPool)
			? 'This pool is paused. Queued work will wait until it resumes.'
		: !poolAllowsTraining
			? 'This pool does not allow training work. Choose a pool whose allowed actions include train.'
			: !trainingWorkers.length
				? 'No currently reporting worker in this pool advertises training. You may queue work now; it will wait for one.'
				: !trainingWorkers.some((worker) => object(worker.capabilities).training_verification_v1 === true)
					? 'Restart training workers with the updated Oracle Builder to enable verification.'
				: gpuCount > 0 && !gpuWorkers.length
					? `No registered training worker in this pool currently advertises ${gpuCount} GPU${gpuCount === 1 ? '' : 's'}. The job can be queued, but cannot start until compatible capacity registers.`
					: `${gpuWorkers.length} compatible worker${gpuWorkers.length === 1 ? '' : 's'} can claim this run when idle.`;
	$: chosenDefinitionRevision = editingRunId && selectedDefinitionId === editingOriginalDefinitionId && !useLatestRevision ? editingRevision : pinnedDefinitionRevision || Number(selectedDefinition?.revision);
    $: definitionKey = `${selectedDefinitionId}:${chosenDefinitionRevision}`;
    async function loadQueueDefinition(id: string, revision: number, key: string) {
        selectedDefinitionRequest = key;
        selectedDefinitionDetail = null;
        definitionLoading = true;
        definitionError = '';
        try {
            const result = await api.modelDefinition(id, revision);
            if (selectedDefinitionRequest === key) selectedDefinitionDetail = result;
        } catch (cause) {
            if (selectedDefinitionRequest === key) definitionError = cause instanceof Error ? cause.message : 'Could not load selected definition.';
        } finally { if (selectedDefinitionRequest === key) definitionLoading = false; }
    }
    $: if (selectedDefinitionId && selectedDefinitionRequest !== definitionKey) void loadQueueDefinition(selectedDefinitionId, chosenDefinitionRevision, definitionKey);


	async function load() {
		if (loading || fleetAction) return;
		loading = true;
		loadError = '';
		if (mode === 'queue' && !loaded) void loadPretrainingInitializations();
		try {
			const [poolResult, workerResult, leaseResult, definitionResult, datasetResult, queueResult] = await Promise.all([
				api.workerPools(), api.registeredWorkers(), api.workerLeases(),
				mode === 'queue' ? api.modelDefinitions() : Promise.resolve({ definitions: [] }),
				mode === 'queue' ? api.datasets() : Promise.resolve({ datasets: [] }), api.queuedRuns()
			]);
			queuedRuns = records(queueResult.queued_runs);
			selectedRunIds = selectedRunIds.filter((id) => queuedRuns.some((run) => String(run.queued_run_id) === id && selectable(run)));
			pools = records(poolResult.pools);
			workers = records(workerResult.workers);
			leases = records(leaseResult.leases);
			leaseOffset = Math.min(leaseOffset, Math.max(0, Math.ceil(leases.length / leasePageSize) - 1) * leasePageSize);
			definitions = records(definitionResult.definitions);
			datasets = records(datasetResult.datasets).filter((dataset) => String(dataset.lifecycle) === 'frozen');
			const preferredDefinitionKey = `${preferredDefinitionId}:${preferredDefinitionRevision}`;
			if (!editingRunId && preferredDefinitionId && appliedDefinitionKey !== preferredDefinitionKey && definitions.some((definition) => String(definition.definition_id) === preferredDefinitionId)) {
				selectedDefinitionId = preferredDefinitionId;
				pinnedDefinitionRevision = preferredDefinitionRevision;
				appliedDefinitionKey = preferredDefinitionKey;
				showRunForm = true;
			}
			if (!editingRunId && preferredDatasetId && appliedDatasetId !== preferredDatasetId && datasets.some((dataset) => String(dataset.dataset_id) === preferredDatasetId)) {
				selectedDatasetId = preferredDatasetId;
				appliedDatasetId = preferredDatasetId;
				showRunForm = true;
			}
			if (!selectedPoolId && pools[0]) selectedPoolId = preferredPoolId();
			if (!selectedDefinitionId && definitions[0]) selectedDefinitionId = String(definitions[0].definition_id);
			if (!selectedDatasetId && datasets[0]) selectedDatasetId = String(datasets[0].dataset_id);
			loaded = true;
		} catch (error) {
			loadError = error instanceof Error ? error.message : 'Could not load fleet state.';
		} finally { loading = false; }
	}

	async function loadPretrainingInitializations() {
		const request = ++pretrainingRequest;
		pretrainingLoading = true;
		try {
			const result = await api.pretrainingInitializations();
			if (request !== pretrainingRequest) return;
			pretrainingInitializations = records(result.initializations);
			pretrainingError = '';
		} catch (error) {
			if (request === pretrainingRequest) pretrainingError = error instanceof Error ? error.message : 'Could not load pretraining results.';
		} finally { if (request === pretrainingRequest) pretrainingLoading = false; }
	}

	async function queueDefinition() {
		if (!selectedDefinitionId || !selectedDatasetId || !selectedPoolId || !queueName.trim() || definitionLoading || definitionError || !selectedDefinitionDetail) return;
		if (!poolAllowsTraining) {
			const message = 'Choose a worker pool that permits the train action before queueing training work.';
			queueFeedback = { state: 'error', message };
			onfailure(message);
			return;
		}
		if ((batchSizeMode === 'manual' && (!Number.isInteger(batchSize) || batchSize < 1))
			|| (batchSizeMode === 'auto' && (!Number.isInteger(maximumBatchSize) || maximumBatchSize < 1))
			|| (!sslOnly && (!Number.isInteger(epochs) || epochs < 1)) || (sslEnabled && !sourcePretrainingId && (!Number.isInteger(sslEpochs) || sslEpochs < 1)) || !Number.isInteger(gpuCount) || gpuCount < 0) {
			onfailure('Batch settings and epochs must be positive whole numbers; GPU count cannot be negative.');
			return;
		}
		enqueuing = true;
		queueFeedback = { state: 'working', message: editingRunId ? 'Saving an updated queued run…' : 'Adding the definition and frozen input to the queue…' };
		try {
			const payload = {
				name: queueName.trim(), dataset_id: selectedDatasetId, worker_pool_id: selectedPoolId,
				resources: { gpu_count: gpuCount }, batch_size_mode: batchSizeMode, ...(!sslOnly ? { epochs } : {}), ...(sslEnabled && !sourcePretrainingId ? { ssl_epochs: sslEpochs } : {}),
				...(editingRunId ? { definition_id: selectedDefinitionId, definition_revision: chosenDefinitionRevision } : { revision: chosenDefinitionRevision }),
				...(batchSizeMode === 'manual' ? { batch_size: batchSize } : { maximum_batch_size: maximumBatchSize }),
				...(sourcePretrainingId ? { initialization: { mode: 'pretraining', source_artifact_id: sourcePretrainingId } } : editingRunId && originalPretrainingId ? { initialization: { mode: 'scratch' } } : {})
			};
			const queued = editingRunId ? await api.replaceQueuedRun(editingRunId, payload) : await api.queueDefinition(selectedDefinitionId, payload);
			const queueId = text(queued.queued_run_id, '');
			if (!queueId) throw new Error('The Orchestrator did not return the durable queued-run id.');
			const successMessage = editingRunId ? 'Updated run is queued. Select it below to verify before training.' : 'Added to the queue. Select this run below to verify it before training.';
			selectedRunIds = [...selectedRunIds, queueId];
			if (editingRunId) cancelEdit(); else queueName = '';
			queueFeedback = { state: 'success', queueId, message: successMessage };
			await load();
		} catch (error) {
			const message = error instanceof Error ? error.message : 'Could not add the training run to the queue.';
			queueFeedback = { state: 'error', message };
			onfailure(message);
		}
		finally { enqueuing = false; }
	}

	function cancelEdit() {
		editingRunId = ''; editingDefinitionName = ''; editingOriginalDefinitionId = ''; editingRevision = 0; useLatestRevision = false; editingPoolNotice = '';
		queueName = ''; queueFeedback = null; sourcePretrainingId = ''; originalPretrainingId = '';
		selectedDefinitionId = String(definitions[0]?.definition_id ?? ''); pinnedDefinitionRevision = 0;
		selectedDatasetId = String(datasets[0]?.dataset_id ?? '');
		selectedPoolId = preferredPoolId();
		batchSizeMode = 'manual'; batchSize = 16; maximumBatchSize = 256; epochs = 10; sslEpochs = 10; gpuCount = 0;
	}

	function editRun(run: RecordValue) {
		editingRunId = String(run.queued_run_id);
		editingDefinitionName = `${text(run.definition_name)} · rev ${text(run.definition_revision)}`;
		editingOriginalDefinitionId = String(run.definition_id);
		editingRevision = Number(run.definition_revision);
		useLatestRevision = false;
		queueName = String(run.name ?? '');
		sourcePretrainingId = object(run.initialization).mode === 'pretraining' ? String(object(run.initialization).source_artifact_id ?? '') : '';
		originalPretrainingId = sourcePretrainingId;
		selectedDefinitionId = String(run.definition_id); pinnedDefinitionRevision = 0;
		selectedDatasetId = String(run.dataset_id);
		gpuCount = Number(object(run.resources).gpu_count ?? 0);
		const compatible = (pool: RecordValue) => pool.enabled !== false && actions(pool.allowed_actions).includes('train') && workers.some((worker) => String(worker.pool_id) === String(pool.pool_id) && isCurrentWorker(worker) && actions(object(worker.capabilities).actions).includes('train') && object(worker.capabilities).training_verification_v1 === true && object(worker.capabilities).work_unit_v2 === true && gpuCapacity(worker) >= gpuCount);
		const originalPool = pools.find((pool) => String(pool.pool_id) === String(run.worker_pool_id));
		const chosenPool = originalPool && compatible(originalPool) ? originalPool : pools.find(compatible) ?? originalPool;
		selectedPoolId = String(chosenPool?.pool_id ?? run.worker_pool_id);
		editingPoolNotice = originalPool && chosenPool && originalPool.pool_id !== chosenPool.pool_id ? `The original pool has no compatible verifier. Selected ${text(chosenPool.name)}; review this choice before saving.` : '';
		const policy = object(object(run.batch_execution).requested_policy ?? run.batch_execution);
		batchSizeMode = policy.mode === 'auto' ? 'auto' : 'manual';
		batchSize = Number(policy.batch_size ?? run.batch_size ?? 16);
		maximumBatchSize = Number(policy.maximum_batch_size ?? 256);
		epochs = Number(run.epochs ?? policy.epochs ?? 10); sslEpochs = Number(run.ssl_epochs ?? policy.ssl_epochs ?? object(run.self_supervised).epochs ?? 10);
		queueFeedback = null;
		showRunForm = true;
		void tick().then(() => document.getElementById('queue-run-form')?.scrollIntoView({ block: 'start' }));
	}

	async function createPool() {
		const parsedActions = allowedActions.split(',').map((action) => action.trim()).filter(Boolean);
		const parsedMax = maxWorkers.trim() ? Number(maxWorkers) : undefined;
		if (!poolName.trim() || !parsedActions.length || (parsedMax !== undefined && (!Number.isInteger(parsedMax) || parsedMax < 1))) {
			onfailure('Enter a pool name, at least one supported action, and an optional whole-number worker limit.');
			return;
		}
		creating = true; issuedJoinToken = '';
		try {
			const created = await api.createWorkerPool({ name: poolName.trim(), allowed_actions: parsedActions, ...(parsedMax !== undefined ? { max_workers: parsedMax } : {}) });
			issuedJoinToken = text(created.registration_token, '');
			poolName = ''; allowedActions = 'train'; maxWorkers = ''; showCreate = false;
			await load();
			onchanged(`Created pull-worker pool ${text(created.name)}. Save its join token now; it will not be shown again.`);
		} catch (error) { onfailure(error instanceof Error ? error.message : 'Could not create the worker pool.'); }
		finally { creating = false; }
	}

	onMount(() => {
		void load();
		return subscribeOperationalRefresh((reason) => { if (reason === 'manual') void load(); });
	});
</script>

{#if mode === 'workers'}
	<div class="fleet-actions">
		<button class="secondary small" aria-expanded={showCreate} on:click={() => showCreate = !showCreate}>{showCreate ? 'Close pool form' : 'Create pool'}</button>
	</div>
{/if}
{#if loadError}<p class="inline-error" role="alert">{loadError}</p>{/if}

{#if mode === 'workers' && issuedJoinToken}
	<section class="fleet-token" role="status"><strong>Pool join token — save it now</strong><code>{issuedJoinToken}</code><p>Give this token only to the deployment process that will run <code>oracle-worker pull</code>. It cannot be retrieved later.</p><button class="quiet-button small" on:click={() => issuedJoinToken = ''}>I saved it</button></section>
{/if}

{#if mode === 'workers' && showCreate}
	<section class="panel fleet-create"><div class="panel-head"><div><h2>Create a worker pool</h2><p>Pool actions are an allowlist enforced before a worker can lease a work unit.</p></div></div><div class="fleet-form"><label>Name<input bind:value={poolName} placeholder="e.g. GPU training workers" /></label><label>Allowed actions<input bind:value={allowedActions} placeholder="e.g. train" /><small>Comma-separated supported WorkUnit actions.</small></label><label>Maximum workers (optional)<input type="number" min="1" bind:value={maxWorkers} placeholder="No limit" /></label></div><div class="row-actions"><button disabled={creating} on:click={createPool}>{creating ? 'Creating…' : 'Create pool'}</button></div></section>
{/if}

{#if mode === 'queue'}
	<details id="queue-run-form" class="fleet-enqueue" bind:open={showRunForm}>
		<summary>{editingRunId ? 'Edit training run' : 'New training run'}</summary>
		{#if editingRunId}
			<p>Saving creates a new run and archives this entry. Verify the new run before starting.</p>
			<button class="secondary small" disabled={enqueuing} on:click={cancelEdit}>Cancel edit</button>
		{/if}
		{#if editingPoolNotice}<p class="queue-result" role="status">{editingPoolNotice}</p>{/if}
		{#if pools.length && definitions.length && datasets.length}
		<div class="fleet-form run-form"><label>Run name<input bind:value={queueName} placeholder="e.g. resnet18-isiisnet-1epoch" /></label><label>Definition<select bind:value={selectedDefinitionId}>{#each definitions as definition}<option value={String(definition.definition_id)}>{text(definition.name)} · rev {editingRunId && String(definition.definition_id) === editingOriginalDefinitionId && !useLatestRevision ? editingRevision : text(definition.revision)}</option>{/each}</select>{#if editingRunId}<small>Original: {editingDefinitionName}. Changing definitions creates a new sealed run.</small>{#if selectedDefinitionId === editingOriginalDefinitionId && Number(definitions.find((definition) => String(definition.definition_id) === selectedDefinitionId)?.revision) !== editingRevision}<small class="latest-revision"><input type="checkbox" bind:checked={useLatestRevision} /> Use latest revision</small>{/if}{/if}</label><label>Frozen dataset<select bind:value={selectedDatasetId}>{#each datasets as dataset}<option value={String(dataset.dataset_id)}>{text(dataset.name)}</option>{/each}</select></label><label>GPUs required<input type="number" min="0" bind:value={gpuCount} /><small>Use 0 for CPU-only work.</small></label><label>Batch sizing<select bind:value={batchSizeMode}><option value="manual">Set manually</option><option value="auto">Automatically calibrate on worker</option></select><small>{batchSizeMode === 'auto' ? 'Verification tests safe sizes on a compatible worker.' : 'Use a known-safe batch size.'}</small></label>{#if batchSizeMode === 'manual'}<label>Batch size<input type="number" min="1" bind:value={batchSize} /></label>{:else}<label>Maximum batch size<input type="number" min="1" bind:value={maximumBatchSize} /><small>Calibration chooses a conservative safe size at or below this limit.</small></label>{/if}{#if sslEnabled && !sourcePretrainingId}<label>SSL epochs<input type="number" min="1" bind:value={sslEpochs} /></label>{/if}{#if !sslOnly}<label>Supervised epochs<input type="number" min="1" bind:value={epochs} /></label>{/if}</div>
		{#if canSelectPretraining || sourcePretrainingId}
		<fieldset class="execution-target">
			<legend>Supervised initialization</legend>
			<label>Pretraining result<select bind:value={sourcePretrainingId} disabled={pretrainingLoading}><option value="">Use definition settings</option>{#if sourcePretrainingId && !pretrainingInitializations.some((result) => String(result.artifact_id) === sourcePretrainingId)}<option value={sourcePretrainingId} disabled>Unavailable: {sourcePretrainingId}</option>{/if}{#each pretrainingInitializations as result}<option value={String(result.artifact_id)} disabled={Boolean(pretrainingError) || result.status !== 'recorded'}>{text(result.name, text(result.artifact_id))} · {text(result.dataset_name, text(object(result.dataset_ref).artifact_id))} · {text(result.method)} · {text(result.status, 'cataloged')}</option>{/each}</select></label>
			{#if !canSelectPretraining}<p class="inline-error">This definition cannot use a pretraining result. Choose an SSL-enabled classification or segmentation definition, or clear the selection.</p>{/if}
			{#if pretrainingLoading}<p role="status">Loading pretraining results…</p>{:else if pretrainingError}<p class="inline-error" role="alert">Could not load pretraining results: {pretrainingError}</p>{:else if !pretrainingInitializations.length}<p>No pretraining results are cataloged yet.</p>{/if}
			{#if sourcePretrainingId}
				{@const source = pretrainingInitializations.find((result) => String(result.artifact_id) === sourcePretrainingId)}
				{#if source}<p><strong>{text(source.name, text(source.artifact_id))}</strong> · Dataset: {text(source.dataset_name, text(object(source.dataset_ref).artifact_id))} · Task: {text(source.task)} · Architecture: {text(source.architecture)} · Method: {text(source.method)}</p><p>Status: {text(source.status, 'cataloged')} · Artifact: <code>{text(source.artifact_id)}</code> · Run: <code>{text(source.run_id)}</code> · Initialization job: <code>{text(source.source_job_id)}</code> · Published: {text(source.published_at)}</p><details><summary>Pretraining provenance</summary><pre>{JSON.stringify(source, null, 2)}</pre></details>{:else}<p class="inline-error">The selected pretraining result is unavailable in the catalog. Choose another result or clear the selection.</p>{/if}
			{/if}
		</fieldset>
		{/if}
		<fieldset class="execution-target">
			<legend>Worker pool</legend>
			<div class="pool-choices">
				{#each visibleQueuePools as pool}
					{@const poolWorkers = workersForPool(pool.pool_id)}
					<label class:selected={selectedPoolId === String(pool.pool_id)} class:unavailable={!poolWorkers.length}>
						<input type="radio" name="queue-worker-pool" value={String(pool.pool_id)} bind:group={selectedPoolId} disabled={pool.enabled === false || !actions(pool.allowed_actions).includes('train')} />
						<span><strong>{text(pool.name)}</strong><small>{poolWorkers.length ? `${poolWorkers.length} current worker${poolWorkers.length === 1 ? '' : 's'}` : 'No current worker — verification will wait'}</small></span>
					</label>
				{/each}
			</div>
			{#if hiddenPoolChoiceCount || showOtherPoolChoices}<button type="button" class="secondary small" on:click={() => showOtherPoolChoices = !showOtherPoolChoices}>{showOtherPoolChoices ? 'Hide other pools' : `Show ${hiddenPoolChoiceCount} other pool${hiddenPoolChoiceCount === 1 ? '' : 's'}`}</button>{/if}
		</fieldset>
		<div class:warning={!poolAllowsTraining || (gpuCount > 0 && trainingWorkers.length > 0 && !gpuWorkers.length)} class="capacity-guidance" role="status"><span>{selectedWorkerMessage}</span></div>{#if sslEnabled}<p class="epoch-summary">Total planned epochs: {sourcePretrainingId ? epochs : sslOnly ? sslEpochs : sslEpochs + epochs}</p>{/if}{#if definitionLoading}<p role="status">Loading selected definition and SSL settings…</p>{/if}{#if definitionError}<p class="inline-error" role="alert">{definitionError}</p>{/if}{#if sslOnly && !sslEnabled}<p class="inline-error">Enable self-supervised learning in this embedding definition before queueing it.</p>{/if}<div class="enqueue-action"><button disabled={enqueuing || definitionLoading || Boolean(definitionError) || !selectedDefinitionDetail || (sslOnly && !sslEnabled) || !queueName.trim() || !poolAllowsTraining || (Boolean(sourcePretrainingId) && (!canSelectPretraining || pretrainingLoading || Boolean(pretrainingError) || !pretrainingInitializations.some((result) => String(result.artifact_id) === sourcePretrainingId && result.status === 'recorded')))} on:click={queueDefinition}>{enqueuing ? 'Saving…' : editingRunId ? 'Save updated run' : 'Add to queue'}</button></div>{#if queueFeedback}<div class:success={queueFeedback.state === 'success'} class:error={queueFeedback.state === 'error'} class:working={queueFeedback.state === 'working'} class="queue-feedback" role={queueFeedback.state === 'error' ? 'alert' : 'status'}><strong>{queueFeedback.state === 'working' ? 'Preparing portable work' : queueFeedback.state === 'success' ? 'Training run queued' : 'Could not queue training run'}</strong><span>{queueFeedback.message}</span>{#if queueFeedback.queueId}<small>Queued run: <code>{queueFeedback.queueId}</code></small>{/if}</div>{/if}{:else}<p class="empty">Before queueing: create a worker pool in Workers, save a versioned definition, and freeze a dataset revision.</p>{/if}</details>
{/if}

{#if mode === 'queue'}
<section class="panel queue-workflow">
	<div class="panel-head"><h2>Training runs</h2><span>{loaded ? queuedRuns.length : '—'} runs</span></div>
	<div class="queue-toolbar">
		<span>{selectedRuns.length} selected</span>
		<label class="verify-start"><input type="checkbox" bind:checked={startAfterVerification} disabled={queueAction} /> Start training after successful verification</label>
		<button class="secondary" disabled={queueAction || !canVerify} on:click={() => actOnSelection('verify')}>{startAfterVerification ? 'Verify & start selected' : 'Verify selected'}</button>
		<button disabled={queueAction || !canStart} on:click={() => actOnSelection('start')}>Start selected</button>
		<button class="secondary" disabled={queueAction} on:click={retryStorageBlockedRuns}>Retry storage-blocked runs</button>
	</div>
	{#if queueActionMessage}<p class="queue-result" role="status">{queueActionMessage}</p>{/if}
	{#if movingRun}
		<form class="queue-move-form" on:submit|preventDefault={moveRun}>
			<strong>Move {text(movingRun.name)}</strong>
			<label>Destination pool
				<select bind:this={movePoolSelect} bind:value={destinationPoolId} disabled={queueAction} required>
					<option value="" disabled>Choose a pool</option>
					{#each movePools as pool}<option value={String(pool.pool_id)}>{text(pool.name)}</option>{/each}
				</select>
			</label>
			<small>{movingRun.start_authorized ? 'Training will start once verification passes on the destination.' : 'The destination will verify the run before you can start training.'}</small>
			{#if actions(object(movingRun.resources).gpu_ids).length}<small>This run requires GPU {actions(object(movingRun.resources).gpu_ids).join(', ')} in the destination pool.</small>{/if}
			{#if moveError}<p class="inline-error" role="alert">{moveError}</p>{/if}
			<div class="queue-row-actions">
				<button type="submit" disabled={queueAction || !destinationPoolId}>{queueAction ? 'Moving…' : 'Move run'}</button>
				<button class="secondary" type="button" disabled={queueAction} on:click={() => movingRun = null}>Cancel</button>
			</div>
		</form>
	{/if}
		{#if queuedRuns.length}<div class="table-scroll"><table class="fleet-table"><thead><tr><th><input type="checkbox" aria-label="Select all unstarted runs" disabled={queueAction} checked={queuedRuns.some(selectable) && queuedRuns.filter(selectable).every((run) => selectedRunIds.includes(String(run.queued_run_id)))} on:change={(event) => selectedRunIds = event.currentTarget.checked ? queuedRuns.filter(selectable).map((run) => String(run.queued_run_id)) : []} /></th><th>Run / definition</th><th>Stage</th><th>Batch / epochs</th><th>Verification details</th><th>Actions</th></tr></thead><tbody>
	{#each displayedQueuedRuns as run}
		{@const policy = object(run.batch_execution)}
		{@const report = object(run.preflight_report)}
		{@const splitManifest = object(report.split_manifest)}
		{@const coverage = object(splitManifest.coverage)}
		<tr><td><input type="checkbox" aria-label={`Select ${text(run.name)}`} disabled={queueAction || !selectable(run)} checked={selectedRunIds.includes(String(run.queued_run_id))} on:change={(event) => toggleRun(String(run.queued_run_id), event.currentTarget.checked)} /></td><td>{#if renamingRunId === String(run.queued_run_id)}<form class="run-rename-form" on:submit|preventDefault={saveRunName}><input aria-label={`Name for ${text(run.name)}`} maxlength="240" bind:value={renamedRunName} disabled={renameRunBusy} /><button class="secondary small" type="submit" disabled={renameRunBusy || !renamedRunName.trim()}>{renameRunBusy ? 'Saving…' : 'Save'}</button><button class="secondary small" type="button" disabled={renameRunBusy} on:click={() => { renamingRunId = ''; renameRunError = ''; }}>Cancel</button></form>{#if renameRunError}<small class="queue-problem" role="alert">{renameRunError}</small>{/if}{:else}<strong>{text(run.name)}</strong>{/if}<small>{text(run.definition_name)} · rev {text(run.definition_revision)}</small><small>{text(pools.find((pool) => pool.pool_id === run.worker_pool_id)?.name)}</small></td><td><span class="status {text(run.status)}">{runStatus(run)}</span>{#if run.status === 'verifying'}<small>{run.start_authorized ? 'Will start if verification passes' : 'Will wait for your start command'}</small>{/if}</td><td><strong>{policy.mode === 'auto' ? 'Automatic · pending' : `${text(run.batch_size)} / batch`}</strong><small>{object(run.initialization).mode === 'pretraining' ? `Reuses pretraining ${text(object(run.initialization).source_artifact_id)}` : run.ssl_enabled ? `SSL ${text(run.ssl_epochs)} epochs · ${text(object(run.self_supervised).method)}` : 'SSL disabled'}</small>{#if Number(run.supervised_epochs ?? run.epochs) > 0}<small>Supervised {text(run.supervised_epochs ?? run.epochs)} epochs</small>{/if}<small>{text(object(run.initialization).mode === 'pretraining' ? (run.supervised_epochs ?? run.epochs) : (run.total_planned_epochs ?? run.epochs))} total planned epochs</small></td><td>{#if run.latest_job_error && run.can_edit}<small class="queue-problem">{text(run.latest_job_error)}</small>{:else if run.failure_reason}<small class="queue-problem">{text(run.failure_reason)}</small>{:else if run.status === 'verifying'}<small>{verificationWaitMessage(run)}</small>{:else if report.ready}<strong>Preflight passed{actions(coverage.warnings).length ? ' with split warnings' : ''}</strong><small>{text(workers.find((worker) => worker.worker_id === report.worker_id)?.name, text(report.worker_id))}</small>{#if actions(coverage.warnings).length}<small class="queue-problem">{actions(coverage.warnings).slice(0, 3).join('; ')}{actions(coverage.warnings).length > 3 ? `; and ${actions(coverage.warnings).length - 3} more` : ''}</small>{/if}{:else}<small>{actions(report.reasons).join('; ') || 'Select this run to verify.'}</small>{/if}{#if report.ready}<details><summary>View checks</summary><ul>{#each actions(report.checks) as check}<li>{check.replaceAll('_', ' ')}</li>{/each}</ul>{#if Object.keys(coverage).length}<strong>Split coverage {coverage.valid === false ? 'warning' : 'verified'}</strong><small>Minimum per class: {text(coverage.minimum_per_class)}</small><dl class="split-coverage">{#each Object.entries(object(coverage.class_counts)) as [classId, counts]}<dt>Class {classId}</dt><dd>{#each Object.entries(object(counts)) as [split, count], index}{index ? ' · ' : ''}{split}: {count}{/each}</dd>{/each}</dl>{/if}<small>Verified {text(report.verified_at)}</small></details>{/if}</td><td><div class="queue-row-actions">
			<button class="secondary small" disabled={queueAction || renameRunBusy} on:click={() => beginRunRename(run)}>Rename</button>{#if run.can_edit}<button class="secondary small" disabled={enqueuing || queueAction} on:click={() => editRun(run)}><QueueActionIcon name="edit" />Edit</button>{/if}
			{#if run.can_move && pools.some((pool) => isMoveDestination(pool, run.worker_pool_id))}
				<button class="secondary small" disabled={queueAction || Boolean(movingRun)} aria-label={`Move ${text(run.name)}`} on:click={() => beginMove(run)}>Move</button>
			{/if}
			{#if selectable(run)}<button class="secondary small" disabled={queueAction} on:click={() => actOnRuns([run], 'verify')}><QueueActionIcon name="verify" />Verify</button>{/if}
			{#if canStartRun(run)}<button class="secondary small" disabled={queueAction} on:click={() => actOnRuns([run], 'start')}><QueueActionIcon name="start" />Start</button>{/if}
			{#if canPauseRun(run)}<button class="secondary small" disabled={queueAction} on:click={() => controlRun(run, 'pause')}><QueueActionIcon name="pause" />Pause</button>{/if}
			{#if canResumeRun(run)}<button class="secondary small" disabled={queueAction} on:click={() => controlRun(run, 'resume')}><QueueActionIcon name="resume" />{run.latest_job_status === 'publication_pending' ? 'Retry upload' : 'Resume'}</button>{/if}
			{#if canRestartPublication(run)}<button class="secondary small" disabled={queueAction} on:click={() => restartPublication(run)}><QueueActionIcon name="restart" />Restart unit</button>{/if}
			{#if run.can_restart}<button class="secondary small" disabled={queueAction} title={run.restart_phase === 'finalize' ? 'Retry finalization from the committed training checkpoint' : `Restart from committed epoch ${text(run.restart_epoch, '0')}`} on:click={() => restartFailedRun(run)}><QueueActionIcon name="restart" />{run.restart_phase === 'finalize' ? 'Retry finalization' : 'Restart'}</button>{/if}
			{#if canStopRun(run)}<button class="secondary small queue-danger" disabled={queueAction} on:click={() => controlRun(run, 'stop_now')}><QueueActionIcon name="stop" />Stop</button>{/if}
			{#if canRemoveRun(run)}<button class="secondary small queue-danger" disabled={queueAction} on:click={() => removeRun(run)}><QueueActionIcon name="delete" />Delete</button>{/if}
			{#if !run.can_edit && !selectable(run) && !canStartRun(run) && !canPauseRun(run) && !canResumeRun(run) && !canRestartPublication(run) && !run.can_restart && !canStopRun(run) && !canRemoveRun(run)}<small>—</small>{/if}
		</div></td></tr>
	{/each}</tbody></table></div>{:else}<p class="empty">{!loaded && loading ? 'Loading training runs…' : loadError ? 'Queue data is unavailable.' : 'No training runs.'}</p>{/if}
</section>
{/if}

{#if mode === 'workers'}
	{#if !loaded}<p role="status">{loading ? 'Loading worker fleet…' : 'Worker fleet data is unavailable.'}</p>{:else}<section class="fleet-stats" aria-label="Pull worker fleet summary"><article><span>Current pools</span><strong>{currentPools.length}</strong></article><article><span>Workers accepting work</span><strong>{availableWorkers.length}</strong></article><article><span>Active leases</span><strong>{activeLeases.length}</strong></article><article><span>Published outputs</span><strong>{publishedOutputs.length}</strong></article></section>

{#if fleetFeedback}<p role="status">{fleetFeedback}</p>{/if}
{#if fleetError}<p class="inline-error" role="alert">{fleetError}</p>{/if}
<section class="panel"><div class="panel-head"><div><h2>Worker pools</h2><p>Pause new work while active leases finish.</p></div>{#if pastPools.length}<button class="secondary small" on:click={() => showPastPools = !showPastPools}>{showPastPools ? 'Hide' : 'Show'} {pastPools.length} idle pool{pastPools.length === 1 ? '' : 's'}</button>{/if}</div>{#if displayedPools.length}<div class="table-scroll"><table class="fleet-table"><thead><tr><th>Pool</th><th>Allowed actions</th><th>Capacity</th><th>Workers</th><th>Admission</th><th>Actions</th></tr></thead><tbody>{#each displayedPools as pool}<tr><td><strong>{text(pool.name)}</strong><small class="code">{text(pool.pool_id)}</small></td><td>{actions(pool.allowed_actions).join(', ') || '—'}</td><td>{pool.max_workers == null ? 'Unlimited' : text(pool.max_workers)}</td><td>{workerCountFor(pool.pool_id)}</td><td>{!pool.enabled ? 'Disabled' : acceptsWork(pool) ? 'Accepting work' : 'Paused'}</td><td>{#if pool.enabled}<button class="secondary small" disabled={loading || Boolean(fleetAction)} aria-label={`${acceptsWork(pool) ? 'Pause' : 'Resume'} pool ${text(pool.name)}`} on:click={() => setAdmission('pool', pool)}>{acceptsWork(pool) ? 'Pause pool' : 'Resume pool'}</button>{/if}</td></tr>{/each}</tbody></table></div>{:else}<p class="empty">No worker pools shown. Create a pool or show idle pools.</p>{/if}</section>

<section class="panel"><div class="panel-head"><div><h2>Registered workers</h2></div>{#if pastWorkers.length}<button class="secondary small" on:click={() => showPastWorkers = !showPastWorkers}>{showPastWorkers ? 'Hide' : 'Show'} {pastWorkers.length} past worker{pastWorkers.length === 1 ? '' : 's'}</button>{/if}</div>{#if displayedWorkers.length}<div class="table-scroll"><table class="fleet-table"><thead><tr><th>Worker</th><th>Pool</th><th>State</th><th>What it can run</th><th>Last seen</th><th>Actions</th></tr></thead><tbody>{#each displayedWorkers as worker}<tr><td><strong>{text(worker.name)}</strong><small class="code">{text(worker.worker_id)}</small>{#if worker.endpoint}<small>{text(worker.endpoint)}</small>{/if}</td><td>{text(pools.find((pool) => String(pool.pool_id) === String(worker.pool_id))?.name, text(worker.pool_id))}</td><td><span class="status {text(worker.state)}">{text(worker.state)}</span>{#if !acceptsWork(worker)}<small>Paused for new work</small>{:else if pools.some((pool) => pool.pool_id === worker.pool_id && !acceptsWork(pool))}<small>Pool paused</small>{/if}{#if activeLeases.some((lease) => lease.worker_id === worker.worker_id && lease.activity === 'resident_inference')}<small>Resident inference</small>{/if}</td><td>{workerSummary(worker)}</td><td>{text(worker.last_seen_at)}</td><td>{#if worker.state !== 'disabled'}<button class="secondary small" disabled={loading || Boolean(fleetAction)} aria-label={`${acceptsWork(worker) ? 'Pause' : 'Resume'} worker ${text(worker.name)}`} on:click={() => setAdmission('worker', worker)}>{acceptsWork(worker) ? 'Pause new work' : 'Resume work'}</button>{/if}</td></tr>{/each}</tbody></table></div>{:else}<p class="empty">No worker is currently available. {pastWorkers.length ? 'Use Show past workers to inspect offline registrations.' : 'Start a worker to claim queued work.'}</p>{/if}</section>

	{/if}
	<WorkerDeployments {pools} {workers} onchanged={(message) => { onchanged(message); void load(); }} />
	{#if loaded}
		<section class="panel" aria-labelledby="lease-history-title">
			<div class="panel-head"><h2 id="lease-history-title">Leases and outputs</h2></div>
			{#if leases.length}
				<div class="table-scroll">
					<table class="fleet-table">
						<thead><tr><th>Lease</th><th>Worker</th><th>Job</th><th>Status</th><th>Expires / released</th><th>Published output</th></tr></thead>
						<tbody>
							{#each visibleLeases as lease (lease.lease_id)}
								<tr>
									<td><code>{text(lease.lease_id)}</code></td>
									<td>{text(workers.find((worker) => String(worker.worker_id) === String(lease.worker_id))?.name, text(lease.worker_id))}</td>
									<td>
										{#if lease.activity === 'resident_inference'}<strong>Resident inference</strong><small class="code">{text(lease.gpu_id)}</small>{/if}
										<code>{text(lease.job_id)}</code>
									</td>
									<td>
										<span class="status {text(lease.status)}">{text(lease.status)}</span>
										{#if lease.outcome}<small>{text(lease.outcome)}</small>{/if}
									</td>
									<td>{text(lease.released_at ?? lease.expires_at)}</td>
									<td>
										{#if Object.keys(output(lease)).length}
											<strong>{text(output(lease).kind)}</strong>
											<small class="code">{text(output(lease).artifact_id)} · rev {text(output(lease).revision)}</small>
										{:else}<small>Not published</small>{/if}
									</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
				{#if leases.length > leasePageSize}
					<nav class="lease-pagination" aria-label="Lease history pages">
						<span aria-live="polite">Showing {leaseOffset + 1}–{leaseOffset + visibleLeases.length} of {leases.length}</span>
						<button type="button" class="secondary small" disabled={leaseOffset === 0}
							on:click={() => leaseOffset -= leasePageSize}>Previous</button>
						<button type="button" class="secondary small" disabled={leaseOffset + leasePageSize >= leases.length}
							on:click={() => leaseOffset += leasePageSize}>Next</button>
					</nav>
				{/if}
			{:else}
				<p class="empty">No durable pull-worker leases have been issued yet.</p>
			{/if}
		</section>
	{/if}
{/if}


<style>
	.lease-pagination { display:flex; flex-wrap:wrap; align-items:center; justify-content:flex-end; gap:.5rem; margin-top:.75rem; }
	.lease-pagination span { color:var(--muted); font-size:.8rem; margin-right:auto; }
	.epoch-summary { color: var(--muted); font-size: .8rem; }
	.fleet-actions { display: flex; justify-content: end; margin-bottom: .5rem; }
	.run-rename-form{display:flex;flex-wrap:wrap;gap:.3rem;margin-bottom:.3rem}.run-rename-form input{min-width:10rem;max-width:16rem;min-height:2rem}
	.queue-toolbar { display:flex; flex-wrap:wrap; align-items:center; gap:.75rem; padding:.9rem 0; border-block:1px solid var(--line); margin-bottom:1rem; }
	.queue-toolbar > span { font-size:.8rem; color:var(--muted); margin-right:auto; }
	.verify-start { display:flex; align-items:center; gap:.5rem; font-size:.8rem; }
	.queue-move-form { display:grid; gap:.65rem; padding:1rem; margin-bottom:1rem; border:1px solid var(--line); border-radius:6px; }
	.queue-move-form select { display:block; margin-top:.25rem; }
	.queue-move-form small { color:var(--muted); }
	.queue-result { padding:.7rem; background:var(--teal-soft); border-radius:6px; color:var(--teal-dark); }
	.latest-revision { display:flex; align-items:center; gap:.4rem; }
	.latest-revision input[type=checkbox] { width:1rem; height:1rem; margin:0; }
	.queue-problem { color:var(--red) !important; }
	.queue-workflow input[type=checkbox] { width:1rem; height:1rem; accent-color:var(--teal); }
	.queue-workflow details { margin-top:.4rem; font-size:.75rem; }
	.queue-workflow summary { cursor:pointer; color:var(--teal); }
	.queue-row-actions { display:flex; flex-wrap:wrap; gap:.3rem; min-width:10rem; }
	.queue-row-actions button { display:inline-flex; align-items:center; gap:.3rem; white-space:nowrap; }
	.queue-row-actions .queue-danger { color:#8b3026; border-color:#d9aaa4; }
	.queue-row-actions .queue-danger:hover:not(:disabled) { color:#8b3026; border-color:#c96d62; background:#fff1ef; }
	.split-coverage { display:grid; grid-template-columns:auto minmax(0,1fr); gap:.2rem .55rem; margin:.45rem 0; font-size:.67rem; }.split-coverage dt { color:var(--muted); }.split-coverage dd { margin:0; overflow-wrap:anywhere; }

	.fleet-token { display:grid; gap:.45rem; margin:0 0 1rem; padding:1rem 1.1rem; border:1px solid #e5bd78; border-radius:10px; background:#fff8e9; color:#664414; }
	.queue-feedback,.capacity-guidance { display:grid; gap:.3rem; margin-top:.85rem; padding:.8rem .9rem; border:1px solid #b8d4ce; border-radius:8px; background:#f1f9f6; color:#174d43; font-size:.78rem; }.queue-feedback.error { border-color:#e0aaa3; background:#fff4f2; color:#8b3026; }.queue-feedback.working { border-color:#c3d0e5; background:#f3f7fd; color:#294e7a; }.queue-feedback span { line-height:1.35; }.queue-feedback small { color:inherit; opacity:.85; }.queue-feedback code { overflow-wrap:anywhere; }
	.capacity-guidance { grid-template-columns:minmax(0,1fr); align-items:baseline; border-color:#c3d0e5; background:#f3f7fd; color:#294e7a; }.capacity-guidance.warning { border-color:#e7c68d; background:#fff8eb; color:#76531e; }
	.fleet-token code { overflow-wrap:anywhere; padding:.55rem .65rem; border:1px solid #ecd29b; border-radius:6px; background:#fff; color:#573a10; font-size:.75rem; }
	.fleet-token p { margin:0; color:#76531e; font-size:.78rem; }.fleet-token .quiet-button { justify-self:start; }
	.fleet-create { display:grid; gap:.8rem; }.fleet-form { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.8rem; }.fleet-form label { display:grid; gap:.35rem; color:#38535a; font-size:.78rem; font-weight:700; }.fleet-form input,.fleet-form select { width:100%; padding:.55rem .6rem; border:1px solid #cddad7; border-radius:6px; background:#fff; }.fleet-form small { color:var(--muted); font-weight:500; }.run-form { grid-template-columns:repeat(4,minmax(0,1fr)); align-items:end; }.enqueue-action { display:grid; gap:.35rem; align-self:end; padding-top:.1rem; }
	.execution-target { border:1px solid var(--line); border-radius:10px; margin:1.1rem 0 0; min-width:0; padding:.85rem .9rem .9rem; }
	.execution-target legend { color:var(--navy); font-size:.87rem; font-weight:750; padding:0 .35rem; }
	.execution-target > p { color:var(--muted); font-size:.74rem; line-height:1.45; margin:0 0 .75rem; }
	.pool-choices { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:.6rem; margin-bottom:.65rem; }
	.pool-choices label { align-items:flex-start; background:#fff; border:1px solid var(--line); border-radius:8px; cursor:pointer; display:flex; gap:.65rem; min-width:0; padding:.7rem .75rem; }
	.pool-choices label.selected { background:var(--teal-soft); border-color:var(--teal); }
	.pool-choices label.unavailable { background:#fafafa; }
	.pool-choices input[type='radio'] { width:1rem; height:1rem; min-height:1rem; flex:0 0 1rem; margin:.15rem 0 0; padding:0; accent-color:var(--teal); }
	.pool-choices span { display:grid; flex:1; gap:.18rem; min-width:0; }
	.pool-choices strong { color:var(--ink); font-size:.78rem; overflow-wrap:anywhere; }
	.pool-choices small { color:var(--muted); font-size:.68rem; line-height:1.35; overflow-wrap:anywhere; }
	.fleet-enqueue > .enqueue-action { justify-items:start; margin-top:.8rem; }
	.fleet-stats { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.75rem; margin-bottom:1rem; }.fleet-stats article { padding:.9rem 1rem; border:1px solid var(--line); border-radius:10px; background:var(--surface); box-shadow:var(--shadow); }.fleet-stats span,.fleet-table small { display:block; color:var(--muted); font-size:.68rem; }.fleet-stats strong { display:block; margin-top:.2rem; color:var(--navy); font-size:1.45rem; }.fleet-table { width:100%; min-width:780px; border-collapse:collapse; }.fleet-table th,.fleet-table td { padding:.65rem .7rem; border-bottom:1px solid var(--line); color:#405a61; font-size:.76rem; text-align:left; vertical-align:top; }.fleet-table th { color:#6a8085; font-size:.65rem; letter-spacing:.06em; text-transform:uppercase; }.fleet-table td code { display:block; max-width:17rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-size:.67rem; }.fleet-table .code { font-family:'SFMono-Regular',Consolas,monospace; }
	@media (max-width:850px) { .fleet-form,.fleet-stats { grid-template-columns:1fr 1fr; } }
	@media (max-width:520px) { .fleet-form,.fleet-stats { grid-template-columns:1fr; } }

	.fleet-enqueue { margin-bottom: .7rem; border-bottom: 1px solid var(--line); }
	.fleet-enqueue > summary { padding: .45rem 0; cursor: pointer; color: var(--teal-dark); font-weight: 650; }
	.fleet-enqueue[open] > summary { margin-bottom: .55rem; }
	.fleet-enqueue .execution-target { padding: .5rem .65rem; }
	.queue-workflow { padding-inline: 0; }
	.queue-workflow, .panel:has(.fleet-table) { background: transparent; border: 0; border-radius: 0; box-shadow: none; }
	.panel:has(.fleet-table) { padding: .55rem 0; border-top: 1px solid var(--line); }
	.fleet-stats { display: flex; flex-wrap: wrap; gap: .45rem 1rem; }
	.fleet-stats article { display: flex; align-items: baseline; gap: .35rem; padding: .15rem 0; border: 0; background: transparent; box-shadow: none; }
	.fleet-stats strong { font-size: .95rem; font-variant-numeric: tabular-nums; }
</style>
