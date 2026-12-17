import { apiPath } from '$lib/web-paths';
export type RecordValue = Record<string, unknown>;
export type EvaluationSplit = 'test' | 'validation' | 'combined';
export type EvaluationRoi = {
	item_id: string;
	true_class: number;
	predicted_class: number;
	confidence: number | null;
	split: string | null;
};
export type RoiSort = 'roi' | 'actual' | 'predicted' | 'confidence' | 'split';
export type InferenceReview = {
	model_artifact_id: string;
	mode: 'confusion' | 'mapping' | 'distribution';
	actual_labels: (string | null)[];
	predicted_labels: { id: number; name: string; count: number }[];
	counts: { actual: string | null; predicted: number; count: number }[];
	total: number;
	unlabeled: number;
};
export type InferenceRoi = {
	item_id: string;
	actual: string | null;
	predicted: number;
	confidence: number | null;
	split: string | null;
};
export type ApiRequestOptions = Pick<RequestInit, 'signal'>;
export type UploadProgress = { transferredBytes: number; totalBytes: number };

export class ApiRequestError extends Error {
	constructor(message: string, readonly status: number) { super(message); }
}

async function request<T>(path: string, options: RequestInit = {}, timeoutMs = 15_000): Promise<T> {
	const controller = new AbortController();
	const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
    try {
        const response = await fetch(apiPath(path), {
            ...options,
            signal: options.signal ? AbortSignal.any([options.signal, controller.signal]) : controller.signal,
            headers: { 'content-type': 'application/json', ...options.headers }
        });
        if (!response.ok) {
            const body = await response.json().catch(() => ({}));
            throw new ApiRequestError(String(body.detail ?? `${response.status} ${response.statusText}`), response.status);
        }
        return await response.json() as T;
    } catch (error) {
        if (controller.signal.aborted) throw new Error(`The service did not respond within ${Math.ceil(timeoutMs / 1_000)} seconds.`);
        throw error;
    } finally { window.clearTimeout(timeout); }
}

export const api = {
	datasets: (options?: ApiRequestOptions) => request<{ datasets: RecordValue[] }>('/v1/datasets', options),
	configurationSchema: () => request<RecordValue>('/v1/config-schema'),
	modelDefinitionTemplates: () => request<{ templates: RecordValue[] }>('/v1/model-definition-templates'),
	modelDefinitions: (options?: ApiRequestOptions) => request<{ definitions: RecordValue[] }>('/v1/model-definitions', options),
	modelDefinition: (id: string, revision?: number) => request<RecordValue>(`/v1/model-definitions/${encodeURIComponent(id)}${revision ? `?revision=${revision}` : ''}`),
	createModelDefinition: (body: RecordValue) => request<RecordValue>('/v1/model-definitions', { method: 'POST', body: JSON.stringify(body) }),
	updateModelDefinition: (id: string, body: RecordValue) => request<RecordValue>(`/v1/model-definitions/${encodeURIComponent(id)}`, { method: 'PATCH', body: JSON.stringify(body) }),
	deleteModelDefinition: (id: string) => request<RecordValue>(`/v1/model-definitions/${encodeURIComponent(id)}`, { method: 'DELETE' }),
	duplicateModelDefinition: (id: string, body: RecordValue = {}) => request<RecordValue>(`/v1/model-definitions/${encodeURIComponent(id)}:duplicate`, { method: 'POST', body: JSON.stringify(body) }),
	queueDefinition: (id: string, body: RecordValue) => request<RecordValue>(`/v1/model-definitions/${encodeURIComponent(id)}:queue`, { method: 'POST', body: JSON.stringify(body) }, 960_000),
	verifyQueuedRuns: (body: RecordValue) => request<RecordValue>('/v1/queued-runs:verify', { method: 'POST', body: JSON.stringify(body) }),
	validateAndQueueDefinition: (id: string, body: RecordValue) => request<RecordValue>(`/v1/model-definitions/${encodeURIComponent(id)}:validate-and-queue`, { method: 'POST', body: JSON.stringify(body) }, 960_000),
	validateAndQueueDefinitionSchedule: (id: string, body: RecordValue) => request<RecordValue>(`/v1/model-definitions/${encodeURIComponent(id)}:validate-and-queue/schedule`, { method: 'POST', body: JSON.stringify(body) }),
	authorizeQueuedRuns: (body: RecordValue) => request<RecordValue>('/v1/queued-runs:start', { method: 'POST', body: JSON.stringify(body) }),
	cancelQueuedRun: (id: string) => request<RecordValue>(`/v1/queued-runs/${encodeURIComponent(id)}:cancel`, { method: 'POST' }),
	clearQueuedRun: (id: string) => request<RecordValue>(`/v1/queued-runs/${encodeURIComponent(id)}:clear`, { method: 'POST' }),
	modelSetup: (architecture: string) => request<RecordValue>(`/v1/model-setups/${encodeURIComponent(architecture)}`),
	modelPreview: (body: RecordValue) => request<RecordValue>('/v1/model-previews', { method: 'POST', body: JSON.stringify(body) }),
	datasetDetail: (id: string) => request<RecordValue>(`/v1/datasets/${id}/detail`),
	datasetScalarFields: (id: string) => request<{ fields: RecordValue[]; item_count: number }>(`/v1/datasets/${encodeURIComponent(id)}/scalar-fields`),
	datasetPreviews: (id: string, options: { offset?: number; limit?: number; split?: string; label?: string } = {}) => {
		const search = new URLSearchParams();
		for (const [key, value] of Object.entries(options)) if (value !== undefined && value !== '') search.set(key, String(value));
		return request<RecordValue>(`/v1/datasets/${id}/previews?${search}`);
	},
	ingestDataset: (path: string) => request<RecordValue>('/v1/datasets:ingest', { method: 'POST', body: JSON.stringify({ path }) }),
	artifacts: (options?: ApiRequestOptions) => request<{ artifacts: RecordValue[] }>('/v1/artifacts', options),
	artifactCatalog: () => request<{ artifacts: RecordValue[] }>('/v1/artifacts/catalog'),
	artifactCatalogQuery: (body: RecordValue) => request<RecordValue>('/v1/artifacts/catalog/query', { method: 'POST', body: JSON.stringify(body) }),
	artifactFilterSchema: () => request<RecordValue>('/v1/artifacts/filter-schema'),
	artifactTags: () => request<RecordValue>('/v1/artifact-tags'),
	createArtifactTag: (body: RecordValue) => request<RecordValue>('/v1/tags', { method: 'POST', body: JSON.stringify(body) }),
	assignArtifactTags: (id: string, tags: string[]) => request<RecordValue>(`/v1/artifacts/${encodeURIComponent(id)}/tags`, { method: 'PUT', body: JSON.stringify({ tags }) }),
	artifactArchitectureView: (id: string) => request<RecordValue>(`/v1/artifacts/${encodeURIComponent(id)}/architecture-view`),
	artifactDetail: (id: string) => request<RecordValue>(`/v1/artifacts/${id}/detail`),
	artifactUpgradeInfo: (id: string) => request<RecordValue>(`/v1/artifacts/${encodeURIComponent(id)}/upgrade-info`),
	upgradeArtifact: (id: string, body: RecordValue) => request<RecordValue>(`/v1/artifacts/${encodeURIComponent(id)}/upgrade`, { method: 'POST', body: JSON.stringify(body) }),
	artifactUpgrade: (jobId: string) => request<RecordValue>(`/v1/artifact-upgrades/${encodeURIComponent(jobId)}`),
	artifactHistory: (id: string, limit = 500, phase?: 'self_supervised' | 'supervised') => request<RecordValue>(`/v1/artifacts/${encodeURIComponent(id)}/history?limit=${Math.min(Math.max(limit, 1), 2000)}${phase ? `&phase=${phase}` : ''}`),
	classificationReview: (id: string, options: { actual?: number; predicted?: number; actualGroup?: number[]; predictedGroup?: number[]; split?: EvaluationSplit; sort?: RoiSort; descending?: boolean; mistakesOnly: boolean; offset: number; limit: number }) => {
		const query = new URLSearchParams({ offset: String(options.offset), limit: String(options.limit), mistakes_only: String(options.mistakesOnly) });
		if (options.actual !== undefined) query.set('true_class', String(options.actual));
		if (options.predicted !== undefined) query.set('predicted_class', String(options.predicted));
		for (const id of options.actualGroup ?? []) query.append('true_classes', String(id));
		for (const id of options.predictedGroup ?? []) query.append('predicted_classes', String(id));
		if (options.split) query.set('split', options.split);
		if (options.sort) query.set('sort', options.sort);
		if (options.descending) query.set('descending', 'true');
		return request<{ rows: EvaluationRoi[]; total: number; preview_dataset_id: string | null }>(`/v1/artifacts/${encodeURIComponent(id)}/evidence/rois?${query}`);
	},
	classificationReviewDownloadUrl: (id: string, itemIds: string[], split?: EvaluationSplit) => {
		const query = new URLSearchParams();
		for (const item of itemIds) query.append('item_id', item);
		if (split) query.set('split', split);
		return apiPath(`/v1/artifacts/${encodeURIComponent(id)}/evidence/rois.sqlite?${query}`);
	},
	artifactEvidence: (id: string, split?: EvaluationSplit) => request<RecordValue>(`/v1/artifacts/${encodeURIComponent(id)}/evidence${split ? `?split=${split}` : ''}`),
	recipes: () => request<{ recipes: RecordValue[] }>('/v1/recipes'),
	experiments: () => request<{ experiments: RecordValue[] }>('/v1/experiments'),
	experimentResults: (id: string) => request<RecordValue>(`/v1/experiments/${id}/results`),
	comparisons: () => request<{ comparisons: RecordValue[] }>('/v1/comparisons'),
	comparisonGroups: () => request<{ comparison_groups: RecordValue[] }>('/v1/comparison-groups'),
	comparisonGroup: (id: string) => request<RecordValue>(`/v1/comparison-groups/${id}`),
	specifications: (experimentId?: string) => request<{ specifications: RecordValue[] }>(`/v1/specifications${experimentId ? `?experiment_id=${encodeURIComponent(experimentId)}` : ''}`),
	// Job state is durable pull-worker state. The retired push-runtime refresh
	// query is intentionally ignored so callers cannot revive it by accident.
	jobs: (_refresh = false, options?: ApiRequestOptions) => request<{ jobs: RecordValue[] }>('/v1/jobs', options),
	operation: (id: string, options?: ApiRequestOptions) => request<RecordValue>(`/v1/operations/${encodeURIComponent(id)}`, options),
	serverLogs: (tailLines = 400) => request<RecordValue>(`/v1/system/logs?tail_lines=${Math.max(1, Math.min(2000, tailLines))}`),
	health: (options?: ApiRequestOptions) => request<RecordValue>('/health/ready', options),
	workerPools: () => request<{ pools: RecordValue[] }>('/v1/worker-pools'),
	createWorkerPool: (body: { name: string; allowed_actions: string[]; max_workers?: number }) => request<RecordValue>('/v1/worker-pools', { method: 'POST', body: JSON.stringify(body) }),
	setWorkerPoolAdmission: (id: string, acceptingWork: boolean) => request<RecordValue>(`/v1/worker-pools/${encodeURIComponent(id)}/admission`, { method: 'POST', body: JSON.stringify({ accepting_work: acceptingWork }) }),
	setWorkerAdmission: (id: string, acceptingWork: boolean) => request<RecordValue>(`/v1/worker-admission/${encodeURIComponent(id)}`, { method: 'POST', body: JSON.stringify({ accepting_work: acceptingWork }) }),
	workerDeploymentProfiles: () => request<{ profiles: RecordValue[] }>('/v1/worker-deployment-profiles'),
	workerDeployments: () => request<{ deployments: RecordValue[] }>('/v1/worker-deployments'),
	createWorkerDeployment: (body: { name: string; pool_id: string; profile_id: string }) => request<RecordValue>('/v1/worker-deployments', { method: 'POST', body: JSON.stringify(body) }),
	startWorkerDeployment: (id: string) => request<RecordValue>(`/v1/worker-deployments/${encodeURIComponent(id)}:start`, { method: 'POST' }, 120_000),
	stopWorkerDeployment: (id: string, timeoutSeconds = 10) => request<RecordValue>(`/v1/worker-deployments/${encodeURIComponent(id)}:stop`, { method: 'POST', body: JSON.stringify({ timeout_seconds: timeoutSeconds }) }, 120_000),
	reconcileWorkerDeployments: () => request<{ deployments: RecordValue[] }>('/v1/worker-deployments:reconcile', { method: 'POST' }),
	registeredWorkers: (poolId?: string) => request<{ workers: RecordValue[] }>(`/v1/workers${poolId ? `?pool_id=${encodeURIComponent(poolId)}` : ''}`),
	workerLeases: (workerId?: string) => request<{ leases: RecordValue[] }>(`/v1/worker-leases${workerId ? `?worker_id=${encodeURIComponent(workerId)}` : ''}`),
	executionRun: (runId: string) => request<{ run: RecordValue }>(`/v1/execution-runs/${encodeURIComponent(runId)}`),
	pretrainingInitializations: () => request<{ initializations: RecordValue[] }>('/v1/pretraining-initializations'),
	queuedRuns: () => request<{ queued_runs: RecordValue[] }>('/v1/queued-runs'),
	renameQueuedRun: (id: string, name: string) => request<RecordValue>(`/v1/queued-runs/${encodeURIComponent(id)}`, { method: 'PATCH', body: JSON.stringify({ name }) }),
	replaceQueuedRun: (id: string, body: RecordValue) => request<RecordValue>(`/v1/queued-runs/${encodeURIComponent(id)}:replace`, { method: 'POST', body: JSON.stringify(body) }, 960_000),
	moveQueuedRun: (id: string, workerPoolId: string, expectedSpecificationId: string) => request<RecordValue>(`/v1/queued-runs/${encodeURIComponent(id)}:move`, {
		method: 'POST', body: JSON.stringify({ worker_pool_id: workerPoolId, expected_specification_id: expectedSpecificationId })
	}),
	artifactReplicas: (status?: 'pending' | 'replicated' | 'failed') => request<{ replications: RecordValue[] }>(`/v1/artifact-replicas${status ? `?status=${status}` : ''}`),
	jobTelemetry: (id: string) => request<{ events: RecordValue[]; summary: RecordValue }>(`/v1/jobs/${encodeURIComponent(id)}/telemetry`),
	jobEvents: (id: string) => request<{ events: RecordValue[] }>(`/v1/jobs/${id}/events`),
	jobCommands: (id: string) => request<{ commands: RecordValue[] }>(`/v1/jobs/${encodeURIComponent(id)}/commands`),
	issueJobCommand: (id: string, body: { action: 'pause' | 'yield' | 'stop_now' | 'restart' | 'resume'; reason?: string; command_id?: string }) => request<{ command: RecordValue }>(`/v1/jobs/${encodeURIComponent(id)}/commands`, { method: 'POST', body: JSON.stringify(body) }),
	storageRetryCandidates: () => request<{ jobs: { job_id: string; name: string; completed_epoch: number }[] }>('/v1/jobs/storage-retries'),
	retryStorageBlockedJobs: (jobIds: string[]) => request<{ results: { job_id: string; status: string; reason?: string }[] }>('/v1/jobs/storage-retries', { method: 'POST', body: JSON.stringify({ job_ids: jobIds }) }),
	restartFailedJob: (id: string) => request<{ job: RecordValue }>(`/v1/jobs/${encodeURIComponent(id)}:restart`, { method: 'POST' }),
	cancelJob: (id: string) => request<RecordValue>(`/v1/jobs/${encodeURIComponent(id)}:cancel`, { method: 'POST' }),
	workerHeartbeat: (id: string) => request<{ heartbeat: RecordValue | null }>(`/v1/workers/${encodeURIComponent(id)}/heartbeat`),
	jobTiming: (id: string) => request<RecordValue>(`/v1/jobs/${id}/timing`),
	jobOutputUpload: (id: string) => request<{ upload: RecordValue | null }>(`/v1/jobs/${id}/output-upload`),
	fileRoots: () => request<{ roots: RecordValue[] }>('/v1/files/roots'),
	files: (root: string, path = '') => request<RecordValue>(`/v1/files?root=${encodeURIComponent(root)}&path=${encodeURIComponent(path)}`),
	upload: async (kind: 'datasets' | 'configs' | 'models', file: File): Promise<RecordValue> => {
		const response = await fetch(apiPath(`/v1/uploads/${kind}/${encodeURIComponent(file.name)}`), { method: 'POST', headers: { 'content-type': file.type || 'application/octet-stream' }, body: file });
		if (!response.ok) {
			const body = await response.json().catch(() => ({}));
			throw new Error(String(body.detail ?? `${response.status} ${response.statusText}`));
		}
		return response.json() as Promise<RecordValue>;
	},
	createUploadSession: (kind: 'datasets' | 'configs' | 'models', file: File) => request<RecordValue>('/v1/uploads/sessions', {
		method: 'POST', body: JSON.stringify({ kind, filename: file.name, size_bytes: file.size })
	}),
	uploadSession: (id: string) => request<RecordValue>(`/v1/uploads/sessions/${encodeURIComponent(id)}`),
	cancelUploadSession: (id: string) => request<RecordValue>(`/v1/uploads/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' }),
	resumableUpload: async (
		kind: 'datasets' | 'configs' | 'models', file: File,
		onprogress?: (progress: UploadProgress) => void,
	): Promise<RecordValue> => {
		// Persist only the opaque session id. The server owns partial bytes and
		// verifies each declared range, so a page refresh can safely continue.
		const storageKey = `oracle-upload-v1:${kind}:${file.name}:${file.size}:${file.lastModified}`;
		let session: RecordValue | null = null;
		try {
			const existing = window.localStorage.getItem(storageKey);
			if (existing) {
				const candidate = await api.uploadSession(existing);
				if (candidate.status === 'uploading' && Number(candidate.size_bytes) === file.size) session = candidate;
			}
		} catch { window.localStorage.removeItem(storageKey); }
		if (!session) {
			session = await api.createUploadSession(kind, file);
			window.localStorage.setItem(storageKey, String(session.upload_id));
		}
		const uploadId = String(session.upload_id);
		const chunkSize = Number(session.chunk_size_bytes);
		let offset = Number(session.received_bytes ?? 0);
		onprogress?.({ transferredBytes: offset, totalBytes: file.size });
		try {
			while (offset < file.size) {
				const end = Math.min(offset + chunkSize, file.size);
				const response = await fetch(apiPath(`/v1/uploads/sessions/${encodeURIComponent(uploadId)}/part`), {
					method: 'PUT',
					headers: {
						'content-type': file.type || 'application/octet-stream',
						'content-range': `bytes ${offset}-${end - 1}/${file.size}`
					},
					body: file.slice(offset, end)
				});
				if (!response.ok) {
					const body = await response.json().catch(() => ({}));
					throw new Error(String(body.detail ?? `${response.status} ${response.statusText}`));
				}
				offset = end;
				onprogress?.({ transferredBytes: offset, totalBytes: file.size });
			}
			const completed = await request<RecordValue>(`/v1/uploads/sessions/${encodeURIComponent(uploadId)}:complete`, { method: 'POST' });
			window.localStorage.removeItem(storageKey);
			return completed;
		} catch (error) {
			// Keep the session id so the user can retry after a network interruption.
			throw error;
		}
	},
	datasetDownloadUrl: (id: string) => apiPath(`/v1/datasets/${encodeURIComponent(id)}:download`),
	artifactDownloadUrl: (id: string) => apiPath(`/v1/artifacts/${encodeURIComponent(id)}:download`),
	// Batch inference is an Orchestrator-owned WorkUnit.  The browser never
	// addresses a worker or chooses a worker-local model/data path.
	inferenceRuns: (modelArtifactId?: string) => request<{ inference_runs: RecordValue[] }>(
		`/v1/inference-runs${modelArtifactId ? `?${new URLSearchParams({ model_artifact_id: modelArtifactId, limit: '500' })}` : ''}`
	),
	inferenceReview: (id: string, options?: ApiRequestOptions) =>
		request<InferenceReview>(`/v1/inference-runs/${encodeURIComponent(id)}/review`, options),
	inferenceReviewRois: (id: string, filters: {
		actual?: string; unlabeled?: boolean; predicted?: number; sort: RoiSort;
		descending: boolean; offset: number; limit: number;
	}, options?: ApiRequestOptions) => {
		const query = new URLSearchParams();
		for (const [key, value] of Object.entries(filters)) if (value !== undefined) query.set(key, String(value));
		return request<{ rows: InferenceRoi[]; total: number }>(
			`/v1/inference-runs/${encodeURIComponent(id)}/review/rois?${query}`, options
		);
	},
	inferenceReviewImage: (id: string, itemId: string, size = 160) =>
		apiPath(`/v1/inference-runs/${encodeURIComponent(id)}/review/rois/${encodeURIComponent(itemId)}?max_size=${size}`),
	inferenceRun: (id: string) => request<RecordValue>(`/v1/inference-runs/${encodeURIComponent(id)}`),
	createInferenceRun: (body: RecordValue) => request<RecordValue>('/v1/inference-runs', { method: 'POST', body: JSON.stringify(body) }),
	startInferenceRun: (id: string) => request<RecordValue>(`/v1/inference-runs/${encodeURIComponent(id)}:start`, { method: 'POST' }),
	cancelInferenceRun: (id: string) => request<RecordValue>(`/v1/inference-runs/${encodeURIComponent(id)}:cancel`, { method: 'POST' }),
	inferenceDownloadUrl: (id: string) => apiPath(`/v1/inference-runs/${encodeURIComponent(id)}:download`),
	posthocRuns: () => request<{ posthoc_runs: RecordValue[] }>('/v1/posthoc-runs'),
	posthocRun: (id: string) => request<{ posthoc_run: RecordValue }>(`/v1/posthoc-runs/${encodeURIComponent(id)}`),
	createPosthocRun: (body: RecordValue) => request<{ posthoc_run: RecordValue }>('/v1/posthoc-runs', { method: 'POST', body: JSON.stringify(body) }),
	startPosthocRun: (id: string) => request<{ posthoc_run: RecordValue }>(`/v1/posthoc-runs/${encodeURIComponent(id)}:start`, { method: 'POST' }),
	cancelPosthocRun: (id: string) => request<{ posthoc_run: RecordValue }>(`/v1/posthoc-runs/${encodeURIComponent(id)}:cancel`, { method: 'POST' }),
	createRecipe: (body: RecordValue) => request<RecordValue>('/v1/recipes', { method: 'POST', body: JSON.stringify(body) }),
	modelDrafts: () => request<RecordValue>('/v1/model-drafts'),
	modelDraft: (id: string) => request<RecordValue>(`/v1/model-drafts/${encodeURIComponent(id)}`),
	createModelDraft: (body: RecordValue) => request<RecordValue>('/v1/model-drafts', { method: 'POST', body: JSON.stringify(body) }),
	updateModelDraft: (id: string, body: RecordValue) => request<RecordValue>(`/v1/model-drafts/${encodeURIComponent(id)}`, { method: 'PATCH', body: JSON.stringify(body) }),
	cloneModelDraft: (id: string, body: RecordValue = {}) => request<RecordValue>(`/v1/model-drafts/${encodeURIComponent(id)}:clone`, { method: 'POST', body: JSON.stringify(body) }),
	validateModelDraft: (id: string) => request<RecordValue>(`/v1/model-drafts/${encodeURIComponent(id)}:validate`),
	previewModelDraft: (id: string, datasetId: string) => request<RecordValue>(`/v1/model-drafts/${encodeURIComponent(id)}:preview?dataset_id=${encodeURIComponent(datasetId)}`),
	trainingCatalogEntries: () => request<RecordValue>('/v1/training-catalog'),
	scanTrainingCatalog: (body: RecordValue = {}) => request<RecordValue>('/v1/training-catalog:scan', { method: 'POST', body: JSON.stringify(body) }),
	trainingCatalogDetail: (id: string) => request<RecordValue>(`/v1/training-catalog/${encodeURIComponent(id)}`),
	trainingCatalogPreviews: (id: string, options: RecordValue = {}) => {
		const search = new URLSearchParams(); for (const [key, value] of Object.entries(options)) if (value !== undefined && value !== '') search.set(key, String(value));
		return request<RecordValue>(`/v1/training-catalog/${encodeURIComponent(id)}/previews?${search}`);
	},
	freezeTrainingCatalogEntry: (id: string) => request<RecordValue>(`/v1/training-catalog/${encodeURIComponent(id)}:freeze`, { method: 'POST' }),
	scheduleTrainingCatalogFreeze: (id: string, minimumClassCount?: number) =>
		request<RecordValue>(`/v1/training-catalog/${encodeURIComponent(id)}:freeze/schedule`, {
			method: 'POST',
			body: minimumClassCount === undefined ? undefined : JSON.stringify({ minimum_class_count: minimumClassCount })
		}),
	trainingCatalogComparison: (ids: string[]) => request<RecordValue>('/v1/training-catalog:compare', { method: 'POST', body: JSON.stringify({ catalog_ids: ids }) }),
	createComparison: (body: RecordValue) => request<RecordValue>('/v1/comparisons', { method: 'POST', body: JSON.stringify(body) }),
	createComparisonGroup: (body: RecordValue) => request<RecordValue>('/v1/comparison-groups', { method: 'POST', body: JSON.stringify(body) }),
	scan: (root: string) => request<RecordValue>('/v1/catalog:scan', { method: 'POST', body: JSON.stringify({ root }) })
};
