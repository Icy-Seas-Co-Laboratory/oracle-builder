import type { RecordValue } from '$lib/api';

const activeTrainingStatuses = new Set(['queued', 'leased', 'acknowledged', 'running', 'uploading', 'publishing', 'publication_pending']);
const startedStatuses = new Set(['leased', 'acknowledged', 'running', 'uploading', 'publishing', 'publication_pending', 'completed', 'failed', 'cancelled', 'paused', 'publication_paused']);

const record = (value: unknown): RecordValue => value && typeof value === 'object' && !Array.isArray(value) ? value as RecordValue : {};

export function dashboardRunRows(
	jobs: RecordValue[],
	logicalRunId: (job: RecordValue) => string,
	isVerification: (job: RecordValue) => boolean
): RecordValue[] {
	const rows = new Map<string, RecordValue>();
	for (const job of jobs) {
		const runId = job.action === 'train' && !isVerification(job) ? logicalRunId(job) : '';
		const key = runId || String(job.job_id);
		const prior = rows.get(key);
		if (!prior || Number(record(job.work_unit).sequence ?? -1) > Number(record(prior.work_unit).sequence ?? -1)) {
			rows.set(key, job);
		}
	}
	return [...rows.values()];
}

export function epochProgress(currentEpoch: number | null, completedEpoch: number | null,
	completedBatches: number | null, totalBatches: number | null): number | null {
	if (currentEpoch === null) return completedEpoch;
	if (totalBatches === null || totalBatches <= 0) return completedEpoch ?? Math.max(0, currentEpoch - 1);
	const fraction = Math.min(1, Math.max(0, (completedBatches ?? 0) / totalBatches));
	return Math.max(completedEpoch ?? 0, currentEpoch - 1 + fraction);
}

/** One tab per logical run; untouched queued runs stay in the overview. */
export function activeDashboardRunTabs(
	jobs: RecordValue[],
	logicalRunId: (job: RecordValue) => string,
	isVerification: (job: RecordValue) => boolean
): Array<{ runId: string; job: RecordValue }> {
	const training = jobs.filter((job) => job.action === 'train' && !isVerification(job));
	const keyFor = (job: RecordValue) => logicalRunId(job) || String(job.job_id);
	const started = new Set(training.filter((job) =>
		Boolean(job.started_at) || startedStatuses.has(String(job.status))).map(keyFor));
	return dashboardRunRows(training, logicalRunId, isVerification)
		.filter((job) => activeTrainingStatuses.has(String(job.status))
			&& (job.status !== 'queued' || started.has(keyFor(job))))
		.map((job) => ({ runId: keyFor(job), job }));
}
