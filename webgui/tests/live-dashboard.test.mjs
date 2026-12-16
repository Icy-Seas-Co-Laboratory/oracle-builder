import { expect, it } from 'vitest';
import { activeDashboardRunTabs, dashboardRunRows, epochProgress } from '../src/lib/live-dashboard.ts';

const runId = (job) => job.work_unit?.run_id ?? '';
const isVerification = (job) => job.work_unit?.parameters?.queue_execution?.phase === 'verify';
const job = (job_id, status, run_id, sequence, extras = {}) => ({
	job_id, action: 'train', status, work_unit: { run_id, sequence, parameters: {} }, ...extras
});

it('keeps untouched queued runs in the overview but exposes started queued continuations', () => {
	const tabs = activeDashboardRunTabs([
		job('never-started', 'queued', 'queued-run', 0),
		job('completed-unit', 'completed', 'rollover-run', 0, { started_at: '2026-12-14T00:00:00Z' }),
		job('queued-continuation', 'queued', 'rollover-run', 1)
	], runId, isVerification);

	expect(tabs.map((tab) => [tab.runId, tab.job.job_id])).toEqual([['rollover-run', 'queued-continuation']]);
});

it('collapses active checkpoint units to the newest unit for each logical run', () => {
	const tabs = activeDashboardRunTabs([
		job('unit-0', 'running', 'one-run', 0, { started_at: '2026-12-14T00:00:00Z' }),
		job('unit-1', 'queued', 'one-run', 1),
		job('other-run', 'running', 'other-run', 0, { started_at: '2026-12-14T00:00:00Z' })
	], runId, isVerification);

	expect(tabs.map((tab) => [tab.runId, tab.job.job_id])).toEqual([['one-run', 'unit-1'], ['other-run', 'other-run']]);
});


it('shows one historical row per run while retaining independent verification jobs', () => {
	const verification = {
		job_id: 'verify', action: 'train', status: 'completed',
		work_unit: { run_id: 'stable-run', sequence: 0, parameters: { queue_execution: { phase: 'verify' } } }
	};
	const rows = dashboardRunRows([
		job('checkpoint', 'completed', 'stable-run', 0),
		job('finished', 'indexed', 'stable-run', 1),
		verification
	], runId, isVerification);
	expect(rows.map((entry) => entry.job_id)).toEqual(['finished', 'verify']);
});

it('uses batch position only when the total is known', () => {
	expect(epochProgress(8, 7, 50, null)).toBe(7);
	expect(epochProgress(8, 7, 50, 100)).toBe(7.5);
	expect(epochProgress(8, 8, 0, null)).toBe(8);
});
