<script lang="ts">
	import type { RecordValue } from '$lib/api';

	export let metrics: RecordValue;
	export let label: (key: string) => string;
	export let format: (value: number) => string;
	export let empty: string;
	export let selected: string | undefined = undefined;
	export let onselect: ((key: string) => void) | undefined = undefined;

	const averages = ['macro', 'weighted', 'micro'];
	const measures = ['precision', 'recall', 'f1'];
	const summary = ['accuracy', 'balanced_accuracy', 'sample_count', 'class_count'];
	const agreement = ['cohen_kappa', 'matthews_correlation_coefficient'];
	const calibration = ['log_loss', 'multiclass_brier_score', 'expected_calibration_error'];

	function organize(values: RecordValue) {
		const recorded = new Map(Object.entries(values).filter(
			(entry): entry is [string, number] => typeof entry[1] === 'number' && Number.isFinite(entry[1])
		));
		const take = (keys: string[]) => keys.filter((key) => recorded.has(key));
		const scoreRows = averages.map((average) => ({
			average, keys: measures.map((measure) => `${average}_${measure}`)
		})).filter(({ keys }) => keys.some((key) => recorded.has(key)));
		const ranking = [...recorded.keys()].filter((key) => /^top_\d+_accuracy$/.test(key) || /_(average_precision|roc_auc)$/.test(key));
		const used = new Set([...summary, ...agreement, ...calibration, ...ranking, ...scoreRows.flatMap(({ keys }) => keys)]);
		return {
			recorded, scoreRows,
			summary: take(summary),
			groups: [
				{ name: 'Ranking', keys: ranking.sort((a, b) => a.localeCompare(b, undefined, { numeric: true })) },
				{ name: 'Calibration & agreement', keys: take([...calibration, ...agreement]) },
				{ name: 'Other metrics', keys: [...recorded.keys()].filter((key) => !used.has(key)) },
			].filter(({ keys }) => keys.length)
		};
	}

	$: report = organize(metrics);
</script>

{#snippet metricValue(key: string)}
	{@const value = report.recorded.get(key)}
	{#if value === undefined}
		<span aria-label="Unavailable">—</span>
	{:else if onselect}
		<button type="button" class="metric-value"
			aria-label={`${label(key)}: ${format(value)}`}
			aria-pressed={selected === key} onclick={() => onselect?.(key)}>{format(value)}</button>
	{:else}
		<strong class="metric-value">{format(value)}</strong>
	{/if}
{/snippet}

{#if report.recorded.size}
	<div class="metric-groups">
		{#if report.summary.length}
			{@render metricList({ name: 'Summary', keys: report.summary })}
		{/if}
		{#if report.scoreRows.length}
			<table class="average-scores">
				<caption>Precision, recall & F1</caption>
				<thead><tr><th scope="col">Average</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th></tr></thead>
				<tbody>
					{#each report.scoreRows as row (row.average)}
						<tr>
							<th scope="row">{label(row.average)}</th>
							{#each row.keys as key (key)}<td>{@render metricValue(key)}</td>{/each}
						</tr>
					{/each}
				</tbody>
			</table>
		{/if}
		{#each report.groups as group (group.name)}
			{@render metricList(group)}
		{/each}
	</div>
{:else}
	<p class="empty">{empty}</p>
{/if}

{#snippet metricList(group: { name: string; keys: string[] })}
	<section>
		<h5>{group.name}</h5>
		<dl>
			{#each group.keys as key (key)}
				<div class="metric-row"><dt>{label(key)}</dt><dd>{@render metricValue(key)}</dd></div>
			{/each}
		</dl>
	</section>
{/snippet}

<style>
	.metric-groups {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(min(100%, 14rem), 1fr));
		max-width: 65rem;
		align-items: start;
		column-gap: 1rem;
		row-gap: .7rem;
	}
	.metric-groups, .average-scores { font-size: .75rem; }
	.metric-groups > * { min-width: 0; }
	h5, caption {
		margin: 0;
		padding: 0 0 .25rem;
		border-bottom: 1px solid var(--line);
		text-align: left;
		font-size: .75rem;
		font-weight: 700;
		color: var(--ink);
	}
	dl, dd { margin: 0; }
	.metric-row {
		display: grid;
		grid-template-columns: minmax(0, 1fr) auto;
		gap: .25rem;
		align-items: center;
		border-bottom: 1px solid var(--line);
	}
	dt { color: var(--muted); overflow-wrap: anywhere; }
	.metric-value {
		display: inline-block;
		padding: .24rem .2rem;
		min-height: 0;
		font: inherit;
		font-weight: 650;
		font-variant-numeric: tabular-nums;
		white-space: nowrap;
	}
	button.metric-value { color: var(--teal-dark); background: transparent; border-radius: 3px; }
	button.metric-value:hover:not(:disabled), button.metric-value[aria-pressed='true'] {
		background: var(--teal-soft);
		transform: none;
	}
	.average-scores :is(th, td) {
		padding: .06rem .12rem;
		background: transparent;
		color: var(--muted);
		border-bottom: 1px solid var(--line);
		font-size: inherit;
		letter-spacing: normal;
		text-transform: none;
		text-align: right;
	}
	.average-scores th:first-child { text-align: left; }
	.average-scores thead th { font-size: .67rem; }
	.empty { color: var(--muted); font-size: .75rem; margin: .2rem 0; }
</style>
