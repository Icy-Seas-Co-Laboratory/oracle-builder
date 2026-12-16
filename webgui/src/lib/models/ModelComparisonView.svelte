<script lang="ts">
	import { onMount } from 'svelte';
	import { type RecordValue } from '$lib/api';
	import { formatNumber } from '$lib/number-format';
	import { modelCatalogClient } from './catalog-client';
	import { comparisonDeltaTone, exactPosthocComparison } from './posthoc-comparison';

	export let artifactIds: string[] = [];
	export let onback: () => void = () => {};
	export let onfailure: (message: string) => void = () => {};
	type View = 'metrics' | 'architecture' | 'benchmark' | 'plots';
	type Direction = 'asc' | 'desc';
	const object = (value: unknown): Record<string, any> => value && typeof value === 'object' ? value as Record<string, any> : {};
	const array = (value: unknown) => Array.isArray(value) ? value as RecordValue[] : [];
	const text = (value: unknown) => value == null || value === '' ? '—' : String(value);
	const number = (value: unknown): number | null => {
		if (value === null || value === undefined || value === '' || typeof value === 'boolean') return null;
		const result = Number(value); return Number.isFinite(result) ? result : null;
	};
	function tensorElements(value: unknown): number | null {
		const shape: unknown[] = Array.isArray(value) ? value : Array.isArray(object(value).shape) ? object(value).shape as unknown[] : [];
		const dimensions = shape.map((item: unknown) => number(item));
		if (!dimensions.length || dimensions.some((item) => item === null || item <= 0)) return null;
		return (dimensions as number[]).reduce((total: number, dimension: number) => total * dimension, 1);
	}
	function scalar(row: RecordValue, key: string): unknown {
		const artifact = object(row.artifact);
		const rawFacts = object(row.facts);
		const facts = { ...object(artifact.facts), ...object(rawFacts.facts), ...rawFacts };
		const performance = object(row.performance);
		const benchmark = object(performance.benchmark ?? object(object(row.manifest).summary).performance);
		const modelParameters = object(performance.model_parameters);
		if (key.startsWith('epoch:')) return object(row.latest_training_epoch)[key.slice('epoch:'.length)];
		switch (key) {
			case 'inference_time_ms': return benchmark.approximate_sample_latency_ms;
			case 'benchmark_batch_size': return performance.batch_size;
			case 'benchmark_device':
				return array(performance.physical_devices).map((device) => text(device.name ?? device.type)).join(', ');
			case 'benchmark_throughput': return benchmark.throughput_samples_per_second;
			case 'p95_batch_latency_ms': return object(benchmark.batch_latency_ms).p95;
			case 'trainable_parameters': return modelParameters.trainable ?? facts.trainable_parameters;
			case 'parameter_count': return modelParameters.total ?? facts.parameter_count ?? artifact.parameter_count;
			case 'input_tensor_size':
				return tensorElements(performance.input_shape ?? facts.input_shape ?? artifact.input_shape);
			case 'evaluation_head': return artifact.evaluation_head ?? facts.evaluation_head;
			case 'evaluation_split': return object(artifact.protocol).split;
			case 'name': case 'architecture': case 'variant': case 'task': case 'dataset_id':
			case 'input_shape': case 'training_set': case 'training_seconds':
				return row[key] ?? artifact[key] ?? facts[key] ?? object(row.runtime)[key];
			default: return object(artifact.metrics)[key] ?? object(object(row.posthoc).metrics)[key] ?? object(row.metrics)[key];
		}
	}
	let members: RecordValue[] = [], architectures: Record<string, RecordValue> = {}, groups: RecordValue[] = [];
	let selectedGroup = '', baseline = '', name = '', note = '', plotX = 'trainable_parameters', plotY = 'accuracy', sortKey = 'name';
	let loading = true, saving = false, view: View = 'metrics', sortDirection: Direction = 'asc';
	let metricScope: 'evaluation' | 'epoch' = 'evaluation';
	let sortedRows: RecordValue[] = [];
	let plottedRows: { member: RecordValue; x: number; y: number }[] = [];
	const memberId = (member: RecordValue) => String(member.artifact_id ?? member.id);
	const modelName = (member: RecordValue) => text(scalar(member, 'name') ?? member.artifact_id);
	async function details(id: string) { const detail = await modelCatalogClient.artifactDetail(id); return { ...object(detail.artifact), ...object(detail.facts), ...detail }; }
	async function architecture() { architectures = Object.fromEntries(await Promise.all(members.map(async (member) => { try { return [memberId(member), await modelCatalogClient.artifactArchitectureView(memberId(member))]; } catch { return [memberId(member), {}]; } }))); }
	async function loadGroup(id: string) { if (!id) return; loading = true; try { const group = await modelCatalogClient.comparisonGroup(id); members = await Promise.all(array(group.members).map(async (member) => { const artifact = object(member.artifact); try { return { ...artifact, ...member, ...await details(String(member.artifact_id ?? artifact.artifact_id)) }; } catch { return { ...artifact, ...member }; } })); baseline = String(group.baseline_artifact_id ?? members[0]?.artifact_id ?? ''); await architecture(); } catch (error) { onfailure(error instanceof Error ? error.message : 'Could not load comparison group.'); } finally { loading = false; } }
	async function loadDirect() { loading = true; try { members = await Promise.all(artifactIds.map(details)); baseline = artifactIds[0] ?? ''; await architecture(); } catch (error) { onfailure(error instanceof Error ? error.message : 'Could not load selected models.'); } finally { loading = false; } }
	function metrics(rows: RecordValue[]) {
		const keys = new Set(rows.flatMap((member) => [
			...Object.keys(object(member.metrics)),
			...Object.keys(object(object(member.artifact).metrics)),
			...Object.keys(object(object(member.posthoc).metrics))
		]));
		const priority = ['accuracy', 'macro_f1', 'balanced_accuracy', 'loss', 'log_loss', 'weighted_f1'];
		return [...priority, ...keys].filter((key, index, ordered) =>
			ordered.indexOf(key) === index && !/(^|_)(count|support)(_|$)/.test(key)
			&& rows.some((row) => number(scalar(row, key)) !== null)).slice(0, 14);
	}
	function epochMetrics(rows: RecordValue[]) {
		const keys = new Set(rows.flatMap((row) => Object.keys(object(row.latest_training_epoch))));
		const priority = ['loss', 'val_loss', 'accuracy', 'val_accuracy', 'macro_f1', 'val_macro_f1'];
		return [...priority, ...keys].filter((key, index, ordered) =>
			keys.has(key) && ordered.indexOf(key) === index && !['epoch', 'batch', 'step'].includes(key))
			.slice(0, 14).map((key) => `epoch:${key}`);
	}
	const benchmarkKeys = [
		'inference_time_ms', 'p95_batch_latency_ms', 'benchmark_throughput', 'benchmark_batch_size',
		'benchmark_device', 'trainable_parameters', 'parameter_count', 'input_tensor_size', 'training_seconds'
	];
	const architectureKeys = ['architecture', 'variant', 'task', 'dataset_id', 'input_shape', 'input_tensor_size', 'parameter_count', 'trainable_parameters'];
	const numericAxes = ['trainable_parameters', 'inference_time_ms', 'input_tensor_size', 'benchmark_throughput', 'p95_batch_latency_ms', 'training_seconds'];
	function sort(key: string) {
		if (sortKey === key) sortDirection = sortDirection === 'asc' ? 'desc' : 'asc';
		else { sortKey = key; sortDirection = 'asc'; }
	}
	function sorted(rows: RecordValue[], key: string, direction: Direction) {
		return [...rows].sort((a, b) => {
			const av = key === 'name' ? modelName(a) : scalar(a, key);
			const bv = key === 'name' ? modelName(b) : scalar(b, key);
			if (av == null || av === '') return bv == null || bv === '' ? modelName(a).localeCompare(modelName(b)) : 1;
			if (bv == null || bv === '') return -1;
			const an = number(av), bn = number(bv);
			const order = an !== null && bn !== null ? an - bn
				: String(av).localeCompare(String(bv), undefined, { numeric: true, sensitivity: 'base' });
			return order ? (direction === 'asc' ? order : -order) : modelName(a).localeCompare(modelName(b));
		});
	}
	const indicator = (key: string, selected: string, direction: Direction) =>
		key === selected ? direction === 'asc' ? ' ▲' : ' ▼' : '';
	const ariaSort = (key: string, selected: string, direction: Direction) =>
		key === selected ? direction === 'asc' ? 'ascending' : 'descending' : undefined;
	const headings: Record<string, string> = {
		inference_time_ms: 'Approx. sample latency (ms)', p95_batch_latency_ms: 'P95 batch latency (ms)',
		benchmark_throughput: 'Throughput (samples/s)', benchmark_batch_size: 'Batch size', benchmark_device: 'Device',
		input_tensor_size: 'Input tensor elements', trainable_parameters: 'Trainable parameters', training_seconds: 'Training duration (s)'
	};
	function heading(key: string) {
		if (key.startsWith('epoch:val_')) return `Validation ${key.slice('epoch:val_'.length).replaceAll('_', ' ')}`;
		if (key.startsWith('epoch:')) return `Training ${key.slice('epoch:'.length).replaceAll('_', ' ')}`;
		return headings[key] ?? key.replaceAll('_', ' ');
	}
	function delta(member: RecordValue, key: string, reference: RecordValue | undefined) {
		const current = number(scalar(member, key));
		const base = reference ? number(scalar(reference, key)) : null;
		return current !== null && base !== null ? current - base : null;
	}
	const deltaTone = (metric: string, difference: number | null, rows: RecordValue[]) =>
		metric.startsWith('epoch:') ? 'neutral' : comparisonDeltaTone(rows, metric, difference);
	function metricContext(member: RecordValue, scope: 'evaluation' | 'epoch'): string {
		if (scope === 'epoch') {
			const provenance = object(member.history_provenance);
			const dataset = provenance.source_dataset_id ?? member.neural_dataset_id ?? scalar(member, 'training_set');
			const epoch = number(object(member.latest_training_epoch).epoch);
			const history = provenance.source_artifact_id ? 'Source model epoch' : 'Epoch';
			return `${text(dataset)} · ${history} ${epoch === null ? '—' : epoch + 1}`;
		}
		const dataset = scalar(member, 'training_set') ?? scalar(member, 'dataset_id');
		return `${text(dataset)} · ${text(scalar(member, 'evaluation_head') ?? 'Evaluation head not recorded')} · ${text(scalar(member, 'evaluation_split') ?? 'Split not recorded')}`;
	}
	function modules(member: RecordValue) { const response = object(architectures[memberId(member)]); return array(object(response.architecture ?? response).modules); }
	function plotRows(rows: RecordValue[], xKey: string, yKey: string) { return rows.map((member) => ({ member, x: number(scalar(member, xKey)), y: number(scalar(member, yKey)) })).filter((row): row is { member: RecordValue; x: number; y: number } => row.x !== null && row.y !== null); }
	function point(value: number, values: number[]) { const low = Math.min(...values), high = Math.max(...values); return high === low ? 50 : 10 + ((value - low) / (high - low)) * 80; }
	$: baselineMember = members.find((member) => memberId(member) === baseline);
	$: evaluationColumns = metrics(members);
	$: epochColumns = epochMetrics(members);
	$: metricColumns = metricScope === 'epoch' ? epochColumns : evaluationColumns;
	$: benchmarks = benchmarkKeys.filter((key) => members.some((member) => scalar(member, key) != null && scalar(member, key) !== ''));
	$: plotOptions = [...numericAxes.filter((key) => benchmarks.includes(key)), ...evaluationColumns, ...epochColumns];
	$: if (plotOptions.length && !plotOptions.includes(plotX)) plotX = plotOptions[0];
	$: if (plotOptions.length && !plotOptions.includes(plotY)) plotY = evaluationColumns[0] ?? epochColumns[0] ?? plotOptions[0];
	$: sortedRows = sorted(members, sortKey, sortDirection);
	$: plottedRows = plotRows(members, plotX, plotY);
	async function save() { if (members.length < 2) return; saving = true; try { const ids = members.map(memberId); await modelCatalogClient.createComparisonGroup({ name: name || 'Model comparison', description: note, baseline_artifact_id: baseline || ids[0], members: ids.map((artifact_id) => ({ artifact_id, relationship_label: artifact_id === baseline ? 'baseline' : 'comparison' })) }); groups = (await modelCatalogClient.comparisonGroups()).comparison_groups; } catch (error) { onfailure(error instanceof Error ? error.message : 'Could not save comparison.'); } finally { saving = false; } }
	onMount(async () => { try { groups = (await modelCatalogClient.comparisonGroups()).comparison_groups; } catch { /* saving remains available */ } if (artifactIds.length) await loadDirect(); else if (groups.length) { selectedGroup = String(groups[0].comparison_group_id); await loadGroup(selectedGroup); } else loading = false; });
</script>

<section class="compare-hero"><button class="back" on:click={onback}>← Model runs</button><p class="eyebrow">MODEL COMPARISON</p><h2>Compare evidence across model runs.</h2><p>Architecture, training evidence, and benchmark evidence remain distinct so a score retains its context.</p></section>
{#if groups.length}<section class="group-picker"><label>Saved comparison<select bind:value={selectedGroup} on:change={() => loadGroup(selectedGroup)}>{#each groups as group}<option value={String(group.comparison_group_id)}>{text(group.name)}</option>{/each}</select></label></section>{/if}
{#if loading}<section class="comparison-surface"><p class="empty">Loading comparison evidence…</p></section>{:else if members.length < 2}<section class="comparison-surface"><h2>Select two model runs to compare</h2><p>Return to Model Runs, select candidates, then choose Compare selected.</p><button on:click={onback}>Browse model runs</button></section>{:else}
	<section class="comparison-surface overview"><div><span>Models</span><strong>{members.length}</strong></div><div><span>Baseline</span><strong>{baselineMember ? modelName(baselineMember) : '—'}</strong></div><div><span>Metric columns</span><strong>{metricColumns.length}</strong></div><div><span>Direct ranking</span><strong>{exactPosthocComparison(members) ? 'Supported' : 'Review provenance'}</strong></div></section>
	<nav class="comparison-tabs" aria-label="Comparison views"><button class:active={view === 'metrics'} aria-current={view === 'metrics' ? 'page' : undefined} on:click={() => view = 'metrics'}>Training metrics</button><button class:active={view === 'architecture'} aria-current={view === 'architecture' ? 'page' : undefined} on:click={() => view = 'architecture'}>Architecture</button><button class:active={view === 'benchmark'} aria-current={view === 'benchmark' ? 'page' : undefined} on:click={() => view = 'benchmark'}>Benchmarks</button><button class:active={view === 'plots'} aria-current={view === 'plots' ? 'page' : undefined} on:click={() => view = 'plots'}>Visual analysis</button></nav>
	{#if view === 'metrics'}<section class="comparison-surface"><header><div><h2>Training metrics</h2><p>Compare held-out results or the last recorded training epoch. Deltas use the selected baseline.</p></div><div class="plot-controls"><label>Evidence<select bind:value={metricScope}><option value="evaluation">Held-out evaluation</option><option value="epoch">Final training epoch</option></select></label><label>Baseline<select bind:value={baseline}>{#each members as member}<option value={memberId(member)}>{modelName(member)}</option>{/each}</select></label></div></header>{#if metricColumns.length}<div class="scroll"><table><thead><tr><th scope="col" aria-sort={ariaSort('name', sortKey, sortDirection)}><button on:click={() => sort('name')}>Model{indicator('name', sortKey, sortDirection)}</button></th>{#each metricColumns as metric}<th scope="col" aria-sort={ariaSort(metric, sortKey, sortDirection)}><button on:click={() => sort(metric)}>{heading(metric)}{indicator(metric, sortKey, sortDirection)}</button></th>{/each}</tr></thead><tbody>{#each sortedRows as member}<tr class:baseline={memberId(member) === baseline}><td><strong>{modelName(member)}</strong><small>{metricContext(member, metricScope)}</small></td>{#each metricColumns as metric}
				{@const difference = delta(member, metric, baselineMember)}
				{@const tone = deltaTone(metric, difference, members)}
				<td><strong>{formatNumber(scalar(member, metric))}</strong>{#if difference !== null}
					<small class:positive={tone === 'positive'} class:negative={tone === 'negative'}>{difference > 0 ? '+' : ''}{formatNumber(difference)}</small>
				{/if}</td>
			{/each}</tr>{/each}</tbody></table></div>{:else}<p class="empty">No values were recorded for this evidence view.</p>{/if}</section>
	{:else if view === 'architecture'}<section class="comparison-surface"><header><div><h2>Architecture</h2><p>Recorded construction and input details. Click headers to sort.</p></div></header><div class="scroll"><table><thead><tr><th scope="col" aria-sort={ariaSort('name', sortKey, sortDirection)}><button on:click={() => sort('name')}>Model{indicator('name', sortKey, sortDirection)}</button></th>{#each architectureKeys as key}<th scope="col" aria-sort={ariaSort(key, sortKey, sortDirection)}><button on:click={() => sort(key)}>{heading(key)}{indicator(key, sortKey, sortDirection)}</button></th>{/each}</tr></thead><tbody>{#each sortedRows as member}<tr><td><strong>{modelName(member)}</strong></td>{#each architectureKeys as key}<td>{text(scalar(member, key))}</td>{/each}</tr>{/each}</tbody></table></div><div class="module-summary">{#each sortedRows as member}<article><strong>{modelName(member)}</strong><p>{#each modules(member) as module, index}{index ? ' → ' : ''}{text(object(module).label ?? object(module).name ?? object(module).type ?? module)}{/each}{#if !modules(member).length}Architecture modules unavailable{/if}</p></article>{/each}</div></section>
	{:else if view === 'benchmark'}<section class="comparison-surface"><header><div><h2>Benchmark data</h2><p>Approximate sample latency is amortized over the recorded batch. Device and batch context stay with every value. Click headers to sort.</p></div></header>{#if benchmarks.length}<div class="scroll"><table><thead><tr><th scope="col" aria-sort={ariaSort('name', sortKey, sortDirection)}><button on:click={() => sort('name')}>Model{indicator('name', sortKey, sortDirection)}</button></th>{#each benchmarks as key}<th scope="col" aria-sort={ariaSort(key, sortKey, sortDirection)}><button on:click={() => sort(key)}>{heading(key)}{indicator(key, sortKey, sortDirection)}</button></th>{/each}</tr></thead><tbody>{#each sortedRows as member}<tr><td><strong>{modelName(member)}</strong></td>{#each benchmarks as key}<td>{typeof scalar(member, key) === 'string' ? text(scalar(member, key)) : formatNumber(scalar(member, key))}</td>{/each}</tr>{/each}</tbody></table></div>{:else}<p class="empty">No benchmark timings, parameter counts, or input tensor measurements are recorded for these models yet.</p>{/if}</section>
	{:else}<section class="comparison-surface"><header><div><h2>Visual analysis</h2><p>Each mark represents one model. Models missing either value are omitted.</p></div><div class="plot-controls"><label>X<select bind:value={plotX}>{#each plotOptions as key}<option value={key}>{heading(key)}</option>{/each}</select></label><label>Y<select bind:value={plotY}>{#each plotOptions as key}<option value={key}>{heading(key)}</option>{/each}</select></label></div></header>{#if plottedRows.length > 1}<div class="scatter" role="img" aria-label={`${heading(plotY)} versus ${heading(plotX)}`}><span class="axis-y">{heading(plotY)}</span><span class="axis-x">{heading(plotX)}</span>{#each plottedRows as row}<span class:baseline={memberId(row.member) === baseline} class="point" style={`left:${point(row.x, plottedRows.map((item) => item.x))}%;bottom:${point(row.y, plottedRows.map((item) => item.y))}%`} title={`${modelName(row.member)}. ${heading(plotX)}: ${formatNumber(row.x)}. ${heading(plotY)}: ${formatNumber(row.y)}.`}>{modelName(row.member).slice(0, 2)}</span>{/each}</div><div class="plot-key">{#each plottedRows as row}<span><i class:baseline={memberId(row.member) === baseline}></i>{modelName(row.member)}</span>{/each}</div><details class="plot-values"><summary>Plot values</summary><div class="scroll"><table><thead><tr><th scope="col">Model</th><th scope="col">{heading(plotX)}</th><th scope="col">{heading(plotY)}</th></tr></thead><tbody>{#each plottedRows as row}<tr><th scope="row">{modelName(row.member)}</th><td>{formatNumber(row.x)}</td><td>{formatNumber(row.y)}</td></tr>{/each}</tbody></table></div></details>{:else}<p class="empty">Choose two recorded numeric fields shared by at least two models to draw a plot.</p>{/if}</section>{/if}
	<section class="comparison-surface save"><div><h2>Save this comparison</h2><p>Saved groups retain the analytical relationship without changing artifacts.</p></div><label>Name<input bind:value={name} placeholder="e.g. classifier study" /></label><label>Context<textarea rows="2" bind:value={note} placeholder="What decision does this compare?"></textarea></label><button disabled={saving} on:click={save}>{saving ? 'Saving…' : 'Save comparison group'}</button></section>
{/if}

<style>
	.compare-hero{padding:1.55rem 0 1.1rem}.compare-hero h2{margin:.1rem 0 .4rem;font-size:clamp(1.55rem,3.2vw,2.35rem)}.compare-hero p{max-width:700px}.back{margin-bottom:1rem;padding:0;color:#17675d;background:none}.back:hover{background:none;text-decoration:underline}.group-picker{display:flex;justify-content:flex-end;margin-bottom:.75rem}.group-picker label{width:min(360px,100%)}.comparison-surface{margin-bottom:1rem;padding:1.15rem;background:white;border:1px solid var(--line);border-radius:11px;box-shadow:var(--shadow)}.comparison-surface header{display:flex;justify-content:space-between;gap:1rem;margin-bottom:1rem}.comparison-surface h2{margin:.15rem 0}.comparison-surface header p{margin:0;font-size:.82rem}.comparison-surface header label{min-width:190px;font-size:.7rem}.comparison-surface header select{min-height:2.1rem}.overview{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1px;padding:1px;background:var(--line);overflow:hidden}.overview div{padding:1rem;background:#fbfcfc}.overview span{display:block;color:var(--muted);font-size:.68rem;text-transform:uppercase}.overview strong{display:block;margin-top:.35rem;color:#1d464c;font-size:1.05rem}.comparison-tabs{display:flex;flex-wrap:wrap;gap:.2rem;margin:1rem 0;border-bottom:1px solid var(--line)}.comparison-tabs button{padding:.6rem .75rem;border:0;border-bottom:2px solid transparent;border-radius:0;background:transparent;color:var(--muted)}.comparison-tabs button.active{border-bottom-color:#17675d;color:#17675d;background:#eff8f6}.scroll{overflow:auto}.scroll table{min-width:740px}.scroll th button{padding:0;border:0;background:none;color:inherit;font:inherit;font-weight:700;text-align:left}.scroll tr.baseline{background:#eaf7f3}.scroll small{display:block;margin-top:.22rem;color:#778d91;font-size:.68rem}.scroll small.positive{color:#157164}.scroll small.negative{color:#a13d44}.module-summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:.6rem;margin-top:1rem}.module-summary article{padding:.75rem;border:1px solid var(--line);border-radius:7px;background:#fbfcfc}.module-summary p{margin:.35rem 0 0;font-size:.78rem;color:var(--muted)}.plot-controls{display:flex;gap:.5rem}.plot-controls label{min-width:135px}.scatter{position:relative;height:330px;margin:.5rem 2rem 2.5rem 2.5rem;border-left:1px solid #5d7477;border-bottom:1px solid #5d7477;background:linear-gradient(#edf3f1 1px,transparent 1px),linear-gradient(90deg,#edf3f1 1px,transparent 1px);background-size:20% 20%}.axis-x,.axis-y{position:absolute;color:var(--muted);font-size:.72rem}.axis-x{bottom:-1.65rem;left:40%}.axis-y{top:45%;left:-2.2rem;transform:rotate(-90deg)}.point{position:absolute;transform:translate(-50%,50%);width:2.25rem;height:2.25rem;border:2px solid #17675d;border-radius:50%;display:grid;place-items:center;background:#e3f3ef;color:#17675d;font-size:.62rem;font-weight:800;cursor:default}.point.baseline{border-color:#76551c;background:#fff3d8;color:#76551c}.plot-key{display:flex;flex-wrap:wrap;gap:.55rem;font-size:.75rem}.plot-values{margin-top:.75rem}.plot-key span{display:flex;gap:.3rem;align-items:center}.plot-key i{width:.55rem;height:.55rem;border-radius:50%;background:#17675d}.plot-key i.baseline{background:#76551c}.save{display:grid;grid-template-columns:1.1fr 1fr 1fr auto;gap:.75rem;align-items:end}.save p{margin:0;font-size:.8rem}.save label{font-size:.7rem}.save input,.save textarea{min-height:2.25rem}@media(max-width:720px){.overview{grid-template-columns:repeat(2,1fr)}.save{grid-template-columns:1fr}.comparison-surface header{display:grid}.comparison-surface header label{min-width:0}.plot-controls{flex-wrap:wrap}.scatter{margin-left:1.5rem}}
</style>
