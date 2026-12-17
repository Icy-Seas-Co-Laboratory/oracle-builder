<script lang="ts">
	import { page } from '$app/state';
	import ModelRunsView from '$lib/models/ModelRunsView.svelte';
	import AppShell from '$lib/layout/AppShell.svelte';
	import { appPath } from '$lib/web-paths';
	import { detailSections, evaluationSplitLabels, modelDetailPath, type DetailSection } from '$lib/models/model-detail-paths';
	import type { EvaluationSplit } from '$lib/api';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();

	const artifactId = $derived(data.artifactId);
	const search = $derived(page.url.searchParams.get('search'));
	const catalogPath = $derived(search ? appPath(`/?${new URLSearchParams({ search })}`) : appPath('/'));

	const sectionHref = (section: DetailSection) => modelDetailPath(artifactId, section, search);
	const splitHref = (split: EvaluationSplit) => modelDetailPath(artifactId, 'evaluation', search, split);

	function compare(artifactIds: string[]) {
		const query = new URLSearchParams();
		for (const id of artifactIds) query.append('artifact', id);
		window.location.assign(appPath(`/?${query}#comparison`));
	}
</script>

<svelte:head>
	<title>Model details · Oracle Builder</title>
</svelte:head>

<AppShell activePage="models" title="Model details" {catalogPath}>
	<nav slot="heading" class="breadcrumbs" aria-label="Breadcrumb">
		<a href={catalogPath}>Model Runs</a><span aria-hidden="true">/</span>
		{#if data.section !== 'overview'}
			<a href={sectionHref('overview')}>Model details</a><span aria-hidden="true">/</span>
		{/if}
		{#if data.section === 'evaluation' && data.split}
			<a href={sectionHref('evaluation')}>Evaluation</a><span aria-hidden="true">/</span>
			<span aria-current="page">{evaluationSplitLabels[data.split]}</span>
		{:else}
			<span aria-current="page">{data.section === 'overview' ? 'Model details' : detailSections[data.section].label}</span>
		{/if}
	</nav>
	{#key artifactId}
		<ModelRunsView inspectorOnly focusArtifactId={artifactId} routeTab={data.section} reviewSplit={data.split} {sectionHref} {splitHref} inferenceResultId={data.inferenceRun} inferenceResultHref={(id) => modelDetailPath(artifactId, 'inference', search, undefined, id)} oncompare={compare} />
	{/key}
</AppShell>

<style>
	.breadcrumbs { display: flex; align-items: baseline; flex-wrap: wrap; gap: .4rem; color: var(--muted); font-size: .84rem; }
	.breadcrumbs a { color: var(--teal-dark); font-weight: 650; }
</style>
