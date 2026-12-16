<script lang="ts">
	import { onMount } from 'svelte';
	import { page } from '$app/state';
	import ModelRunsView from '$lib/models/ModelRunsView.svelte';
	import DesktopDownloadShelf from '$lib/DesktopDownloadShelf.svelte';
	import { installDesktopDownloadInterception } from '$lib/desktop-download';
	import { appPath } from '$lib/web-paths';

	const artifactId = $derived(page.params.artifactId);
	const search = $derived(page.url.searchParams.get('search'));
	const catalogPath = $derived(search ? appPath(`/?${new URLSearchParams({ search })}`) : appPath('/'));

	onMount(installDesktopDownloadInterception);

	function compare(artifactIds: string[]) {
		const query = new URLSearchParams();
		for (const id of artifactIds) query.append('artifact', id);
		window.location.assign(appPath(`/?${query}#comparison`));
	}
</script>

<svelte:head>
	<title>Model details · Oracle Builder</title>
</svelte:head>

<main class="inspection-page">
	<nav aria-label="Catalog"><a class="back-link" href={catalogPath}>← Model runs</a></nav>
	{#key artifactId}
		<ModelRunsView inspectorOnly focusArtifactId={artifactId} oncompare={compare} />
	{/key}
</main>
<DesktopDownloadShelf />

<style>
	.inspection-page { max-width: 1440px; margin: 0 auto; padding: 1rem clamp(1rem, 3vw, 2.75rem); }
	.back-link { display: inline-block; margin-bottom: .8rem; color: var(--teal-dark); font-weight: 650; }
</style>
