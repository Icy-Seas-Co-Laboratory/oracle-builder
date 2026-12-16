<script lang="ts">
	import ModelRunsView from '$lib/models/ModelRunsView.svelte';
	import { appPath } from '$lib/web-paths';
	import { page } from '$app/state';

	const artifactId = $derived(page.params.artifactId);
</script>

<svelte:head>
	<title>Model inspection · Oracle Builder</title>
</svelte:head>

<main class="inspection-page">
	<a class="back-link" href={appPath('/')}>← Model runs</a>
	{#key artifactId}
		<ModelRunsView inspectorOnly focusArtifactId={artifactId} />
	{/key}
</main>

<style>
	.inspection-page { max-width: 1440px; margin: 0 auto; padding: 2rem; }
	.back-link { display: inline-block; margin-bottom: 1rem; color: var(--teal-dark); font-weight: 700; text-decoration: none; }
	.back-link:hover { text-decoration: underline; }
	@media (max-width: 650px) { .inspection-page { padding: 1rem; } }
</style>
