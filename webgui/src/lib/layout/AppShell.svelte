<script lang="ts">
	import { asset } from '$app/paths';
	import { appPath } from '$lib/web-paths';
	import { pageGroups, type WorkspacePage } from './navigation';

	export let activePage: WorkspacePage;
	export let catalogPath = appPath('/');
	export let onnavigate: ((page: WorkspacePage) => void) | undefined = undefined;
	export let title: string;
	export let serviceStatus = '';
	export let ready = false;
	export let onrefresh: (() => void) | undefined = undefined;
	export let refreshing = false;
	export let onlogs: (() => void) | undefined = undefined;

	function navigate(event: MouseEvent, page: WorkspacePage) {
		if (!onnavigate || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
		event.preventDefault();
		onnavigate(page);
	}
</script>

<div class="app-shell">
	<aside class="app-sidebar">
		<a class="brand" href={catalogPath} onclick={(event) => navigate(event, 'models')} aria-label="Oracle Builder home">
			<img class="brand-mark" src={asset('/brand/oracle-builder-mark.webp')} alt="" />
			<strong>Oracle Builder</strong>
		</a>
		<nav class="workflow-nav" aria-label="Primary navigation">
			{#each pageGroups as group}
				<p class="nav-label">{group.label}</p>
				{#each group.pages as page}
					<a class:active={activePage === page.id} aria-current={activePage === page.id ? 'page' : undefined}
						href={page.id === 'models' ? catalogPath : appPath(`/#${page.id}`)} onclick={(event) => navigate(event, page.id)}>
						{page.title}
					</a>
				{/each}
			{/each}
		</nav>
	</aside>
	<div class="app-frame">
		<header class="topbar">
			<slot name="heading"><h1>{title}</h1></slot>
			<div class="topbar-actions">
				{#if serviceStatus}<span class:online={ready} class="system-pill" role="status"><i></i>{serviceStatus}</span>{/if}
				{#if onlogs}<button class="quiet-button small" onclick={onlogs}>Service logs</button>{/if}
				{#if onrefresh}<button class="quiet-button small" onclick={onrefresh} disabled={refreshing} aria-busy={refreshing}>Refresh</button>{/if}
			</div>
		</header>
		<main class="workspace"><slot /></main>
	</div>
</div>

<style>
	.brand { padding: .3rem .4rem .6rem; color: white; text-decoration: none; }
	.brand-mark { width: 2.35rem; height: 2.35rem; }
	.workflow-nav a {
		display: block;
		padding: .38rem .6rem;
		border-radius: 4px;
		color: #b9c7d8;
		font-size: .84rem;
		font-weight: 600;
		text-decoration: none;
	}
	.workflow-nav a:hover, .workflow-nav a.active { color: white; background: #ffffff15; }
	.workflow-nav a.active { box-shadow: inset 2px 0 var(--teal); }
	.workflow-nav .nav-label { margin: .65rem 0 .15rem; }
	.topbar { min-height: 0; padding: .5rem var(--workspace-gutter); gap: .55rem; flex-wrap: wrap; }
	.topbar h1 { margin: 0; font-size: 1.2rem; }
	.topbar-actions { flex-wrap: wrap; }
	.workspace { padding: .75rem var(--workspace-gutter) 2rem; }
	.app-frame { --workspace-gutter: clamp(.8rem, 2vw, 1.75rem); }
	@media (max-width: 950px) {
		.workflow-nav { display: flex; flex-wrap: wrap; }
		.workflow-nav a { padding: .35rem .5rem; }
	}
</style>
