<script lang="ts">
	import { desktopDownload, cancelDesktopDownload, type DesktopDownloadState } from '$lib/desktop-download';
	import { tick } from 'svelte';

	const bytes = (value: number) => value < 1024 ? `${value} B` : value < 1024 * 1024 ? `${(value / 1024).toFixed(1)} KiB` : `${(value / (1024 * 1024)).toFixed(1)} MiB`;
	let dialog: HTMLDialogElement;
	$: void syncDialog($desktopDownload);
	async function syncDialog(state: DesktopDownloadState | null) {
		await tick();
		if (!dialog) return;
		// The native picker is still active during `choosing`; opening only after
		// it returns keeps this dialog above any scientific detail dialog.
		if (state && state.phase !== 'choosing' && !dialog.open) dialog.showModal();
		if (!state && dialog.open) dialog.close();
	}
</script>

<dialog bind:this={dialog} class="download-shelf" aria-live="polite" aria-label="Archive download" on:cancel|preventDefault={() => $desktopDownload?.phase !== 'finishing' && cancelDesktopDownload()}>
	{#if $desktopDownload && $desktopDownload.phase !== 'choosing'}
		<div><strong>{$desktopDownload.name}</strong><span>{$desktopDownload.phase === 'finishing' ? 'Committing transfer…' : $desktopDownload.phase === 'failed' ? $desktopDownload.error : `${bytes($desktopDownload.transferredBytes)}${$desktopDownload.expectedBytes !== undefined ? ` / ${bytes($desktopDownload.expectedBytes)}` : ''}`}</span></div>
		{#if $desktopDownload.phase === 'downloading' && $desktopDownload.expectedBytes !== undefined}<progress max={$desktopDownload.expectedBytes} value={$desktopDownload.transferredBytes} aria-label="Archive download progress"></progress>{/if}
		{#if $desktopDownload.phase === 'downloading'}<button class="secondary small" on:click={cancelDesktopDownload}>Cancel</button>{:else if $desktopDownload.phase === 'finishing'}<button class="secondary small" disabled>Saving…</button>{:else if $desktopDownload.phase === 'failed'}<button class="secondary small" on:click={() => dialog.close()}>Close</button>{/if}
	{/if}
</dialog>

<style>
	.download-shelf[open] { width: min(27rem, calc(100vw - 1.5rem)); display: grid; grid-template-columns: minmax(14rem, 22rem) auto; gap: .7rem; align-items: center; padding: .8rem 1rem; border: 1px solid var(--line, #ccd6de); border-radius: .7rem; background: var(--panel, #fff); color: inherit; box-shadow: 0 10px 28px #18232b33; }
	.download-shelf::backdrop { background: #18232b33; }
	.download-shelf div { display: grid; gap: .2rem; min-width: 0; }
	.download-shelf strong, .download-shelf span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
	.download-shelf span { font-size: .82rem; color: var(--muted, #52636e); }
	.download-shelf progress { grid-column: 1 / -1; width: 100%; height: .35rem; }
	@media (max-width: 640px) { .download-shelf { left: .75rem; right: .75rem; bottom: .75rem; grid-template-columns: minmax(0, 1fr) auto; } }
</style>
