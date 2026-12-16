<script lang="ts">
	import { tick } from 'svelte';
	import type { RecordValue } from '$lib/api';
	import { describeModel } from './model-description';

	export let detail: RecordValue;
	export let architecture: RecordValue | null = null;

	let status = '';
	let manualText = '';
	let manualInput: HTMLTextAreaElement;

	function copySelectedText(text: string): boolean {
		const previousFocus = document.activeElement;
		const input = document.createElement('textarea');
		input.value = text;
		input.readOnly = true;
		input.style.cssText = 'position:fixed;left:0;top:0;opacity:0;pointer-events:none';
		document.body.appendChild(input);
		try {
			input.focus({ preventScroll: true });
			input.select();
			return document.execCommand?.('copy') === true;
		} catch {
			return false;
		} finally {
			input.remove();
			if (previousFocus instanceof HTMLElement) previousFocus.focus({ preventScroll: true });
		}
	}

	async function copyDescription() {
		const text = describeModel(detail, architecture);
		try {
			if (navigator.clipboard?.writeText) {
				await navigator.clipboard.writeText(text);
				status = 'Model description copied.';
				manualText = '';
				return;
			}
		} catch {
			// Clipboard permission can be denied even in a secure context.
		}
		if (copySelectedText(text)) {
			status = 'Model description copied.';
			manualText = '';
			return;
		}
		manualText = text;
		status = 'Copy the selected JSON using your keyboard.';
		await tick();
		manualInput?.focus();
		manualInput?.select();
	}
</script>

<div class="model-copy">
	<button type="button" class="secondary small" on:click={copyDescription}>Copy model JSON</button>
	{#if status}<p class="copy-status" role="status">{status}</p>{/if}
	{#if manualText}
		<textarea aria-label="Model description JSON" bind:this={manualInput} value={manualText} rows="8" readonly></textarea>
	{/if}
</div>

<style>
	.model-copy { position: relative; }
	.copy-status { margin: .3rem 0 0; color: var(--muted); font-size: .75rem; }
	textarea { display: block; width: min(23rem, 72vw); margin-top: .4rem; font: .75rem ui-monospace, monospace; }
</style>
