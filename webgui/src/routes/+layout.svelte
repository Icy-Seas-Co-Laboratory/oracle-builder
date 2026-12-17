<script lang="ts">
	import { onMount } from 'svelte';
	import DesktopDownloadShelf from '$lib/DesktopDownloadShelf.svelte';
	import { installDesktopDownloadInterception } from '$lib/desktop-download';
	import '../styles.css';

	onMount(installDesktopDownloadInterception);
</script>

<slot />
<DesktopDownloadShelf />
