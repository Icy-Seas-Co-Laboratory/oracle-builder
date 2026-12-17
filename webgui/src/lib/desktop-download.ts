import { writable } from 'svelte/store';
import { invoke, isTauri } from '@tauri-apps/api/core';

/** The largest payload the webview hands to the native IPC endpoint. */
export const DOWNLOAD_CHUNK_BYTES = 1024 * 1024;

export type DesktopDownloadState = {
	name: string;
	transferredBytes: number;
	expectedBytes?: number;
	phase: 'choosing' | 'downloading' | 'finishing' | 'failed';
	error?: string;
};

export const desktopDownload = writable<DesktopDownloadState | null>(null);

export type NativeDownloadBridge = {
	begin: (input: { suggestedName: string; expectedBytes?: number }) => Promise<string | null>;
	write: (id: string, sequence: number, bytes: Uint8Array) => Promise<void>;
	finish: (id: string, expectedBytes?: number) => Promise<void>;
	abort: (id: string) => Promise<void>;
};

export type DownloadDependencies = {
	bridge: NativeDownloadBridge;
	fetch: typeof fetch;
	onState?: (state: DesktopDownloadState | null) => void;
};

const archivePath = /^\/api\/v1\/(?:datasets|artifacts|inference-runs)\/[^/?#:]+(?::|%3a)download$/i;

const reviewExportPath = /^\/api\/v1\/artifacts\/[^/?#:]+\/evidence\/rois\.sqlite$/i;

export function isArchiveDownload(url: string, base = typeof window === 'undefined' ? 'http://localhost' : window.location.origin) {
	try {
		const target = new URL(url, base);
		if (target.origin !== new URL(base).origin || target.hash) return false;
		if (archivePath.test(target.pathname)) return !target.search;
		const items = target.searchParams.getAll('item_id');
		return reviewExportPath.test(target.pathname) && items.length > 0 && items.length <= 50
			&& [...target.searchParams.keys()].every((key) => key === 'item_id' || key === 'split')
			&& target.searchParams.getAll('split').length <= 1
			&& (!target.searchParams.has('split') || ['test', 'validation', 'combined'].includes(target.searchParams.get('split') ?? ''))
			&& items.every((item) => item.length > 0 && item.length <= 120);
	} catch { return false; }
}

function contentLength(response: Response): number | undefined {
	const header = response.headers.get('content-length');
	if (header === null || !header.trim()) return undefined;
	const value = Number(header);
	return Number.isSafeInteger(value) && value >= 0 ? value : undefined;
}

function suggestedName(response: Response, fallback: string) {
	const disposition = response.headers.get('content-disposition') ?? '';
	const encoded = disposition.match(/filename\*=UTF-8''([^;]+)/i)?.[1];
	const plain = disposition.match(/filename="?([^";]+)"?/i)?.[1];
	const candidate = encoded ? decodeURIComponent(encoded) : plain;
	// The native side independently sanitizes this display hint.  Keep it a
	// filename rather than allowing a response header to make it look like a path.
	return candidate?.replace(/[\\/\0]/g, '_').trim() || fallback;
}

function defaultName(url: string) {
	const pathname = new URL(url, typeof window === 'undefined' ? 'http://localhost' : window.location.origin).pathname;
	if (reviewExportPath.test(pathname)) return 'oracle-roi-review.sqlite';
	const section = pathname.split('/')[3] ?? 'archive';
	if (section === 'datasets') return 'oracle-dataset.sqlite';
	return `${section}-archive.tar.gz`;
}

function aborted(error: unknown, signal: AbortSignal) {
	return signal.aborted || (error instanceof DOMException && error.name === 'AbortError');
}

/**
 * Streams a same-origin archive through the narrow native save protocol.
 * Neither a destination path nor operator credentials enter this module.
 */
export async function downloadToNative(url: string, dependencies: DownloadDependencies, externalSignal?: AbortSignal) {
	const controller = new AbortController();
	let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
	const signal = externalSignal ? AbortSignal.any([externalSignal, controller.signal]) : controller.signal;
	let transferId: string | null = null;
	let settled = false;
	const emit = (state: DesktopDownloadState | null) => dependencies.onState?.(state);
	const cancelReader = () => { void reader?.cancel().catch(() => undefined); };
	signal.addEventListener('abort', cancelReader, { once: true });
	try {
		emit({ name: defaultName(url), transferredBytes: 0, phase: 'choosing' });
		// The chooser is deliberately before the HTTP request: Cancel has no
		// network side effect and the selected destination remains native-only.
		transferId = await dependencies.bridge.begin({ suggestedName: defaultName(url) });
		if (!transferId) { settled = true; emit(null); return { cancelled: true as const }; }

		const response = await dependencies.fetch(url, { credentials: 'same-origin', signal });
		if (!response.ok) throw new Error(`Download failed (${response.status} ${response.statusText}).`);
		const name = suggestedName(response, defaultName(url));
		const expectedBytes = contentLength(response);
		emit({ name, transferredBytes: 0, expectedBytes, phase: 'downloading' });
		if (!response.body) throw new Error('The archive response did not include a readable body.');
		reader = response.body.getReader();
		let transferredBytes = 0;
		let sequence = 0;
		try {
			for (;;) {
				const { done, value } = await reader.read();
				if (done) break;
				if (!value) continue;
				for (let offset = 0; offset < value.byteLength; offset += DOWNLOAD_CHUNK_BYTES) {
					if (signal.aborted) throw new DOMException('The download was cancelled.', 'AbortError');
					const chunk = value.subarray(offset, offset + DOWNLOAD_CHUNK_BYTES);
					await dependencies.bridge.write(transferId, sequence++, chunk);
					if (signal.aborted) throw new DOMException('The download was cancelled.', 'AbortError');
					transferredBytes += chunk.byteLength;
					emit({ name, transferredBytes, expectedBytes, phase: 'downloading' });
				}
			}
		} finally { reader.releaseLock(); reader = undefined; }
		if (signal.aborted) throw new DOMException('The download was cancelled.', 'AbortError');
		emit({ name, transferredBytes, expectedBytes, phase: 'finishing' });
		await dependencies.bridge.finish(transferId, expectedBytes);
		settled = true;
		emit(null);
		return { cancelled: false as const, transferredBytes };
	} catch (error) {
		if (aborted(error, signal)) await reader?.cancel().catch(() => undefined);
		if (transferId) await dependencies.bridge.abort(transferId).catch(() => undefined);
		settled = true;
		if (aborted(error, signal)) { settled = true; emit(null); return { cancelled: true as const }; }
		const message = error instanceof Error ? error.message : typeof error === 'string' ? error : 'The download could not be saved.';
		emit({ name: defaultName(url), transferredBytes: 0, phase: 'failed', error: message });
		throw error;
	} finally {
		signal.removeEventListener('abort', cancelReader);
		if (!settled && transferId) await dependencies.bridge.abort(transferId).catch(() => undefined);
	}
}

export function tauriDownloadBridge(): NativeDownloadBridge | null {
	if (!isTauri()) return null;
	return {
		begin: (input) => invoke<string | null>('download_begin', input),
		// Raw IPC accepts only the binary body and these transfer headers. It is
		// intentionally not a JSON command, so no file path crosses JS.
		write: (id, sequence, bytes) => invoke<number>('download_write', bytes, {
			headers: { 'x-pelagia-download-id': id, 'x-pelagia-download-sequence': String(sequence) }
		}).then(() => undefined),
		finish: (id, expectedBytes) => invoke<void>('download_finish', { id, expectedBytes: expectedBytes ?? null }),
		abort: (id) => invoke<void>('download_abort', { id })
	};
}

let activeController: AbortController | undefined;

export function cancelDesktopDownload() { activeController?.abort(); }

/** Install once at the workspace root. Browser links retain their usual href behavior. */
export function installDesktopDownloadInterception(
	root: Document = document,
	dependencies: { bridge?: NativeDownloadBridge | null; fetch?: typeof fetch } = {}
) {
	const bridge = dependencies.bridge === undefined ? tauriDownloadBridge() : dependencies.bridge;
	if (!bridge) return () => undefined;
	const fetchArchive = dependencies.fetch ?? fetch;
	const click = (event: MouseEvent) => {
		if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
		const target = event.target;
		if (!(target instanceof Element)) return;
		const anchor = target.closest('a[href]') as HTMLAnchorElement | null;
		if (!anchor || !isArchiveDownload(anchor.href)) return;
		event.preventDefault();
		if (activeController) return;
		activeController = new AbortController();
		void downloadToNative(anchor.href, { bridge, fetch: fetchArchive, onState: (state) => desktopDownload.set(state) }, activeController.signal)
			.catch(() => undefined)
			.finally(() => { activeController = undefined; });
	};
	// Run before SvelteKit's document-level navigation handler. If that bubble
	// listener handles the attachment first, WebKit enters its native download
	// policy instead of the bounded Tauri save protocol.
	root.addEventListener('click', click, true);
	return () => root.removeEventListener('click', click, true);
}
