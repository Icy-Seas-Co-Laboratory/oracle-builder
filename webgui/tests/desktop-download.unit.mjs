import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const source = fileURLToPath(new URL('../src/lib/desktop-download.ts', import.meta.url));
const compiled = await build({ entryPoints: [source], bundle: true, format: 'esm', platform: 'browser', write: false, target: 'es2022' });
const download = await import(`data:text/javascript;base64,${Buffer.from(compiled.outputFiles[0].text).toString('base64')}`);

function streamResponse(chunks, headers = {}) {
	return new Response(new ReadableStream({ start(controller) { for (const chunk of chunks) controller.enqueue(chunk); controller.close(); } }), { headers });
}

class BrowserElement {
	constructor(anchor) { this.anchor = anchor ?? this; }
	closest(selector) { return selector === 'a[href]' ? this.anchor : null; }
}

class BrowserAnchor extends BrowserElement {
	constructor(href, attributes = new Set()) {
		super();
		this.href = href;
		this.attributes = attributes;
		this.target = '';
	}
	hasAttribute(name) { return this.attributes.has(name); }
}

class BrowserDocument {
	listeners = [];
	addEventListener(type, listener, capture = false) {
		this.listeners.push({ type, listener, capture: capture === true || capture?.capture === true });
	}
	removeEventListener(type, listener, capture = false) {
		const captured = capture === true || capture?.capture === true;
		this.listeners = this.listeners.filter((entry) => entry.type !== type || entry.listener !== listener || entry.capture !== captured);
	}
	dispatchPrimaryClick(target) {
		const event = {
			target, button: 0, metaKey: false, ctrlKey: false, shiftKey: false, altKey: false,
			defaultPrevented: false,
			preventDefault() { this.defaultPrevented = true; }
		};
		for (const capture of [true, false]) {
			for (const entry of [...this.listeners]) if (entry.type === 'click' && entry.capture === capture) entry.listener(event);
		}
		return event;
	}
}

function archiveAnchor(markup, base) {
	const href = markup.match(/href="([^"]+)"/)?.[1];
	assert.ok(href, 'fixture must contain an href');
	const attributes = new Set();
	if (/\sdownload(?:[\s=>])/.test(markup)) attributes.add('download');
	const anchor = new BrowserAnchor(new URL(href, base).href, attributes);
	anchor.target = markup.match(/target="([^"]*)"/)?.[1] ?? '';
	return anchor;
}

test('native chooser cancellation does not fetch the archive', async () => {
	let fetched = false;
	const result = await download.downloadToNative('/api/v1/artifacts/abc:download', {
		bridge: { begin: async ({ suggestedName }) => { assert.equal(suggestedName, 'artifacts-archive.tar.gz'); return null; }, write: async () => assert.fail('write'), finish: async () => assert.fail('finish'), abort: async () => assert.fail('abort') },
		fetch: async () => { fetched = true; throw new Error('must not fetch'); }
	});
	assert.deepEqual(result, { cancelled: true });
	assert.equal(fetched, false);
});

test('dataset Save suggests a SQLite filename before any HTTP request', async () => {
	await download.downloadToNative('/api/v1/datasets/abc:download', {
		bridge: {
			begin: async ({ suggestedName }) => { assert.equal(suggestedName, 'oracle-dataset.sqlite'); return null; },
			write: async () => assert.fail('write'), finish: async () => assert.fail('finish'), abort: async () => assert.fail('abort')
		},
		fetch: async () => assert.fail('fetch')
	});
});

test('native string errors remain visible and abort the temporary download', async () => {
	let state, aborted = false;
	await assert.rejects(download.downloadToNative('/api/v1/artifacts/abc:download', {
		bridge: {
			begin: async () => 'opaque-transfer',
			write: async () => { throw 'Native write failed'; },
			finish: async () => assert.fail('finish'),
			abort: async () => { aborted = true; }
		},
		fetch: async () => streamResponse([new Uint8Array([1])]),
		onState: (value) => { state = value; }
	}), (error) => error === 'Native write failed');
	assert.equal(state.error, 'Native write failed');
	assert.equal(aborted, true);
});

test('native transfer streams bounded raw chunks in monotonic sequence order', async () => {
	const writes = [];
	const bytes = new Uint8Array(download.DOWNLOAD_CHUNK_BYTES + 23);
	const result = await download.downloadToNative('/api/v1/artifacts/abc:download', {
		bridge: {
			begin: async () => 'opaque-transfer',
			write: async (id, sequence, chunk) => writes.push({ id, sequence, length: chunk.byteLength }),
			finish: async (id, expectedBytes) => { assert.equal(id, 'opaque-transfer'); assert.equal(expectedBytes, bytes.byteLength); },
			abort: async () => assert.fail('abort')
		},
		fetch: async () => streamResponse([bytes], { 'content-length': String(bytes.byteLength), 'content-disposition': 'attachment; filename="seal.tar"' })
	});
	assert.deepEqual(writes, [
		{ id: 'opaque-transfer', sequence: 0, length: download.DOWNLOAD_CHUNK_BYTES },
		{ id: 'opaque-transfer', sequence: 1, length: 23 }
	]);
	assert.deepEqual(result, { cancelled: false, transferredBytes: bytes.byteLength });
});

test('a missing content-length remains unknown instead of becoming zero', async () => {
	let finishedExpectedBytes = 'not called';
	await download.downloadToNative('/api/v1/artifacts/abc:download', {
		bridge: {
			begin: async () => 'opaque-transfer',
			write: async () => undefined,
			finish: async (_id, expectedBytes) => { finishedExpectedBytes = expectedBytes; },
			abort: async () => assert.fail('abort')
		},
		fetch: async () => streamResponse([new Uint8Array([1, 2, 3])])
	});
	assert.equal(finishedExpectedBytes, undefined);
});

test('cancellation aborts the native transfer and never finalizes it', async () => {
	const controller = new AbortController();
	let aborted = 0;
	let finished = 0;
	const result = await download.downloadToNative('/api/v1/datasets/abc:download', {
		bridge: {
			begin: async () => 'opaque-transfer',
			write: async () => controller.abort(),
			finish: async () => { finished += 1; },
			abort: async (id) => { assert.equal(id, 'opaque-transfer'); aborted += 1; }
		},
		fetch: async () => streamResponse([new Uint8Array(7)])
	}, controller.signal);
	assert.deepEqual(result, { cancelled: true });
	assert.equal(aborted, 1);
	assert.equal(finished, 0);
});

test('compiled interception captures the real archive anchor before router navigation', async () => {
	const previousElement = globalThis.Element;
	const previousWindow = globalThis.window;
	globalThis.Element = BrowserElement;
	globalThis.window = { location: { origin: 'http://oracle-private.localhost:40124' } };
	try {
		const root = new BrowserDocument();
		let browserDownloadFallbacks = 0;
		// SvelteKit installs its document bubble listener before the page onMount.
		root.addEventListener('click', (event) => {
			if (!event.defaultPrevented) {
				browserDownloadFallbacks += 1;
				event.preventDefault();
			}
		});
		let finish;
		const finished = new Promise((resolve) => { finish = resolve; });
		const calls = [];
		const remove = download.installDesktopDownloadInterception(root, {
			bridge: {
				begin: async (input) => { calls.push(['begin', input.suggestedName]); return 'opaque-transfer'; },
				write: async (id, sequence, bytes) => { calls.push(['write', id, sequence, bytes.byteLength]); },
				finish: async (id, expectedBytes) => { calls.push(['finish', id, expectedBytes]); finish(); },
				abort: async () => assert.fail('abort')
			},
			fetch: async () => streamResponse([new Uint8Array([1, 2, 3])], { 'content-length': '3' })
		});
		// This is the ModelRunsView archive-link markup that triggered WebKit's
		// native download policy in the packaged application.
		const anchor = archiveAnchor(
			'<a class="secondary small" href="/api/v1/artifacts/sealed-model:download">Download archive</a>',
			'http://oracle-private.localhost:40124'
		);
		const event = root.dispatchPrimaryClick(anchor);
		await finished;
		remove();
		assert.equal(event.defaultPrevented, true);
		assert.equal(browserDownloadFallbacks, 0);
		assert.deepEqual(calls, [
    ['begin', 'artifacts-archive.tar.gz'],
			['write', 'opaque-transfer', 0, 3],
			['finish', 'opaque-transfer', 3]
		]);
	} finally {
		globalThis.Element = previousElement;
		globalThis.window = previousWindow;
	}
});

test('eligible archive anchors with browser download hints still use native save', async () => {
	const previousElement = globalThis.Element;
	const previousWindow = globalThis.window;
	globalThis.Element = BrowserElement;
	globalThis.window = { location: { origin: 'http://oracle-private.localhost:40124' } };
	try {
		const root = new BrowserDocument();
		let completed;
		const completion = new Promise((resolve) => { completed = resolve; });
		download.installDesktopDownloadInterception(root, {
			bridge: {
				begin: async () => 'opaque-transfer', write: async () => undefined,
				finish: async () => completed(), abort: async () => assert.fail('abort')
			},
			fetch: async () => streamResponse([new Uint8Array([1])])
		});
		const anchor = archiveAnchor(
			'<a href="/api/v1/datasets/frozen:download" target="_blank" download>Download</a>',
			'http://oracle-private.localhost:40124'
		);
		assert.equal(root.dispatchPrimaryClick(anchor).defaultPrevented, true);
		await completion;
	} finally {
		globalThis.Element = previousElement;
		globalThis.window = previousWindow;
	}
});

test('only same-origin archive routes are eligible for desktop interception', () => {
	assert.equal(download.isArchiveDownload('/api/v1/inference-runs/a_b-1:download', 'http://oracle.localhost:9999'), true);
	assert.equal(download.isArchiveDownload('/api/v1/artifacts/a:download?token=bad', 'http://oracle.localhost:9999'), false);
	assert.equal(download.isArchiveDownload('http://attacker.invalid/api/v1/artifacts/a:download', 'http://oracle.localhost:9999'), false);
	assert.equal(download.isArchiveDownload('/api/v1/artifacts/a/evidence.png', 'http://oracle.localhost:9999'), false);
	assert.equal(download.isArchiveDownload('/api/v1/artifacts/a/evidence/rois.sqlite?item_id=one&item_id=two', 'http://oracle.localhost:9999'), true);
	assert.equal(download.isArchiveDownload('/api/v1/artifacts/a/evidence/rois.sqlite?item_id=one&split=validation', 'http://oracle.localhost:9999'), true);
	assert.equal(download.isArchiveDownload('/api/v1/artifacts/a/evidence/rois.sqlite?item_id=one&split=train', 'http://oracle.localhost:9999'), false);
	assert.equal(download.isArchiveDownload('/api/v1/artifacts/a/evidence/rois.sqlite?item_id=one&token=unexpected', 'http://oracle.localhost:9999'), false);
});
