import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { cp, mkdtemp, rm } from 'node:fs/promises';
import { createServer, request } from 'node:http';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { gzipSync } from 'node:zlib';
import { test } from 'node:test';

async function listen(server, host = '127.0.0.1', port = 0) {
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, host, resolve);
  });
  return server.address().port;
}

async function stop(server) {
  server.closeAllConnections();
  await new Promise((resolve) => server.close(resolve));
}

async function stage() {
  const directory = await mkdtemp(join(tmpdir(), 'oracle-gateway-'));
  await cp(resolve('webgui/build'), join(directory, 'build'), { recursive: true });
  await cp(resolve('webgui/desktop-entry.mjs'), join(directory, 'desktop-entry.mjs'));
  const binary = join(directory, process.platform === 'win32' ? 'node.exe' : 'node');
  const staged = process.env.ORACLE_TEST_NODE || resolve('apps/desktop/resources', process.platform === 'win32' ? 'node.exe' : 'node');
  await cp(staged, binary);
  return { directory, binary };
}

function launch(staged, port, origin, upstream) {
  return spawn(staged.binary, ['desktop-entry.mjs'], {
    cwd: staged.directory,
    env: { ...process.env, PORT: String(port), BODY_SIZE_LIMIT: 'Infinity', NODE_ENV: 'production',
      ORIGIN: origin, ORACLE_DESKTOP_BOOTSTRAP_TOKEN: 'a'.repeat(64),
      ORACLE_DESKTOP_SESSION_TOKEN: 'independent-session-secret',
      ORCHESTRATOR_URL: upstream, ORCHESTRATOR_OPERATOR_TOKEN: 'fixture-operator' }
  });
}

function call(port, host, path, options = {}) {
  return new Promise((resolve, reject) => {
    // Transport uses literal loopback; the host cookie/origin still uses the
    // random site. The OS resolver need not understand *.localhost.
    const outgoing = request({ hostname: '127.0.0.1', port, path, method: options.method || 'GET',
      headers: { host, ...options.headers } }, resolve);
    outgoing.on('error', reject);
    outgoing.setTimeout(5000, () => outgoing.destroy(new Error('gateway request timed out')));
    outgoing.end(options.body);
  });
}

async function bytes(response) {
  const chunks = [];
  for await (const chunk of response) chunks.push(chunk);
  return Buffer.concat(chunks);
}

test('packaged gateway streams uploads/events and protects operator credentials', { timeout: 30000 }, async () => {
  let seen;
  let releaseEvents;
  const upstream = createServer(async (incoming, response) => {
    seen = incoming.headers;
    if (incoming.url === '/prefix/redirect') {
      response.writeHead(302, { location: 'https://bad.invalid' }); response.end(); return;
    }
    if (incoming.url === '/prefix/events') {
      response.writeHead(200, { 'content-type': 'text/event-stream' });
      response.write('data: first\n\n');
      releaseEvents = () => response.end('data: second\n\n');
      return;
    }
    if (incoming.url === '/prefix/compressed') {
      response.writeHead(200, { 'content-encoding': 'gzip', 'set-cookie': 'upstream=secret',
        connection: 'close, x-private-response', 'x-private-response': 'remove-me' });
      response.end(gzipSync('decoded response')); return;
    }
    const chunks = [];
    for await (const chunk of incoming) chunks.push(chunk);
    response.writeHead(200, { 'content-type': 'application/octet-stream' });
    response.end(Buffer.concat(chunks));
  });
  const upstreamPort = await listen(upstream);
  const reservation = createServer(); const port = await listen(reservation); await stop(reservation);
  const host = `oracle-${'b'.repeat(24)}.localhost:${port}`;
  const origin = `http://${host}`;
  const staged = await stage();
  const child = launch(staged, port, origin, `http://127.0.0.1:${upstreamPort}/prefix`);
  let diagnostics = '';
  child.stderr.on('data', (chunk) => { diagnostics += chunk; });
  try {
    let ready = false;
    for (let attempt = 0; attempt < 100; attempt++) {
      if (child.exitCode !== null) throw new Error(`gateway exited: ${diagnostics}`);
      try {
        const response = await call(port, host, '/desktop-ready', { headers: { 'x-oracle-desktop-session': 'a'.repeat(64) } });
        await bytes(response); ready = response.statusCode === 200; if (ready) break;
      } catch { /* The child has not bound both interfaces yet. */ }
      await new Promise((resolve) => setTimeout(resolve, 30));
    }
    assert.ok(ready, diagnostics);
    let response = await call(port, host, '/api/echo'); await bytes(response); assert.equal(response.statusCode, 403);
    response = await call(port, host, `/desktop-bootstrap?token=${'a'.repeat(64)}`);
    await bytes(response); assert.equal(response.statusCode, 303);
    const cookie = response.headers['set-cookie'][0].split(';')[0];
    assert.ok(!cookie.includes('a'.repeat(64)));
    response = await call(port, host, `/desktop-bootstrap?token=${'a'.repeat(64)}`);
    await bytes(response); assert.equal(response.statusCode, 410);
	// A staged sidecar has no source node_modules. The workspace page must not
	// leave the desktop-only Tauri SDK as an SSR external import.
	response = await call(port, host, '/', { headers: { cookie } });
	assert.equal(response.statusCode, 200);
	assert.match(response.headers['content-security-policy'], /connect-src 'self' ipc: http:\/\/ipc\.localhost(?:;|$)/);
	assert.match((await bytes(response)).toString(), /Oracle Builder/);
    const headers = { cookie, origin, 'content-type': 'application/octet-stream',
      authorization: 'Bearer caller-controlled', 'x-forwarded-for': 'bad',
      connection: 'keep-alive, x-private-request', 'x-private-request': 'remove-me' };
    const payload = Buffer.alloc(600 * 1024, 7);
    response = await call(port, host, '/api/echo', { method: 'POST', headers, body: payload });
    assert.equal(response.statusCode, 200); assert.deepEqual(await bytes(response), payload);
    assert.equal(seen.authorization, 'Bearer fixture-operator');
    assert.equal(seen.cookie, undefined); assert.equal(seen['x-forwarded-for'], undefined);
    assert.equal(seen['x-private-request'], undefined);
    response = await call(port, host, '/api/events', { headers });
    const events = response[Symbol.asyncIterator]();
    assert.match((await events.next()).value.toString(), /first/);
    // The upstream cannot finish until a first chunk has reached this client.
    releaseEvents();
    let remaining = ''; for await (const chunk of { [Symbol.asyncIterator]: () => events }) remaining += chunk;
    assert.match(remaining, /second/);
    response = await call(port, host, '/api/compressed', { headers });
    assert.equal((await bytes(response)).toString(), 'decoded response');
    assert.equal(response.headers['content-encoding'], undefined);
    assert.equal(response.headers['set-cookie'], undefined);
    assert.equal(response.headers['x-private-response'], undefined);
    for (const [path, extra, expected] of [
      ['/api//evil', {}, 400], ['/api/redirect', {}, 502],
      ['/api/echo', { method: 'POST', headers: { ...headers, origin: 'https://bad.invalid' } }, 403],
      ['/api/echo', { headers: { ...headers, host: 'wrong.localhost' } }, 403]
    ]) {
      response = await call(port, host, path, { headers, ...extra });
      await bytes(response); assert.equal(response.statusCode, expected, path);
      assert.equal(response.headers['referrer-policy'], 'no-referrer');
      assert.match(response.headers['cache-control'], /no-store/);
    }
  } finally {
    releaseEvents?.(); child.kill();
    if (child.exitCode === null) await once(child, 'exit');
    await stop(upstream); await rm(staged.directory, { recursive: true, force: true });
  }
});

test('IPv6 port collision refuses desktop startup before bootstrap', { timeout: 15000 }, async (context) => {
  const occupied = createServer();
  let port;
  try { port = await listen(occupied, '::1'); }
  catch (error) {
    if (['EAFNOSUPPORT', 'EADDRNOTAVAIL'].includes(error.code)) { context.skip('IPv6 loopback unavailable'); return; }
    throw error;
  }
  const staged = await stage();
  const child = launch(staged, port, `http://oracle-${'c'.repeat(24)}.localhost:${port}`, 'http://127.0.0.1:1');
  child.stderr.resume();
  try { const [code] = await once(child, 'exit'); assert.notEqual(code, 0); }
  finally {
    if (child.exitCode === null) { child.kill(); await once(child, 'exit'); }
    await stop(occupied); await rm(staged.directory, { recursive: true, force: true });
  }
});
