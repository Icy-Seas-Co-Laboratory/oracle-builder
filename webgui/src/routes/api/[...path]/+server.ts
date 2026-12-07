import { env } from '$env/dynamic/private';
import { error } from '@sveltejs/kit';
import type { RequestHandler } from './$types';

const proxy: RequestHandler = async ({ request, params, url, fetch }) => {
	if (!env.ORCHESTRATOR_URL) throw error(500, 'ORCHESTRATOR_URL is not configured');
	const base = new URL(env.ORCHESTRATOR_URL);
	const path = params.path ?? '';
	if (!path || path.startsWith('/') || path.includes('\\')) throw error(400, 'invalid proxied path');
	const target = new URL(base);
	const prefix = base.pathname.replace(/\/+$/, '');
	target.pathname = `${prefix}/${path}`;
	target.search = url.search;
	if (target.origin !== base.origin) throw error(400, 'invalid proxied origin');
	if (prefix && target.pathname !== prefix && !target.pathname.startsWith(`${prefix}/`)) throw error(400, 'invalid proxied API prefix');
	const headers = new Headers(request.headers);
	// Do not relay client-supplied proxy-chain identity metadata. The upstream
	// may trust it when this request arrives from the desktop's loopback proxy.
	for (const name of [
		'host', 'authorization', 'cookie', 'forwarded', 'via', 'proxy-authorization',
		'x-forwarded-for', 'x-forwarded-host', 'x-forwarded-proto', 'x-forwarded-port',
		'connection', 'keep-alive', 'proxy-connection', 'te', 'trailer',
		'transfer-encoding', 'upgrade'
	]) headers.delete(name);
	for (const token of (request.headers.get('connection') ?? '').split(',')) {
		if (token.trim()) headers.delete(token.trim());
	}
	// The browser never receives an operator token. The UI proxy owns the
	// server-side credential and refuses caller-supplied Authorization values.
	if (env.ORCHESTRATOR_OPERATOR_TOKEN) headers.set('authorization', `Bearer ${env.ORCHESTRATOR_OPERATOR_TOKEN}`);
	// Preserve streaming bodies (notably multi-gigabyte dataset uploads) instead
	// of materializing a second full copy in the SvelteKit process.
	const body = ['GET', 'HEAD'].includes(request.method) ? undefined : request.body;
	// Node's Undici implementation requires an explicit duplex mode whenever a
	// ReadableStream is forwarded. Without it every POST/PATCH is rejected by
	// the development proxy before the orchestrator can return useful feedback.
	const options: RequestInit & { duplex?: 'half' } = { method: request.method, headers, body, redirect: 'manual' };
	if (body) options.duplex = 'half';
	const response = await fetch(target, options);
	if (response.status >= 300 && response.status < 400) throw error(502, 'upstream redirect refused');
	const output = new Headers(response.headers);
	for (const name of ['set-cookie', 'connection', 'keep-alive', 'proxy-connection', 'te', 'trailer', 'transfer-encoding', 'upgrade', 'content-encoding', 'content-length', 'access-control-allow-origin', 'access-control-allow-credentials']) output.delete(name);
	for (const token of (response.headers.get('connection') ?? '').split(',')) {
		if (token.trim()) output.delete(token.trim());
	}
	return new Response(response.body, { status: response.status, headers: output });
};

export const GET = proxy;
export const POST = proxy;
export const PATCH = proxy;
export const PUT = proxy;
export const DELETE = proxy;
