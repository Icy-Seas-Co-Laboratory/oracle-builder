import { env } from '$env/dynamic/private';
import { redirect, type RequestHandler } from '@sveltejs/kit';
import { COOKIE } from '../../hooks.server';

export const GET: RequestHandler = ({ cookies, url, request }) => {
	if (!env.ORIGIN || url.origin !== env.ORIGIN || request.headers.get('host') !== new URL(env.ORIGIN).host) return new Response('Desktop origin was rejected.', { status: 403, headers: { 'cache-control': 'no-store', 'referrer-policy': 'no-referrer' } });
	const expected = env.ORACLE_DESKTOP_BOOTSTRAP_TOKEN;
	if (!expected) throw redirect(303, '/');
	const supplied = url.searchParams.get('token') ?? '';
	if (!supplied || supplied.length !== expected.length || !timingSafeEqual(supplied, expected)) {
		return new Response('Desktop session bootstrap was rejected.', { status: 403, headers: { 'cache-control': 'no-store' } });
	}
	if (bootstrapped) return new Response('Desktop session bootstrap was already used.', { status: 410, headers: { 'cache-control': 'no-store' } });
	bootstrapped = true;
	const session = env.ORACLE_DESKTOP_SESSION_TOKEN;
	if (!session) return new Response('Desktop session is not configured.', { status: 500, headers: { 'cache-control': 'no-store' } });
	cookies.set(COOKIE, session, { path: '/', httpOnly: true, sameSite: 'strict', secure: false, maxAge: 60 * 60 * 12 });
	throw redirect(303, '/');
};

function timingSafeEqual(left: string, right: string): boolean {
	let difference = 0;
	for (let index = 0; index < left.length; index += 1) difference |= left.charCodeAt(index) ^ right.charCodeAt(index);
	return difference === 0;
}

let bootstrapped = false;
