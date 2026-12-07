import { env } from '$env/dynamic/private';
import type { RequestHandler } from './$types';

/** Used by the native shell before it navigates to the one-time bootstrap URL. */
export const GET: RequestHandler = ({ request }) => {
	const expected = env.ORACLE_DESKTOP_BOOTSTRAP_TOKEN;
	const supplied = request.headers.get('x-oracle-desktop-session') ?? '';
	if (!expected || supplied.length !== expected.length || !timingSafeEqual(supplied, expected)) {
		return new Response('not ready', { status: 403, headers: { 'cache-control': 'no-store' } });
	}
	return new Response('ready', { headers: { 'cache-control': 'no-store' } });
};

function timingSafeEqual(left: string, right: string): boolean {
	let difference = 0;
	for (let index = 0; index < left.length; index += 1) difference |= left.charCodeAt(index) ^ right.charCodeAt(index);
	return difference === 0;
}
