import { env } from '$env/dynamic/private';
import { redirect, type Handle } from '@sveltejs/kit';

// Loopback HTTP cannot satisfy the Secure requirement of the reserved
// `__Host-` prefix.  The cookie remains host-only (no Domain attribute),
// HTTP-only and SameSite=Strict.
const COOKIE = 'oracle_desktop_session';

/**
 * A desktop sidecar binds only to loopback, but loopback is shared by local
 * processes.  When a private operator credential is configured, every page
 * and proxy call therefore requires the one-time native bootstrap cookie.
 */
export const handle: Handle = async ({ event, resolve }) => {
	const sessionToken = env.ORACLE_DESKTOP_SESSION_TOKEN;
	const origin = env.ORIGIN;
	const allowed = event.url.pathname === '/desktop-bootstrap' || event.url.pathname === '/desktop-ready';
	const desktopRequest = Boolean(sessionToken && origin);
	const exactOrigin = event.url.origin === origin && event.request.headers.get('host') === new URL(origin).host;
	const mutation = !['GET', 'HEAD', 'OPTIONS'].includes(event.request.method);
	if (desktopRequest && (!exactOrigin || (!allowed && event.cookies.get(COOKIE) !== sessionToken))) {
		if (event.url.pathname.startsWith('/api/')) return new Response('Desktop session required.', { status: 403, headers: { 'cache-control': 'no-store', 'referrer-policy': 'no-referrer' } });
		throw redirect(303, '/desktop-bootstrap?error=session-required');
	}
	if (desktopRequest && mutation && event.request.headers.get('origin') !== origin) return new Response('Desktop origin required.', { status: 403, headers: { 'cache-control': 'no-store', 'referrer-policy': 'no-referrer' } });
	const response = await resolve(event);
	if (desktopRequest) {
		response.headers.set('cache-control', 'no-store');
		response.headers.set('referrer-policy', 'no-referrer');
		// The private HTTP workspace receives SvelteKit's CSP, not the native
		// settings page's policy. Raw binary IPC needs its custom protocol;
		// falling back to postMessage serializes typed arrays as JSON instead.
		const policy = response.headers.get('content-security-policy');
		if (policy) response.headers.set('content-security-policy', policy.replace(
			/(^|;)\s*connect-src\s+[^;]+/,
			"$1 connect-src 'self' ipc: http://ipc.localhost"
		));
	}
	return response;
};

export { COOKIE };
