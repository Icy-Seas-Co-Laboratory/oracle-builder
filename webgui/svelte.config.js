import adapter from '@sveltejs/adapter-node';

const webBasePath = process.env.ORACLE_WEBGUI_BASE_PATH ?? '';
if (webBasePath && !/^\/[A-Za-z0-9_-]+(?:\/[A-Za-z0-9_-]+)*$/.test(webBasePath)) {
	throw new Error('ORACLE_WEBGUI_BASE_PATH must be a slash-prefixed path without a trailing slash.');
}

export default {
	kit: {
		adapter: adapter(),
		paths: webBasePath ? { base: webBasePath, relative: false } : undefined,
		// The desktop hook gates every private route. Let SvelteKit generate the
		// matching nonce/hash for its SSR hydration script instead of replacing
		// it with a hand-written CSP that would block hydration.
		csp: {
			mode: 'auto',
			directives: {
				'default-src': ['self'],
				'base-uri': ['none'],
				'object-src': ['none'],
				'frame-ancestors': ['none'],
				'form-action': ['self'],
				'connect-src': ['self'],
				'img-src': ['self', 'data:', 'blob:'],
				'media-src': ['self', 'blob:'],
				'style-src': ['self', 'unsafe-inline']
			}
		}
	}
};
