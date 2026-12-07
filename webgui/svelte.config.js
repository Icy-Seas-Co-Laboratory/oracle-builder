import adapter from '@sveltejs/adapter-node';

export default {
	kit: {
		adapter: adapter(),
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
