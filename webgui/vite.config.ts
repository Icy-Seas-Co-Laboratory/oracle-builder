import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vite';

const isVitest = Boolean((globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env?.VITEST);

export default defineConfig({
	plugins: [sveltekit()],
	// Component tests need Svelte's browser runtime; production SSR keeps the
	// complete Vite defaults because VITEST is unset for normal builds.
	...(isVitest ? { resolve: { conditions: ['browser'] } } : {}),
	server: { port: 5111 },
	// The production desktop sidecar stages only the built application and its
	// private Node binary. Bundle the Tauri browser bridge into SSR output so it
	// cannot resolve back into this source checkout at runtime.
	ssr: { noExternal: ['@tauri-apps/api'] },
});
