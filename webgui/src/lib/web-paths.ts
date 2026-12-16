import { base } from '$app/paths';

export const apiPath = (path: string) => `${base}/api${path}`;

/** Build a client route without dropping the configured application base path. */
export const appPath = (path: string) => `${base}${path}`;

export function previewPath(url: string): string {
	return url.startsWith('/api/') ? `${base}${url}` : url;
}
