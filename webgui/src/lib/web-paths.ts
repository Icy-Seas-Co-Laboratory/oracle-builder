import { base } from '$app/paths';

export const apiPath = (path: string) => `${base}/api${path}`;

export function previewPath(url: string): string {
	return url.startsWith('/api/') ? `${base}${url}` : url;
}
