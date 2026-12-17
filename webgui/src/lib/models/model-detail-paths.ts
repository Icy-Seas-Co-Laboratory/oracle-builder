import type { EvaluationSplit } from '$lib/api';
import { appPath } from '$lib/web-paths';

export const detailSections = {
	overview: { slug: '', label: 'Overview' },
	history: { slug: 'learning-curves', label: 'Learning curves' },
	evaluation: { slug: 'evaluation', label: 'Evaluation' },
	inference: { slug: 'inference', label: 'Inference' },
	architecture: { slug: 'architecture', label: 'Architecture' },
	provenance: { slug: 'provenance', label: 'Provenance' }
};

export const evaluationSplitLabels: Record<EvaluationSplit, string> = {
	test: 'Test', validation: 'Validation', combined: 'Validation + test'
};

export function metricSplitLabel(value: unknown): string {
	if (value === 'train' || value === 'training') return 'Training';
	if (isEvaluationSplit(value)) return value === 'test' ? 'Held-out test' : evaluationSplitLabels[value];
	return typeof value === 'string' && value ? value : 'Split unrecorded';
}

export type DetailSection = keyof typeof detailSections;

export function detailSectionForSlug(slug = ''): DetailSection | undefined {
	return (Object.keys(detailSections) as DetailSection[]).find((key) => detailSections[key].slug === slug);
}

export function isEvaluationSplit(value: unknown): value is EvaluationSplit {
	return value === 'test' || value === 'validation' || value === 'combined';
}

export function modelDetailPath(artifactId: string, section: DetailSection, search?: string | null, split?: EvaluationSplit, run?: string) {
	const query = new URLSearchParams();
	if (search) query.set('search', search);
	if (section === 'evaluation' && split) query.set('split', split);
	if (section === 'inference' && run) query.set('run', run);
	const slug = detailSections[section].slug;
	return appPath(`/models/${encodeURIComponent(artifactId)}${slug ? `/${slug}` : ''}${query.size ? `?${query}` : ''}`);
}
