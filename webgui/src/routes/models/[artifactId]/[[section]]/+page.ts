import { error } from '@sveltejs/kit';
import { detailSectionForSlug, isEvaluationSplit } from '$lib/models/model-detail-paths';
import type { PageLoad } from './$types';

export const load: PageLoad = ({ params, url }) => {
	const section = detailSectionForSlug(params.section);
	if (!section) error(404, 'Model section not found');
	const split = section === 'evaluation' ? url.searchParams.get('split') : null;
	if (split !== null && !isEvaluationSplit(split)) error(404, 'Evaluation split not found');
	return { artifactId: params.artifactId, section, split: isEvaluationSplit(split) ? split : undefined,
		inferenceRun: section === 'inference' ? url.searchParams.get('run') ?? undefined : undefined };
};
