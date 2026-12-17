export type WorkspacePage = 'models' | 'comparison' | 'datasets' | 'construction' | 'queue' | 'workers' | 'dashboard' | 'operations';

export const pageGroups: { label: string; pages: { id: WorkspacePage; title: string }[] }[] = [
	{ label: 'Prepare', pages: [{ id: 'datasets', title: 'Training Sets' }, { id: 'construction', title: 'Construction' }] },
	{ label: 'Run', pages: [{ id: 'queue', title: 'Queue' }, { id: 'dashboard', title: 'Live Dashboard' }] },
	{ label: 'Review', pages: [{ id: 'models', title: 'Model Runs' }, { id: 'comparison', title: 'Comparison' }] },
	{ label: 'System', pages: [{ id: 'workers', title: 'Workers' }, { id: 'operations', title: 'Operations' }] }
];

export const workspacePages = pageGroups.flatMap(({ pages }) => pages);
