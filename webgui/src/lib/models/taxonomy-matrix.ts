type Branch = { key: string; name: string };

export type MatrixAxis = {
	key: string;
	ids: number[];
	indices: number[];
	name: string;
	rowName: string;
	shortName: string;
	branch?: Branch;
	depth: number;
	startsGroup: boolean;
};

const collator = new Intl.Collator(undefined, { numeric: true });

export function taxonomyBranches(paths: Map<number, string[]>) {
	const branches = new Map<string, Branch & { size: number }>();
	for (const path of paths.values()) {
		for (let depth = 1; depth <= path.length; depth++) {
			const prefix = path.slice(0, depth);
			const key = JSON.stringify(prefix);
			const branch = branches.get(key) ?? { key, name: prefix.join(' / '), size: 0 };
			branch.size++;
			branches.set(key, branch);
		}
	}
	return new Map([...branches].filter(([, branch]) => branch.size > 1));
}

export function matrixAxes(
	ids: number[], names: Map<number, string>, taxonomy: Map<number, string[]>,
	branches: ReadonlyMap<string, Branch>, expanded: ReadonlySet<string>
): MatrixAxis[] {
	const entries = ids.map((id, index) => ({ id, index, lineage: taxonomy.get(id), raw: names.get(id) ?? String(id) }));
	if (taxonomy.size) entries.sort((left, right) => {
		if (Boolean(left.lineage) !== Boolean(right.lineage)) return left.lineage ? -1 : 1;
		const l = left.lineage ?? [left.raw];
		const r = right.lineage ?? [right.raw];
		for (let index = 0; index < Math.min(l.length, r.length); index++) {
			const order = collator.compare(l[index], r[index]);
			if (order) return order;
		}
		return l.length - r.length || left.index - right.index;
	});

	const axes = new Map<string, MatrixAxis>();
	let previousRoot: string | undefined;
	for (const entry of entries) {
		const lineage = entry.lineage ?? [];
		const root = lineage[0];
		let startsGroup = taxonomy.size > 0 && axes.size > 0 && root !== previousRoot;
		let depth = 0;
		let parentLength = 0;
		let showLeaf = true;
		for (let length = 1; length <= lineage.length; length++) {
			const prefix = lineage.slice(0, length);
			const branch = branches.get(JSON.stringify(prefix));
			if (!branch) continue;
			const axis = axes.get(branch.key) ?? {
				key: branch.key, ids: [], indices: [], name: branch.name,
				rowName: prefix.slice(parentLength).join(' / '),
				shortName: depth ? prefix.slice(-2).join(' / ') : branch.name,
				branch, depth, startsGroup,
			};
			axis.ids.push(entry.id);
			axis.indices.push(entry.index);
			axes.set(axis.key, axis);
			startsGroup = false;
			depth++;
			parentLength = length;
			if (!expanded.has(branch.key)) {
				showLeaf = false;
				break;
			}
		}
		if (showLeaf) {
			const key = String(entry.id);
			const name = entry.lineage?.join(' / ') ?? entry.raw;
			axes.set(key, {
				key, ids: [entry.id], indices: [entry.index], name, depth, startsGroup,
				rowName: lineage.slice(parentLength).join(' / ') || entry.raw,
				shortName: entry.lineage?.slice(-2).join(' / ') ?? entry.raw,
			});
		}
		previousRoot = root;
	}
	return [...axes.values()];
}

export function matrixTotals(counts: number[][], axes: MatrixAxis[]) {
	// Subtotals overlap their descendants, so derive support from the original matrix.
	const rowSupports = counts.map((row) => row.reduce((sum, value) => sum + value, 0));
	return axes.map((row) => {
		const support = row.indices.reduce((sum, index) => sum + (rowSupports[index] ?? 0), 0);
		const cells = axes.map((column) => {
			let count = 0;
			for (const i of row.indices) {
				for (const j of column.indices) count += counts[i]?.[j] ?? 0;
			}
			return count;
		});
		return { cells, support };
	});
}
