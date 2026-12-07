export type CatalogEntry = Record<string, unknown> | null | undefined;

function record(value: unknown): Record<string, unknown> {
	return value && typeof value === 'object' && !Array.isArray(value)
		? value as Record<string, unknown>
		: {};
}

/** Resolve the durable dataset identity from the catalog's nested source map. */
export function catalogDatasetId(entry: CatalogEntry): string {
	const value = record(record(entry).dataset_info).dataset_id ?? record(entry).dataset_id;
	return value === null || value === undefined ? '' : String(value);
}
