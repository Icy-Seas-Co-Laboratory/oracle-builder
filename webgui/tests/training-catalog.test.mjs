import assert from 'node:assert/strict';
import test from 'node:test';

import { catalogDatasetId } from '../src/lib/training-catalog.ts';

test('catalog dataset identity reads the nested source contract with a top-level fallback', () => {
	assert.equal(catalogDatasetId({ dataset_info: { dataset_id: 'nested-id' } }), 'nested-id');
	assert.equal(catalogDatasetId({ dataset_id: 'top-level-id' }), 'top-level-id');
	assert.equal(
		catalogDatasetId({ dataset_id: 'compatibility-id', dataset_info: { dataset_id: 'source-id' } }),
		'source-id'
	);
	assert.equal(catalogDatasetId({ dataset_info: {} }), '');
});
