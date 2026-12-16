import type { RecordValue } from '$lib/api';

const record = (value: unknown): RecordValue =>
	value && typeof value === 'object' && !Array.isArray(value) ? value as RecordValue : {};

function fields(value: unknown, keys: readonly string[]): RecordValue | undefined {
	const source = record(value);
	const selected = Object.fromEntries(keys.filter((key) => source[key] != null).map((key) => [key, source[key]]));
	return Object.keys(selected).length ? selected : undefined;
}

function metrics(value: unknown): RecordValue | undefined {
	const selected = Object.fromEntries(Object.entries(record(value)).filter(([, item]) =>
		typeof item === 'number' && Number.isFinite(item)));
	return Object.keys(selected).length ? selected : undefined;
}

const preprocessingKeys = [
	'resize_mode', 'resize_policy', 'interpolation', 'crop_anchor', 'pad_anchor', 'pad_mode', 'pad_value',
	'channel_mode', 'channels', 'resolved_channels', 'derived_channels', 'invert', 'rescale',
	'normalization', 'percentile_low', 'percentile_high', 'upscale_limit'
];

const moduleSettings = [
	...preprocessingKeys, 'shape', 'input_shape', 'dtype', 'size', 'type', 'family', 'architecture',
	'variant', 'filters', 'filter_count', 'kernel_size', 'strides', 'stride', 'pool', 'pooling',
	'width', 'depth', 'activation', 'dimension', 'output_dim', 'embedding_dim', 'dropout',
	'backbone', 'trainable', 'fields', 'features', 'num_classes'
];

/** Build a shareable summary from recorded evidence, without serializing raw runtime/configuration objects. */
export function describeModel(detail: RecordValue, architecture: RecordValue | null): string {
	const artifact = record(detail.artifact);
	const manifest = record(detail.manifest);
	const dataset = record(manifest.dataset);
	const config = record(detail.config);
	const contract = record(detail.model_contract);
	const contractOutputs = record(contract.outputs ?? record(manifest.model).outputs);
	const inspection = record(detail.model_inspection);
	const facts = { ...record(record(detail.facts).facts), ...record(detail.facts) };
	const graph = record(architecture?.architecture ?? architecture);
	const inputs = Object.fromEntries(Object.entries(record(contract.inputs)).map(([name, source]) => [
		name, fields(source, ['shape', 'dtype', 'auxiliary_features', 'segmentation_input', 'tiling'])
	]));
	const modules = Array.isArray(graph.modules) ? graph.modules.map((item) => {
		const module = record(item);
		return {
			...fields(module, ['id', 'label', 'kind']),
			settings: fields({ ...record(module.settings), ...record(module.config) }, moduleSettings)
		};
	}) : [];
	const ssl = record(detail.self_supervised);
	const posthoc = record(detail.posthoc);
	const performance = record(detail.performance);
	const benchmark = record(performance.benchmark);
	const evaluation = artifact.evaluation_head === 'posthoc' ? posthoc.metrics : artifact.metrics;
	const latestEpoch = metrics(detail.latest_training_epoch);
	const trainingDatasetId = detail.neural_dataset_id ?? artifact.dataset_id ?? dataset.dataset_id;
	const trainingDataset = dataset.dataset_id === trainingDatasetId ? dataset : {};

	return JSON.stringify({
		format_version: 1,
		model: {
			artifact_id: artifact.artifact_id ?? detail.artifact_id,
			name: artifact.name ?? detail.name,
			task: artifact.task ?? contract.task ?? detail.task,
			architecture: artifact.architecture ?? contract.architecture ?? detail.architecture,
			variant: artifact.variant ?? detail.variant,
			fingerprint_sha256: artifact.fingerprint_sha256 ?? detail.fingerprint_sha256,
			layer_count: inspection.layer_count,
			total_parameters: inspection.parameter_count ?? facts.parameter_count,
			trainable_parameters: inspection.trainable_parameter_count ?? facts.trainable_parameters,
			non_trainable_parameters: inspection.non_trainable_parameter_count
		},
		inputs: Object.keys(inputs).length ? inputs : { image: { shape: facts.input_shape ?? record(config.data).input_shape } },
		preprocessing: fields(contract.preprocessing ?? record(record(contract.inputs).image).preprocessing ?? config.preprocessing, preprocessingKeys),
		outputs: {
			class_count: contractOutputs.class_count ?? (Array.isArray(contractOutputs.labels) ? contractOutputs.labels.length : undefined),
			...fields(contractOutputs, ['embedding_dimension', 'identity_embedding', 'probabilities',
				'logits', 'cluster_count', 'cluster_evidence', 'segmentation', 'mask'])
		},
		architecture_modules: modules.length ? modules : undefined,
		training: {
			dataset_id: trainingDatasetId,
			dataset_revision_id: trainingDataset.revision_id,
			dataset_fingerprint_sha256: trainingDataset.fingerprint_sha256,
			seed: record(config.run).seed,
			...fields(config.training, ['epochs', 'optimizer', 'loss', 'learning_rate', 'weight_decay']),
			...fields(config.data, ['batch_size', 'split_strategy', 'validation_split', 'test_split']),
			last_recorded_epoch: latestEpoch && {
				...latestEpoch,
				epoch: typeof latestEpoch.epoch === 'number' ? latestEpoch.epoch + 1 : undefined
			}
		},
		self_supervised: ssl.enabled || Number(ssl.completed_epochs) > 0 ? {
			...fields(ssl, ['method', 'planned_epochs', 'completed_epochs']),
			metrics: metrics(ssl.latest_metrics)
		} : undefined,
		evaluation: {
			head: artifact.evaluation_head,
			...fields(artifact.protocol, ['split', 'metric_schema', 'dataset_fingerprint_sha256']),
			dataset_id: artifact.dataset_id,
			metrics: metrics(evaluation ?? artifact.metrics ?? detail.neural_evaluation),
			neural_baseline: artifact.evaluation_head === 'posthoc' ? {
				dataset_id: detail.neural_dataset_id,
				metrics: metrics(detail.neural_evaluation)
			} : undefined
		},
		posthoc: fields(posthoc, ['estimator', 'classifier_type', 'evaluation_signature']),
		inference_benchmark: Object.keys(benchmark).length ? {
			batch_size: performance.batch_size,
			...fields(benchmark, ['measured_batches', 'approximate_sample_latency_ms', 'throughput_samples_per_second']),
			batch_latency_ms: fields(benchmark.batch_latency_ms, ['median', 'p95'])
		} : undefined,
		lineage: fields(manifest.lineage, ['source_model_artifact_id', 'original_neural_artifact_id', 'posthoc_dataset_id'])
	}, null, 2);
}
