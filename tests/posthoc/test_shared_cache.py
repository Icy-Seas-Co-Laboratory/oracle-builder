import json
import numpy as np

from oracle_builder.posthoc.cache import export_embedding_cache
from oracle_builder.posthoc.shared_cache import reusable_representation_cache


def _write(root):
    for split in ('train', 'validation', 'test'):
        export_embedding_cache(root / 'intermediates' / 'representations' / split / 'fused_embedding',
                               np.array([[1., 2.]]), records=[{'label': 0, 'sample_id': 'a'}], prefer_parquet=False)


def test_shared_embeddings_reused_only_with_matching_identity(tmp_path):
    shared = tmp_path / 'shared'
    with reusable_representation_cache(tmp_path / 'one', shared, {'model': 'm', 'fingerprint': 'first', 'split': 's'}):
        _write(tmp_path / 'one')
    (tmp_path / 'two').mkdir()
    (tmp_path / 'two/artifact.json').write_text(json.dumps({'artifact_id': 'second', 'run_id': 'run2'}))
    with reusable_representation_cache(tmp_path / 'two', shared, {'model': 'm', 'fingerprint': 'first', 'split': 's'}):
        assert (tmp_path / 'two/intermediates/representations/test/fused_embedding/embeddings.npy').is_file()
        manifest = json.loads((tmp_path / 'two/intermediates/representations/test/fused_embedding/manifest.json').read_text())
        assert manifest['provenance']['cache_reuse']['consumer_artifact_id'] == 'second'
        assert manifest['provenance']['cache_reuse']['identity'] == {'model': 'm', 'fingerprint': 'first', 'split': 's'}
    with reusable_representation_cache(tmp_path / 'three', shared, {'model': 'm', 'fingerprint': 'different-content', 'split': 's'}):
        assert not (tmp_path / 'three/intermediates').exists()


def test_failed_fit_retains_complete_embeddings_for_recovery(tmp_path):
    import pytest
    shared = tmp_path / 'shared'
    with pytest.raises(RuntimeError), reusable_representation_cache(tmp_path / 'one', shared, {'model': 'm'}):
        _write(tmp_path / 'one')
        raise RuntimeError('fit failed')
    assert len(list(shared.glob('*/train'))) == 1
    with reusable_representation_cache(tmp_path / 'retry', shared, {'model': 'm'}):
        assert (tmp_path / 'retry/intermediates/representations/test/fused_embedding/manifest.json').is_file()


def test_partial_export_reuses_complete_splits_only(tmp_path):
    import pytest
    shared = tmp_path / 'shared'
    with pytest.raises(RuntimeError), reusable_representation_cache(tmp_path / 'one', shared, {'model': 'm'}):
        root = tmp_path / 'one/intermediates/representations'
        export_embedding_cache(root / 'train/fused_embedding', np.array([[1., 2.]]),
                               records=[{'label': 0, 'sample_id': 'a'}], prefer_parquet=False)
        incomplete = root / 'validation/fused_embedding'
        incomplete.mkdir(parents=True)
        np.save(incomplete / 'embeddings.npy', np.array([[0., 0.]]))
        raise RuntimeError('validation failed')
    with reusable_representation_cache(tmp_path / 'retry', shared, {'model': 'm'}):
        root = tmp_path / 'retry/intermediates/representations'
        assert (root / 'train/fused_embedding/manifest.json').is_file()
        assert not (root / 'validation').exists()
        assert not (root / 'test').exists()


def test_cache_publication_error_preserves_original_failure(tmp_path, monkeypatch):
    import pytest
    shared = tmp_path / 'shared'

    def fail_copy(*args, **kwargs):
        raise OSError('cache disk full')

    with pytest.warns(RuntimeWarning, match='Could not retain'), pytest.raises(RuntimeError, match='fit failed'):
        with reusable_representation_cache(tmp_path / 'one', shared, {'model': 'm'}):
            _write(tmp_path / 'one')
            monkeypatch.setattr('oracle_builder.posthoc.shared_cache.shutil.copytree', fail_copy)
            raise RuntimeError('fit failed')
