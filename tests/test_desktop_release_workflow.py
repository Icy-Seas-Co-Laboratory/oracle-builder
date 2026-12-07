"""Release authority, target coverage and immutable source are CI contracts."""
from pathlib import Path
import re

import yaml

WORKFLOW = Path('.github/workflows/desktop.yml').read_text()
DATA = yaml.load(WORKFLOW, Loader=yaml.BaseLoader)


def test_release_and_manual_events_use_the_full_platform_matrix():
    assert DATA['on']['release']['types'] == ['published']
    assert 'release_tag' in DATA['on']['workflow_dispatch']['inputs']
    targets = DATA['jobs']['package']['strategy']['matrix']['include']
    assert {(row['os'], row['accelerator'], row['node_target']) for row in targets} == {
        ('macos-15', 'metal', 'darwin-arm64'),
        ('ubuntu-24.04', 'cpu', 'linux-x64'),
        ('windows-2025', 'cpu', 'win-x64')
    }


def test_only_gated_publisher_has_write_permission():
    assert DATA['permissions'] == {'contents': 'read'}
    jobs = DATA['jobs']
    assert jobs['publish']['needs'] == ['prepare', 'package']
    assert jobs['publish']['permissions'] == {'actions': 'read', 'contents': 'write'}
    for name in ['prepare', 'package']:
        assert 'permissions' not in jobs[name] or jobs[name]['permissions'] == {'contents': 'read'}
    guard = jobs['publish']['if']
    assert "github.event_name == 'release'" in guard
    assert "github.event_name == 'workflow_dispatch'" in guard
    assert "github.ref == format('refs/heads/{0}', github.event.repository.default_branch)" in guard
    assert 'pull_request' not in guard


def test_actions_and_source_refs_are_immutable_without_persisted_tokens():
    for job in DATA['jobs'].values():
        for step in job['steps']:
            if 'uses' not in step:
                continue
            assert re.fullmatch(r'[^@]+@[0-9a-f]{40}', step['uses'])
            if step['uses'].startswith('actions/checkout@'):
                assert step['with']['persist-credentials'] == 'false'
    assert 'ref: ${{ needs.prepare.outputs.source_sha }}' in WORKFLOW
    assert 'ref: ${{ github.workflow_sha }}' in WORKFLOW
    assert '--release-id "$RELEASE_ID"' in WORKFLOW


def test_upload_stages_only_verified_unsigned_candidates_without_clobber():
    package = DATA['jobs']['package']['steps']
    upload = next(step for step in package if step.get('name') == 'Upload release candidates')
    assert upload['with']['path'] == '.desktop-release/*'
    assert upload['with']['include-hidden-files'] == 'true'
    assert 'desktop_release_assets.py verify' in WORKFLOW
    assert 'pattern: oracle-builder-release-*' in WORKFLOW
    assert 'gh release upload "$RELEASE_TAG" distribution/*' in WORKFLOW
    assert '--clobber' not in WORKFLOW
    assert DATA['concurrency']['cancel-in-progress'] == "${{ github.event_name == 'pull_request' }}"
