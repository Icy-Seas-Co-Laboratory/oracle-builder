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
    assert jobs['publish']['needs'] == ['prepare', 'package', 'sign-macos']
    assert jobs['publish']['permissions'] == {'actions': 'read', 'contents': 'write'}
    assert jobs['sign-macos']['permissions'] == {'actions': 'read', 'contents': 'read'}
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


def test_upload_requires_verified_signed_macos_without_clobber():
    package = DATA['jobs']['package']['steps']
    upload = next(step for step in package if step.get('name') == 'Upload release candidates')
    assert upload['with']['path'] == '.desktop-release/*'
    assert upload['with']['include-hidden-files'] == 'true'
    assert "runner.os != 'macOS'" in upload['if']
    signer = DATA['jobs']['sign-macos']
    assert signer['environment'] == 'macos-release'
    assert signer['needs'] == ['prepare', 'package']
    assert 'stage-signed-macos' in WORKFLOW
    assert '--notarize' in WORKFLOW and 'module.verify_app' in WORKFLOW
    signing_input = next(step for step in package if step.get('name') == 'Upload the macOS signing input')
    assert signing_input['with']['include-hidden-files'] == 'true'
    assert 'bundle/dmg/bundle_dmg.sh' in WORKFLOW
    assert 'bundle/dmg/icon.icns' in WORKFLOW
    assert 'bundle/share' in WORKFLOW
    cleanup = WORKFLOW.index('Remove Apple credentials and the temporary signing keychain')
    smoke = WORKFLOW.index('Smoke and re-verify the signed private runtime')
    assert cleanup < smoke
    assert 'oracle-builder-release-darwin-arm64' in WORKFLOW
    assert 'APPLE_CERTIFICATE' in WORKFLOW and 'APPLE_API_PRIVATE_KEY' in WORKFLOW
    assert 'desktop_release_assets.py verify' in WORKFLOW
    assert 'pattern: oracle-builder-release-*' in WORKFLOW
    assert 'gh release upload "$RELEASE_TAG" distribution/*' in WORKFLOW
    assert '--clobber' not in WORKFLOW
    assert DATA['concurrency']['cancel-in-progress'] == "${{ github.event_name == 'pull_request' }}"


def test_build_jobs_never_receive_apple_credentials():
    package = str(DATA['jobs']['package'])
    prepare = str(DATA['jobs']['prepare'])
    for credential in [
        'APPLE_CERTIFICATE', 'APPLE_CERTIFICATE_PASSWORD', 'APPLE_API_ISSUER',
        'APPLE_API_KEY', 'APPLE_API_PRIVATE_KEY',
    ]:
        assert credential not in package
        assert credential not in prepare
