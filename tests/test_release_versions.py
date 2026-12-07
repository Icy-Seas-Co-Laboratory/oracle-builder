"""Keep Python, frontend and native installer identities aligned at release."""
import json
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from oracle_builder import __version__


def test_release_metadata_versions_agree():
    def toml(path):
        return tomllib.loads(Path(path).read_text())
    project = toml('pyproject.toml')['project']
    assert project['version'] == __version__
    locked = next(item for item in toml('uv.lock')['package'] if item['name'] == 'oracle-builder')
    assert locked['version'] == __version__
    for folder in ['apps/desktop', 'webgui']:
        assert json.loads(Path(folder, 'package.json').read_text())['version'] == __version__
        lock = json.loads(Path(folder, 'package-lock.json').read_text())
        assert lock['version'] == lock['packages']['']['version'] == __version__
    native = Path('apps/desktop/src-tauri')
    assert json.loads((native / 'tauri.conf.json').read_text())['version'] == __version__
    assert toml(native / 'Cargo.toml')['package']['version'] == __version__
    crate = next(item for item in toml(native / 'Cargo.lock')['package'] if item['name'] == 'oracle-builder-desktop')
    assert crate['version'] == __version__
