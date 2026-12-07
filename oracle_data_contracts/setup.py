"""Setuptools hook for deterministic contract wheels.

Local scientific workflows can leave bytecode under the package root.  It is
not source data and must never be copied from a stale build/lib tree into a
wheel, so filter it during build_py rather than deleting a developer's cache.
"""
from pathlib import Path
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


class build_py(_build_py):
    def run(self):
        super().run()
        # setuptools may reuse build/lib from an earlier local build, so scrub
        # only that disposable build output (never the source-tree cache).
        for cache in Path(self.build_lib).rglob("__pycache__"):
            shutil.rmtree(cache)

    def find_data_files(self, package, src_dir):
        return [path for path in super().find_data_files(package, src_dir) if "/__pycache__/" not in path and not path.endswith((".pyc", ".pyo"))]


setup(cmdclass={"build_py": build_py})
