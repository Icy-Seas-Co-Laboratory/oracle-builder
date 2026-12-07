#!/usr/bin/env python3
"""Exercise a Tauri NSIS artifact only on an ephemeral GitHub Windows runner.

This intentionally refuses operator machines.  It installs to a unique temp
directory, never sends UI input, and removes only the process tree and files it
created.  The CI log is evidence for a real fresh-install/launch/uninstall
path, not an interactive acceptance test.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import sys
import tempfile
import time
import uuid


def fail(message: str) -> None:
    raise RuntimeError(message)


def require_ci_windows() -> None:
    if (os.name != "nt" or os.environ.get("GITHUB_ACTIONS") != "true"
            or os.environ.get("RUNNER_OS") != "Windows"
            or os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted"):
        fail("This installed-app smoke is restricted to ephemeral GitHub Actions Windows runners.")


def safe_relative(value: str, label: str) -> Path:
    path = Path(value)
    windows_path = PureWindowsPath(value)
    if (path.is_absolute() or windows_path.is_absolute() or windows_path.drive
            or windows_path.root or ".." in windows_path.parts):
        fail(f"{label} must be a relative path below the owned installation directory.")
    return path


def run_logged(command: list[str], log: Path, *, cwd: Path | None = None, env: dict[str, str] | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    log.write_text(result.stdout, encoding="utf-8", errors="replace")
    if result.returncode:
        fail(f"command failed ({result.returncode}): {command[0]}")
    return result


def owned_window_titles(pid: int) -> list[str]:
    user32 = ctypes.windll.user32
    titles: list[str] = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int

    @callback_type
    def visit(hwnd: int, _: int) -> bool:
        process_id = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
        if process_id.value == pid and user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            if length:
                text = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, text, len(text))
                if text.value:
                    titles.append(text.value)
        return True

    user32.EnumWindows(visit, 0)
    return titles


def terminate_owned_tree(process: subprocess.Popen[str], log: Path) -> None:
    if process.poll() is not None:
        return
    # taskkill's /T scope is rooted at this Popen PID.  We never enumerate or
    # target unrelated processes.
    result = subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
    log.write_text(result.stdout, encoding="utf-8", errors="replace")
    process.wait(timeout=30)


def exact_installer(directory: Path) -> Path:
    candidates = sorted(path for path in directory.glob("*.exe") if path.is_file())
    if len(candidates) != 1:
        fail(f"Expected exactly one NSIS installer in {directory}, found {len(candidates)}.")
    return candidates[0]


def require_under_install(path: Path, install: Path, label: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(install.resolve())
    except ValueError:
        fail(f"{label} resolved outside the owned installation directory.")
    return resolved


def wait_for_removal(path: Path, *, seconds: int = 30) -> None:
    deadline = time.monotonic() + seconds
    while path.exists() and time.monotonic() < deadline:
        time.sleep(0.25)
    if path.exists():
        fail("Uninstaller did not remove the installed application binary within the bounded wait.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--installer-directory", required=True, type=Path)
    parser.add_argument("--app-id", required=True)
    parser.add_argument("--app-exe", required=True)
    parser.add_argument("--expected-window-title", required=True)
    parser.add_argument("--node-relative")
    parser.add_argument("--python-relative")
    parser.add_argument("--python-import", action="append", default=[])
    parser.add_argument("--log-directory", required=True, type=Path)
    args = parser.parse_args()
    require_ci_windows()
    if not args.app_id.startswith("org.") or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-" for char in args.app_id):
        fail("--app-id must be a reverse-DNS identifier.")
    app_exe = safe_relative(args.app_exe, "--app-exe")
    node_relative = None if args.node_relative is None else safe_relative(args.node_relative, "--node-relative")
    python_relative = None if args.python_relative is None else safe_relative(args.python_relative, "--python-relative")
    installer = exact_installer(args.installer_directory.resolve())
    log_directory = args.log_directory.resolve(); log_directory.mkdir(parents=True, exist_ok=True)
    result: dict[str, object] = {"app_id": args.app_id, "installer": str(installer), "passed": False}
    root = Path(tempfile.mkdtemp(prefix="desktop-installed-smoke-")); install = root / "install"; empty = root / "empty"; empty.mkdir()
    if any(char.isspace() for char in str(install)):
        fail("Temporary install path must not contain whitespace for NSIS /D handling.")
    marker_name = f"codex-ci-preserve-{uuid.uuid4().hex}.marker"
    marker_roots = (Path(os.environ["APPDATA"]).resolve(), Path(os.environ["LOCALAPPDATA"]).resolve())
    markers = [root / args.app_id / marker_name for root in marker_roots]
    launched: subprocess.Popen[str] | None = None
    installed = False
    uninstalled = False
    try:
        run_logged([str(installer), "/S", f"/D={install}"], log_directory / "installer.log", timeout=180)
        installed = True
        executable = require_under_install(install / app_exe, install, "Installed application executable")
        if not executable.is_file():
            fail(f"Installed application binary is missing: {executable}")
        environment = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"}}
        environment["PYTHONNOUSERSITE"] = "1"
        if node_relative is not None:
            node = require_under_install(install / node_relative, install, "Installed private Node")
            if not node.is_file(): fail(f"Installed private Node is missing: {node}")
            node_version = run_logged([str(node), "--version"], log_directory / "node-version.log", cwd=empty, env=environment).stdout.strip()
            if node_version != "v24.23.0": fail(f"Installed private Node version is {node_version}, expected v24.23.0.")
            result["node_version"] = node_version
        if python_relative is not None:
            python = require_under_install(install / python_relative, install, "Installed private Python")
            if not python.is_file(): fail(f"Installed private Python is missing: {python}")
            probe = "import importlib,json,sys; names=" + repr(args.python_import) + "; print(json.dumps({'version':sys.version.split()[0],'executable':sys.executable,'prefix':sys.prefix,'base_prefix':sys.base_prefix,'modules':{name:getattr(importlib.import_module(name),'__file__',None) for name in names}},sort_keys=True))"
            python_environment = {**environment, "CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "2"}
            details = json.loads(run_logged([str(python), "-I", "-c", probe], log_directory / "python-import.log", cwd=empty, env=python_environment, timeout=120).stdout)
            if details["version"] != "3.12.16": fail(f"Installed private Python version is {details['version']}, expected 3.12.16.")
            for key in ("executable", "prefix", "base_prefix"):
                require_under_install(Path(str(details[key])), install, f"Installed private Python {key}")
            for name, filename in dict(details["modules"]).items():
                if not filename: fail(f"Installed private Python import {name} has no module file.")
                require_under_install(Path(str(filename)), install, f"Installed private Python import {name}")
            result["python_version"] = details["version"]
        for marker in markers:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("created by GitHub Actions installed-app smoke\n", encoding="utf-8")
        launched = subprocess.Popen([str(executable)], cwd=empty, env=environment, text=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + 15
        titles: set[str] = set()
        while time.monotonic() < deadline:
            if launched.poll() is not None: fail(f"Installed GUI exited early with status {launched.returncode}.")
            titles.update(owned_window_titles(launched.pid))
            time.sleep(0.25)
        if not titles: fail("Installed GUI stayed alive but exposed no visible owned window title within 15 seconds.")
        if args.expected_window_title not in titles:
            fail(f"Installed GUI never exposed expected window title: {args.expected_window_title!r}.")
        error_titles = sorted(title for title in titles if "error" in title.casefold())
        if error_titles:
            fail(f"Installed GUI exposed an error window title: {error_titles!r}.")
        result.update({"gui_pid": launched.pid, "window_titles": sorted(titles), "observed_seconds": 15})
        terminate_owned_tree(launched, log_directory / "owned-process-termination.log")
        launched = None
        uninstallers = sorted(path for path in install.glob("uninstall*.exe") if path.is_file())
        if len(uninstallers) != 1: fail(f"Expected exactly one installed NSIS uninstaller, found {len(uninstallers)}.")
        bootstrap = root / "owned-uninstall-bootstrap.exe"
        shutil.copy2(uninstallers[0], bootstrap)
        # NSIS documents _?= as a final argument.  The copied bootstrap keeps
        # the caller alive while the owned install tree is removed; removal is
        # independently bounded and checked below.
        run_logged([str(bootstrap), "/S", f"_?={install}"], log_directory / "uninstaller.log", timeout=180)
        uninstalled = True
        wait_for_removal(executable)
        if any(not marker.is_file() for marker in markers): fail("Uninstall removed a private AppData fixture marker.")
        result["appdata_marker_preserved"] = True
        result["passed"] = True
    finally:
        if launched is not None:
            try: terminate_owned_tree(launched, log_directory / "owned-process-termination.log")
            except (OSError, subprocess.SubprocessError): pass
        if installed and not uninstalled and install.exists():
            # A failure after a successful install must still leave the runner
            # clean. The candidate remains constrained to our unique /D root.
            candidates = sorted(path for path in install.glob("uninstall*.exe") if path.is_file())
            if len(candidates) == 1:
                try:
                    bootstrap = root / "owned-cleanup-uninstall-bootstrap.exe"
                    shutil.copy2(candidates[0], bootstrap)
                    run_logged([str(bootstrap), "/S", f"_?={install}"], log_directory / "cleanup-uninstaller.log", timeout=180)
                    uninstalled = True
                except (OSError, subprocess.SubprocessError, RuntimeError):
                    pass
        result["cleanup_install_root_removed"] = not install.exists()
        (log_directory / "acceptance.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for marker in markers:
            if marker.exists(): marker.unlink()
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
