"""Platform-neutral checks for the macOS release-signing policy."""

from __future__ import annotations

import importlib.util
from argparse import Namespace
import json
import os
from pathlib import Path
import plistlib
import subprocess

import pytest


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "oracle_macos_signing", ROOT / "scripts/sign_macos_desktop.py"
)
assert SPEC is not None and SPEC.loader is not None
SIGNING = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SIGNING)


def test_jit_entitlements_are_exactly_least_privilege():
    path = ROOT / "deploy/desktop/macos-jit.entitlements.plist"
    assert plistlib.loads(path.read_bytes()) == SIGNING.EXPECTED_JIT_ENTITLEMENTS
    assert SIGNING.EXPECTED_JIT_ENTITLEMENTS == {
        "com.apple.security.cs.allow-jit": True
    }


def test_python_llvm_entitlements_are_exactly_scoped():
    path = ROOT / "deploy/desktop/macos-python-llvm.entitlements.plist"
    assert plistlib.loads(path.read_bytes()) == SIGNING.EXPECTED_PYTHON_LLVM_ENTITLEMENTS
    assert SIGNING.EXPECTED_PYTHON_LLVM_ENTITLEMENTS == {
        "com.apple.security.cs.allow-jit": True,
        "com.apple.security.cs.allow-unsigned-executable-memory": True,
    }


def server_runtime(tmp_path, *, packages=None, python_version="Python 3.12.16"):
    resources = tmp_path / "Contents/Resources/resources"
    (resources / "bin").mkdir(parents=True)
    for launcher in ("python", "python3.12"):
        (resources / "bin" / launcher).write_bytes(bytes.fromhex("feedfacf"))
    library = resources / "lib/python3.12/site-packages/llvmlite/binding/libllvmlite.dylib"
    library.parent.mkdir(parents=True)
    library.write_bytes(bytes.fromhex("feedfacf"))
    numba = resources / "lib/python3.12/site-packages/numba/__init__.py"
    numba.parent.mkdir(parents=True)
    numba.write_text("# fixture\n")
    manifest = {
        "schema": 1,
        "python": "bin/python",
        "python_version": python_version,
        "installed_packages": (
            ["llvmlite==0.49.0", "numba==0.67.0"] if packages is None else packages
        ),
    }
    (resources / "runtime-manifest.json").write_text(json.dumps(manifest))
    return resources, library


def test_server_llvm_exception_applies_only_to_manifest_backed_python_hosts(tmp_path):
    resources, library = server_runtime(tmp_path)
    (resources / "node").write_bytes(bytes.fromhex("feedfacf"))
    policy = SIGNING.entitlement_policy(
        tmp_path, SIGNING.PELAGIA_SERVER_APP_IDENTIFIER
    )
    assert policy[SIGNING.NODE_RELATIVE_PATH] == SIGNING.EXPECTED_JIT_ENTITLEMENTS
    assert policy[Path("Contents/Resources/resources/bin/python")] == (
        SIGNING.EXPECTED_PYTHON_LLVM_ENTITLEMENTS
    )
    assert policy[Path("Contents/Resources/resources/bin/python3.12")] == (
        SIGNING.EXPECTED_PYTHON_LLVM_ENTITLEMENTS
    )
    assert library.relative_to(tmp_path) not in policy


def test_oracle_python_and_node_remain_map_jit_only(tmp_path):
    resources = tmp_path / "Contents/Resources/resources"
    runtime = resources / "python-runtime"
    (runtime / "bin").mkdir(parents=True)
    for path in (
        resources / "node",
        runtime / "bin/python",
        runtime / "bin/python3",
        runtime / "bin/python3.12",
    ):
        path.write_bytes(bytes.fromhex("feedfacf"))
    (runtime / "runtime-manifest.json").write_text(
        json.dumps({"schema": 1, "python": "bin/python"})
    )
    policy = SIGNING.entitlement_policy(tmp_path, SIGNING.DEFAULT_APP_IDENTIFIER)
    assert set(policy) == SIGNING.ORACLE_REQUIRED_JIT_HOSTS
    assert all(value == SIGNING.EXPECTED_JIT_ENTITLEMENTS for value in policy.values())


@pytest.mark.parametrize(
    "packages",
    [
        ["llvmlite==0.49.0"],
        ["numba==0.67.0"],
        ["llvmlite==0.49.0", "numba>=0.67.0"],
        ["llvmlite==0.49.0", "numba==0.67.0", "numba==0.67.0"],
        {"llvmlite": "0.49.0", "numba": "0.67.0"},
    ],
)
def test_server_llvm_exception_rejects_absent_or_malformed_dependencies(
    tmp_path, packages
):
    server_runtime(tmp_path, packages=packages)
    with pytest.raises(RuntimeError, match="manifest|requires exactly"):
        SIGNING.entitlement_policy(tmp_path, SIGNING.PELAGIA_SERVER_APP_IDENTIFIER)


def test_server_llvm_exception_requires_real_packaged_library(tmp_path):
    _resources, library = server_runtime(tmp_path)
    library.write_text("not Mach-O")
    with pytest.raises(RuntimeError, match="llvmlite runtime library is missing"):
        SIGNING.entitlement_policy(tmp_path, SIGNING.PELAGIA_SERVER_APP_IDENTIFIER)


@pytest.mark.parametrize("package", ["llvmlite", "numba"])
def test_server_llvm_exception_rejects_parent_symlink_escape(tmp_path, package):
    app = tmp_path / "Server.app"
    resources, library = server_runtime(app)
    outside = tmp_path / "outside"
    outside.mkdir()
    if package == "llvmlite":
        library.unlink()
        library.parent.rmdir()
        (outside / library.name).write_bytes(bytes.fromhex("feedfacf"))
        library.parent.symlink_to(outside, target_is_directory=True)
    else:
        package_dir = resources / "lib/python3.12/site-packages/numba"
        (package_dir / "__init__.py").unlink()
        package_dir.rmdir()
        (outside / "__init__.py").write_text("# escaped fixture\n")
        package_dir.symlink_to(outside, target_is_directory=True)
    with pytest.raises(RuntimeError, match="escapes the private runtime"):
        SIGNING.entitlement_policy(app, SIGNING.PELAGIA_SERVER_APP_IDENTIFIER)


def test_server_llvm_exception_rejects_symlinked_runtime(tmp_path):
    source = tmp_path / "source"
    resources, _library = server_runtime(source)
    app = tmp_path / "Server.app"
    runtime = app / "Contents/Resources/resources"
    runtime.parent.mkdir(parents=True)
    runtime.symlink_to(resources, target_is_directory=True)
    with pytest.raises(RuntimeError, match="must not be a symbolic link"):
        SIGNING.entitlement_policy(app, SIGNING.PELAGIA_SERVER_APP_IDENTIFIER)


def test_jit_entitlements_apply_only_to_fixed_manifest_backed_hosts(tmp_path):
    resources = tmp_path / "Contents/Resources/resources"
    runtime = resources / "python-runtime"
    (runtime / "bin").mkdir(parents=True)
    resources.mkdir(parents=True, exist_ok=True)
    for path in (resources / "node", runtime / "bin/python", runtime / "bin/python3.12"):
        path.write_bytes(bytes.fromhex("feedfacf"))
    (runtime / "runtime-manifest.json").write_text(
        '{"schema": 1, "python": "bin/python"}'
    )
    assert SIGNING.jit_hosts(tmp_path) == {
        Path("Contents/Resources/resources/node"),
        Path("Contents/Resources/resources/python-runtime/bin/python"),
        Path("Contents/Resources/resources/python-runtime/bin/python3.12"),
    }


def test_server_prefix_python_is_manifest_gated(tmp_path):
    resources = tmp_path / "Contents/Resources/resources"
    (resources / "bin").mkdir(parents=True)
    python = resources / "bin/python"
    python.write_bytes(bytes.fromhex("feedfacf"))
    try:
        SIGNING.jit_hosts(tmp_path)
    except RuntimeError as error:
        assert "without" in str(error)
    else:
        raise AssertionError("an unmanifested Python host must not receive JIT permission")
    (resources / "runtime-manifest.json").write_text(
        '{"schema": 1, "python": "bin/python"}'
    )
    assert SIGNING.jit_hosts(tmp_path) == {
        Path("Contents/Resources/resources/bin/python")
    }


def test_embedded_identifiers_are_stable_and_path_unique(tmp_path):
    first = tmp_path / "one.so"
    second = tmp_path / "nested" / "one.so"
    second.parent.mkdir()
    assert SIGNING.embedded_identifier(tmp_path, first) == SIGNING.embedded_identifier(
        tmp_path, first
    )
    assert SIGNING.embedded_identifier(tmp_path, first) != SIGNING.embedded_identifier(
        tmp_path, second
    )


def test_client_node_only_manifest_does_not_require_python(tmp_path):
    resources = tmp_path / "Contents/Resources/resources"
    resources.mkdir(parents=True)
    (resources / "node").write_bytes(bytes.fromhex("feedfacf"))
    (resources / "runtime-manifest.json").write_text(json.dumps({
        "schema": 1, "application": "pelagia-client", "node": "24.23.0"
    }))
    assert SIGNING.jit_hosts(tmp_path) == {SIGNING.NODE_RELATIVE_PATH}


@pytest.mark.parametrize("declaration", [None, "", "bin/elsewhere"])
def test_node_manifest_cannot_hide_an_invalid_python_declaration(tmp_path, declaration):
    resources = tmp_path / "Contents/Resources/resources"
    resources.mkdir(parents=True)
    (resources / "node").write_bytes(bytes.fromhex("feedfacf"))
    (resources / "runtime-manifest.json").write_text(json.dumps({
        "schema": 1, "application": "pelagia-client", "node": "24.23.0",
        "python": declaration,
    }))
    with pytest.raises(RuntimeError, match="invalid Python launcher"):
        SIGNING.jit_hosts(tmp_path)


def test_node_manifest_cannot_authorize_an_undeclared_python_host(tmp_path):
    resources = tmp_path / "Contents/Resources/resources"
    (resources / "bin").mkdir(parents=True)
    for path in (resources / "node", resources / "bin/python"):
        path.write_bytes(bytes.fromhex("feedfacf"))
    (resources / "runtime-manifest.json").write_text(json.dumps({
        "schema": 1, "application": "pelagia-client", "node": "24.23.0"
    }))
    with pytest.raises(RuntimeError, match="invalid Python launcher"):
        SIGNING.jit_hosts(tmp_path)


def test_notary_authentication_methods_are_mutually_exclusive(tmp_path):
    key = tmp_path / "AuthKey_TEST.p8"
    key.write_text("test-only-placeholder")
    api = Namespace(
        notary_keychain_profile=None,
        notary_api_key_path=key,
        notary_api_key_id="TEST",
        notary_api_issuer="issuer",
    )
    assert SIGNING.notary_credentials(api) == (
        "--key",
        str(key),
        "--key-id",
        "TEST",
        "--issuer",
        "issuer",
    )
    api.notary_keychain_profile = "profile"
    try:
        SIGNING.notary_credentials(api)
    except RuntimeError as error:
        assert "mutually exclusive" in str(error)
    else:
        raise AssertionError("mixed notary authentication must be rejected")


def result(stdout: bytes = b""):
    return subprocess.CompletedProcess([], 0, stdout=stdout, stderr=b"")


def test_submit_to_notary_submits_the_requested_path(monkeypatch, tmp_path):
    payload = tmp_path / "payload.zip"
    calls = []

    def fake_run(*arguments, **_kwargs):
        calls.append(arguments)
        if arguments[2] == "submit":
            return result(b'{"id":"submission-1","status":"Accepted"}')
        return result(b'{"issues":null,"status":"Accepted"}')

    monkeypatch.setattr(SIGNING, "run", fake_run)
    evidence = SIGNING.submit_to_notary(payload, ("--keychain-profile", "test"))
    assert calls[0][3] == payload
    assert evidence["id"] == "submission-1"
    assert calls[1][2:4] == ("log", "submission-1")


def signing_layout(tmp_path):
    bundle = tmp_path / "bundle"
    app = bundle / "macos/Test.app"
    app.mkdir(parents=True)
    (bundle / "dmg").mkdir(parents=True)
    (bundle / "share/create-dmg/support").mkdir(parents=True)
    return app, bundle


def test_dmg_output_rejects_symlinks_and_sealed_trees(tmp_path):
    app, bundle = signing_layout(tmp_path)
    victim = tmp_path / "victim.dmg"
    victim.write_text("preserve")
    link = tmp_path / "linked.dmg"
    link.symlink_to(victim)
    with pytest.raises(RuntimeError, match="symbolic link"):
        SIGNING.safe_dmg_output(app, link)
    assert victim.read_text() == "preserve"
    with pytest.raises(RuntimeError, match="outside"):
        SIGNING.safe_dmg_output(app, app / "inside.dmg")
    with pytest.raises(RuntimeError, match="outside"):
        SIGNING.safe_dmg_output(app, bundle / "share/inside.dmg")
    with pytest.raises(RuntimeError, match="outside"):
        SIGNING.safe_dmg_output(app, bundle / "dmg/inside.dmg")
    signed_output = tmp_path / "desktop-signed"
    signed_output.mkdir()
    assert SIGNING.safe_dmg_output(app, signed_output / "Test.dmg") == (
        signed_output / "Test.dmg"
    )


def test_notary_evidence_uses_exclusive_random_temporary_file(tmp_path):
    evidence = tmp_path / "release.dmg.notary.json"
    victim = tmp_path / "victim"
    victim.write_text("preserve")
    (tmp_path / ".release.dmg.notary.json.tmp").symlink_to(victim)
    SIGNING.write_notary_evidence(evidence, {"schema": 1})
    assert victim.read_text() == "preserve"
    assert json.loads(evidence.read_text()) == {"schema": 1}


def mount_run(monkeypatch, *, extra_app=False, invalid_plist=False):
    state = {"mounted": False, "detached": False, "mount": None, "detach_target": None}

    def fake_ismount(path):
        return state["mounted"] and Path(path) == state["mount"]

    def fake_run(*arguments, **_kwargs):
        if arguments[:3] == ("hdiutil", "attach", "-readonly"):
            mount = Path(arguments[arguments.index("-mountpoint") + 1])
            state.update(mounted=True, mount=mount)
            (mount / "Expected.app").mkdir()
            if extra_app:
                (mount / "Other.app").mkdir()
            if invalid_plist:
                return result(b"not a plist")
            return result(
                plistlib.dumps(
                    {
                        "system-entities": [
                            {"dev-entry": "/dev/disk-test", "mount-point": str(mount)}
                        ]
                    }
                )
            )
        if arguments[:2] == ("hdiutil", "detach"):
            state.update(mounted=False, detached=True, detach_target=arguments[-1])
        return result()

    monkeypatch.setattr(SIGNING.os.path, "ismount", fake_ismount)
    monkeypatch.setattr(SIGNING, "run", fake_run)
    return state


def test_mounted_payload_matches_cdhash_and_gets_full_verification(monkeypatch, tmp_path):
    state = mount_run(monkeypatch)
    verified = []
    monkeypatch.setattr(SIGNING, "code_directory_hash", lambda _path: "accepted-cdhash")
    monkeypatch.setattr(SIGNING, "verify_app", lambda *arguments: verified.append(arguments))
    SIGNING.validate_dmg_payload(
        tmp_path / "release.dmg",
        "Expected.app",
        "accepted-cdhash",
        "fingerprint",
        "Developer ID Application: Test",
    )
    assert verified and verified[0][1:] == (
        "fingerprint",
        "Developer ID Application: Test",
    )
    assert state["detached"]
    assert state["detach_target"] == "/dev/disk-test"


@pytest.mark.parametrize("extra_app,invalid_plist", [(True, False), (False, True)])
def test_invalid_mounted_payload_always_detaches(
    monkeypatch, tmp_path, extra_app, invalid_plist
):
    state = mount_run(monkeypatch, extra_app=extra_app, invalid_plist=invalid_plist)
    monkeypatch.setattr(SIGNING, "code_directory_hash", lambda _path: "accepted-cdhash")
    with pytest.raises((RuntimeError, plistlib.InvalidFileException)):
        SIGNING.validate_dmg_payload(
            tmp_path / "release.dmg",
            "Expected.app",
            "accepted-cdhash",
            "fingerprint",
            "Developer ID Application: Test",
        )
    assert state["detached"]


def test_mounted_payload_rejects_cdhash_substitution(monkeypatch, tmp_path):
    state = mount_run(monkeypatch)
    monkeypatch.setattr(SIGNING, "code_directory_hash", lambda _path: "different")
    monkeypatch.setattr(
        SIGNING, "verify_app", lambda *_args: pytest.fail("substituted app was verified")
    )
    with pytest.raises(RuntimeError, match="does not match"):
        SIGNING.validate_dmg_payload(
            tmp_path / "release.dmg",
            "Expected.app",
            "accepted-cdhash",
            "fingerprint",
            "Developer ID Application: Test",
        )
    assert state["detached"]


def test_notarized_packaging_order_is_app_then_dmg(monkeypatch, tmp_path):
    calls = []
    app = tmp_path / "Test.app"
    output = tmp_path / "Test.dmg"
    credentials = ("--keychain-profile", "test")
    monkeypatch.setattr(
        SIGNING,
        "notarize_app",
        lambda *_args: calls.append("notarize_app") or {"cdhash": "accepted"},
    )
    monkeypatch.setattr(
        SIGNING, "verify_app", lambda *_args: calls.append("verify_stapled_app")
    )
    monkeypatch.setattr(
        SIGNING, "build_dmg", lambda *_args: calls.append("build_dmg") or output
    )
    monkeypatch.setattr(
        SIGNING, "notarize_dmg", lambda *_args: calls.append("notarize_dmg")
    )
    assert SIGNING.package_dmg(
        app, output, "fingerprint", "Developer ID Application: Test", credentials
    ) == output
    assert calls == ["notarize_app", "verify_stapled_app", "build_dmg", "notarize_dmg"]


def test_verify_only_rejects_mutation_and_never_signs(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="cannot be combined"):
        SIGNING.validate_mode(
            Namespace(verify_only=True, dmg_output=tmp_path / "out.dmg", notarize=False)
        )

    app = tmp_path / "Test.app"
    (app / "Contents").mkdir(parents=True)
    (app / "Contents/Info.plist").write_bytes(
        plistlib.dumps({"CFBundleIdentifier": "test.identifier"})
    )
    arguments = Namespace(
        app=app,
        app_identifier="test.identifier",
        identity="identity",
        entitlements=tmp_path / "entitlements.plist",
        verify_only=True,
        dmg_output=None,
        notarize=False,
        notary_keychain_profile=None,
        notary_api_key_path=None,
        notary_api_key_id=None,
        notary_api_issuer=None,
    )
    monkeypatch.setattr(SIGNING, "parse_args", lambda: arguments)
    monkeypatch.setattr(SIGNING.sys, "platform", "darwin")
    monkeypatch.setattr(
        SIGNING,
        "resolve_developer_id",
        lambda _selector: ("fingerprint", "Developer ID Application: Test"),
    )
    monkeypatch.setattr(
        SIGNING, "sign_app", lambda *_args: pytest.fail("verify-only signed the app")
    )
    verified = []
    monkeypatch.setattr(SIGNING, "verify_app", lambda *_args: verified.append(True))
    assert SIGNING.main() == 0
    assert verified == [True]


def test_server_smoke_runs_after_verification_before_notary_packaging(monkeypatch, tmp_path):
    app = tmp_path / "Server.app"
    (app / "Contents").mkdir(parents=True)
    (app / "Contents/Info.plist").write_bytes(
        plistlib.dumps({"CFBundleIdentifier": SIGNING.PELAGIA_SERVER_APP_IDENTIFIER})
    )
    arguments = Namespace(
        app=app,
        app_identifier=SIGNING.PELAGIA_SERVER_APP_IDENTIFIER,
        identity="identity",
        entitlements=tmp_path / "jit.plist",
        python_entitlements=tmp_path / "llvm.plist",
        verify_only=False,
        dmg_output=tmp_path / "Server.dmg",
        notarize=True,
        notary_keychain_profile="profile",
        notary_api_key_path=None,
        notary_api_key_id=None,
        notary_api_issuer=None,
    )
    calls = []
    monkeypatch.setattr(SIGNING, "parse_args", lambda: arguments)
    monkeypatch.setattr(SIGNING.sys, "platform", "darwin")
    monkeypatch.setattr(
        SIGNING,
        "resolve_developer_id",
        lambda _selector: ("fingerprint", "Developer ID Application: Test"),
    )
    monkeypatch.setattr(SIGNING, "sign_app", lambda *_args: calls.append("sign"))
    monkeypatch.setattr(SIGNING, "verify_app", lambda *_args: calls.append("verify"))
    monkeypatch.setattr(
        SIGNING, "run_server_scientific_smoke", lambda *_args: calls.append("smoke")
    )
    monkeypatch.setattr(SIGNING, "package_dmg", lambda *_args: calls.append("package"))
    assert SIGNING.main() == 0
    assert calls == ["sign", "verify", "smoke", "package"]
