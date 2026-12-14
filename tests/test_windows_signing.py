"""Portable policy tests for the Windows signing helper (no signer required)."""
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path

import pytest


SPEC = spec_from_file_location("windows_signing", Path("scripts/sign_windows_desktop.py"))
assert SPEC and SPEC.loader
MODULE = module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize("value", ["A" * 40, "aa" * 20, "AA AA AA AA AA AA AA AA AA AA AA AA AA AA AA AA AA AA AA AA"])
def test_normalized_thumbprint_accepts_sha1(value: str) -> None:
    assert MODULE.normalized_thumbprint(value) == "A" * 40


@pytest.mark.parametrize("value", ["", "A" * 39, "Z" * 40, "A" * 41])
def test_normalized_thumbprint_rejects_non_sha1(value: str) -> None:
    with pytest.raises(RuntimeError):
        MODULE.normalized_thumbprint(value)


@pytest.mark.parametrize("value", ["Example Corp\nInjected", "Example Corp\rInjected"])
def test_publisher_rejects_line_injection(value: str) -> None:
    with pytest.raises(RuntimeError):
        MODULE.checked_publisher(value)


@pytest.mark.parametrize("value", ["../escape", "/absolute", "C:relative", "C:\\absolute"])
def test_safe_relative_rejects_escaping_windows_forms(value: str) -> None:
    with pytest.raises(RuntimeError):
        MODULE.safe_relative(value, "test")


def test_safe_relative_accepts_nested_file() -> None:
    assert MODULE.safe_relative("python-runtime/python.exe", "test") == Path("python-runtime") / "python.exe"


def test_release_runner_refuses_local_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    with pytest.raises(RuntimeError, match="GitHub-hosted"):
        MODULE.require_release_runner()


def test_signing_workflow_pins_validated_rust_toolchain() -> None:
    workflow = Path(".github/workflows/sign-desktop-windows.yml").read_text(encoding="utf-8")
    assert "toolchain: '1.100.1'" in workflow
    assert "toolchain: '1.85.0'" not in workflow


def test_signing_workflow_preflights_protected_environment() -> None:
    workflow = Path(".github/workflows/sign-desktop-windows.yml").read_text(encoding="utf-8")
    assert "actions: read" in workflow
    assert "needs: environment-preflight" in workflow
    assert "environment: ${{ needs.environment-preflight.outputs.environment-name }}" in workflow
    assert "environment: desktop-release" not in workflow
    assert 'echo "environment-name=desktop-release" >> "$GITHUB_OUTPUT"' in workflow
    assert "/environments/desktop-release/deployment-branch-policies?per_page=100" in workflow
    assert 'policies.get("total_count") != 1' in workflow
    assert "DESKTOP_RELEASE_POLICY_ATTESTATION" not in workflow


def test_signing_workflow_builds_before_using_signing_credentials() -> None:
    workflow = Path(".github/workflows/sign-desktop-windows.yml").read_text(encoding="utf-8")
    build = workflow.index("Build and check unsigned application without bundling")
    load = workflow.index("Configure SSL.com CodeSignTool release identity")
    bundle = workflow.index("Bundle signed NSIS installer from validated binary")
    verify = workflow.index("Verify signed staged executable inventory")
    assert build < load < bundle < verify
    assert "--no-bundle" in workflow[build:load]
    assert " bundle --bundles nsis" in workflow[bundle:verify]
    assert " build --bundles nsis" not in workflow[load:verify]
    assert "ESIGNER_PASSWORD" not in workflow[:load] + workflow[verify:]
    assert '--main-exe "$WINDOWS_SIGN_CAPTURE_OUTPUT"' in workflow[verify:]
    configs = list(Path("apps").glob("desktop*/src-tauri/tauri.conf.json"))
    assert configs
    for config in configs:
        parsed = json.loads(config.read_text(encoding="utf-8"))
        assert not parsed.get("build", {}).get("beforeBundleCommand")


def test_expected_signature_rejects_wrong_certificate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    candidate = tmp_path / "candidate.exe"; candidate.write_bytes(b"x")
    monkeypatch.setattr(MODULE, "verify_authenticode", lambda *_: None)
    monkeypatch.setattr(MODULE, "signature", lambda _: {"status": "Valid", "thumbprint": "B" * 40, "subject": "Example Corp", "has_rfc3161_timestamp": True, "timestamp_subject": "SSL.com"})
    with pytest.raises(RuntimeError, match="selected certificate"):
        MODULE.expected_our_signature(candidate, "A" * 40, "Example", Path("signtool"))


def test_expected_signature_rejects_missing_timestamp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    candidate = tmp_path / "candidate.exe"; candidate.write_bytes(b"x")
    monkeypatch.setattr(MODULE, "verify_authenticode", lambda *_: None)
    monkeypatch.setattr(MODULE, "signature", lambda _: {"status": "Valid", "thumbprint": "A" * 40, "subject": "Example Corp", "has_rfc3161_timestamp": False, "timestamp_subject": ""})
    with pytest.raises(RuntimeError, match="RFC 3161"):
        MODULE.expected_our_signature(candidate, "A" * 40, "Example", Path("signtool"))


def test_signature_metadata_uses_supported_timestamper_property(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    candidate = tmp_path / "candidate.exe"; candidate.write_bytes(b"x")
    captured: list[list[str]] = []
    scripts: list[str] = []

    def fake_run(command: list[str]) -> str:
        captured.append(command)
        scripts.append(Path(command[5]).read_text(encoding="utf-8"))
        return '{"status":"Valid","subject":"Example Corp","thumbprint":"' + "A" * 40 + '","timestamp_subject":"SSL.com","has_rfc3161_timestamp":true}'

    monkeypatch.setattr(MODULE, "run", fake_run)
    metadata = MODULE.signature(candidate)
    powershell = scripts[0]
    assert captured[0][0] == "pwsh"
    assert captured[0][4] == "-File"
    assert captured[0][6] == str(candidate)
    assert "param([Parameter(Mandatory=$true)][string]$Target)" in powershell
    assert "$ErrorActionPreference='Stop'" in powershell
    assert "Import-Module Microsoft.PowerShell.Security -ErrorAction Stop" in powershell
    assert "-LiteralPath $Target" in powershell
    assert "$null -ne $s.TimeStamperCertificate" in powershell
    assert "SignerInfo" not in powershell
    assert "$args[0]" not in powershell
    assert metadata["has_rfc3161_timestamp"] is True


@pytest.mark.skipif(os.name != "nt", reason="requires the installed Windows PowerShell binary")
def test_signature_reads_real_microsoft_powershell_metadata() -> None:
    powershell = Path(os.environ["SystemRoot"]) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    assert powershell.is_file()
    metadata = MODULE.signature(powershell)
    assert metadata["status"] == "Valid"
    thumbprint = metadata["thumbprint"]
    assert isinstance(thumbprint, str) and len(thumbprint) == 40
    assert all(character in "0123456789ABCDEFabcdef" for character in thumbprint)
    assert isinstance(metadata["subject"], str) and metadata["subject"]
    assert isinstance(metadata["timestamp_subject"], str)
    assert isinstance(metadata["has_rfc3161_timestamp"], bool)


def test_vendor_signature_requires_signtool_success(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    candidate = tmp_path / "vendor.exe"; candidate.write_bytes(b"x")
    monkeypatch.setattr(MODULE, "run", lambda *_: (_ for _ in ()).throw(RuntimeError("WinTrust failed")))
    with pytest.raises(RuntimeError, match="WinTrust failed"):
        MODULE.vendor_signature(candidate, Path("signtool"))


def test_installed_hash_mismatch_never_runs_unverified_uninstaller(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = tmp_path / "runner"; runner.mkdir(); install = runner / "install"
    installer_dir = tmp_path / "bundle"; installer_dir.mkdir(); installer = installer_dir / "setup.exe"; installer.write_bytes(b"installer")
    monkeypatch.setenv("RUNNER_TEMP", str(runner))
    monkeypatch.setattr(MODULE, "signature", lambda _: {"status": "Valid", "thumbprint": "A" * 40, "subject": "Example Corp", "has_rfc3161_timestamp": True, "timestamp_subject": "SSL"})
    monkeypatch.setattr(MODULE, "verify_authenticode", lambda *_: None)
    calls: list[list[str]] = []
    def fake_run(command: list[str]) -> str:
        calls.append(command)
        if command[0] == str(installer):
            (install / "resources").mkdir(parents=True); (install / "app.exe").write_bytes(b"main"); (install / "resources" / "child.exe").write_bytes(b"wrong"); (install / "uninstall.exe").write_bytes(b"uninstall")
        if any(argument.startswith("_?=") for argument in command):
            (install / "app.exe").unlink(missing_ok=True)
        return ""
    monkeypatch.setattr(MODULE, "run", fake_run)
    proof = {"passed": True, "main_exe": {"sha256": __import__("hashlib").sha256(b"main").hexdigest()}, "installer": {"sha256": MODULE.sha256(installer)}, "inventory": [{"relative_path": "child.exe", "action": "preserved_valid_vendor_signature", "sha256": __import__("hashlib").sha256(b"expected").hexdigest()}]}
    args = type("Args", (), {"installer_directory": installer_dir, "install_root": install, "app_exe": "app.exe", "payload_install_root": "resources", "uninstaller_exe": "uninstall.exe"})()
    with pytest.raises(RuntimeError, match="does not match staged hash"):
        MODULE.verify_installed(args, "A" * 40, "Example", Path("signtool"), proof)
    assert not any(any(argument.startswith("_?=") for argument in command) for command in calls)
    assert not install.exists()


def test_swapped_installer_is_rejected_before_execution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = tmp_path / "runner"; runner.mkdir(); install = runner / "install"
    installer_dir = tmp_path / "bundle"; installer_dir.mkdir(); installer = installer_dir / "setup.exe"; installer.write_bytes(b"swapped")
    monkeypatch.setenv("RUNNER_TEMP", str(runner))
    calls: list[list[str]] = []
    monkeypatch.setattr(MODULE, "run", lambda command: calls.append(command) or "")
    proof = {"main_exe": {"sha256": "1" * 64}, "installer": {"sha256": "2" * 64}, "inventory": []}
    args = type("Args", (), {"installer_directory": installer_dir, "install_root": install, "app_exe": "app.exe", "payload_install_root": "resources", "uninstaller_exe": "uninstall.exe"})()
    with pytest.raises(RuntimeError, match="verified release proof hash"):
        MODULE.verify_installed(args, "A" * 40, "Example", Path("signtool"), proof)
    assert calls == []
    assert not install.exists()


def test_malformed_inventory_is_rejected_before_installer_execution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = tmp_path / "runner"; runner.mkdir(); install = runner / "install"
    installer_dir = tmp_path / "bundle"; installer_dir.mkdir(); installer = installer_dir / "setup.exe"; installer.write_bytes(b"installer")
    monkeypatch.setenv("RUNNER_TEMP", str(runner))
    calls: list[list[str]] = []
    monkeypatch.setattr(MODULE, "run", lambda command: calls.append(command) or "")
    proof = {"main_exe": {"sha256": "1" * 64}, "installer": {"sha256": MODULE.sha256(installer)}, "inventory": [{"relative_path": "child.exe", "sha256": "2" * 64}]}
    args = type("Args", (), {"installer_directory": installer_dir, "install_root": install, "app_exe": "app.exe", "payload_install_root": "resources", "uninstaller_exe": "uninstall.exe"})()
    with pytest.raises(RuntimeError, match="classification"):
        MODULE.verify_installed(args, "A" * 40, "Example", Path("signtool"), proof)
    assert calls == []


def test_release_proof_binds_identity_mode_source_and_inventory(tmp_path: Path) -> None:
    inventory = [{"relative_path": "node.exe", "action": "signed_unsigned_payload", "sha256": "1" * 64}]
    proof = {
        "passed": True,
        "mode": "verify-release",
        "certificate_thumbprint": "A" * 40,
        "expected_publisher": "Example Corp",
        "effective_mode": "PROD",
        "source_sha": "b" * 40,
        "inventory": inventory,
        "inventory_sha256": MODULE.inventory_digest(inventory),
    }
    path = tmp_path / "proof.json"
    path.write_text(__import__("json").dumps(proof))
    assert MODULE.read_proof(path, expected_mode="verify-release", thumbprint="A" * 40, publisher="Example Corp", effective_mode="PROD", source_sha="b" * 40) == proof
    proof["source_sha"] = "c" * 40
    path.write_text(__import__("json").dumps(proof))
    with pytest.raises(RuntimeError, match="source revision"):
        MODULE.read_proof(path, expected_mode="verify-release", thumbprint="A" * 40, publisher="Example Corp", effective_mode="PROD", source_sha="b" * 40)


@pytest.mark.parametrize("passed", [False, "true", 1])
def test_release_proof_requires_literal_boolean_success(tmp_path: Path, passed: object) -> None:
    inventory: list[object] = []
    proof = {
        "passed": passed,
        "mode": "verify-release",
        "certificate_thumbprint": "A" * 40,
        "expected_publisher": "Example Corp",
        "effective_mode": "PROD",
        "source_sha": "b" * 40,
        "inventory": inventory,
        "inventory_sha256": MODULE.inventory_digest(inventory),
    }
    path = tmp_path / "proof.json"
    path.write_text(__import__("json").dumps(proof))
    with pytest.raises(RuntimeError, match="missing or did not pass"):
        MODULE.read_proof(path, expected_mode="verify-release", thumbprint="A" * 40, publisher="Example Corp", effective_mode="PROD", source_sha="b" * 40)


def test_staged_inventory_preserves_own_signature_classification(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    child = tmp_path / "child.exe"; child.write_bytes(b"signed-child")
    entry = {"relative_path": "child.exe", "action": "signed_unsigned_payload", "sha256": MODULE.sha256(child)}
    verified: list[Path] = []
    monkeypatch.setattr(MODULE, "expected_our_signature", lambda path, *_: verified.append(path) or {"status": "Valid"})
    monkeypatch.setattr(MODULE, "vendor_signature", lambda *_: pytest.fail("own signature was downgraded to vendor"))
    result = MODULE.verify_staged_inventory(tmp_path, {"inventory": [entry]}, "A" * 40, "Example", Path("signtool"))
    assert verified == [child]
    assert result[0]["action"] == "signed_unsigned_payload"
