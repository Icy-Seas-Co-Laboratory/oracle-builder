"""Portable policy checks for the manual Linux provenance workflow."""
from pathlib import Path


WORKFLOW = Path(".github/workflows/sign-desktop-linux.yml")
ATTEST_SHA = "1e69f48acb82d1966a394da916b4c1698aa569d6"


def test_linux_attestation_is_manual_and_default_branch_gated() -> None:
    workflow = WORKFLOW.read_text()
    assert "workflow_dispatch:" in workflow
    assert "github.ref == format('refs/heads/{0}', github.event.repository.default_branch)" in workflow
    assert "pull_request:" not in workflow
    assert "push:" not in workflow


def test_attestation_permissions_are_scoped_to_the_attestation_job() -> None:
    workflow = WORKFLOW.read_text()
    job = workflow.split("  attest-linux:\n", 1)[1]
    assert "      contents: read" in job
    assert "      id-token: write" in job
    assert "      attestations: write" in job
    assert "      artifact-metadata: write" in job
    assert "packages: write" not in workflow


def test_attestation_uses_pinned_official_action_and_exact_linux_subjects() -> None:
    workflow = WORKFLOW.read_text()
    assert f"actions/attest@{ATTEST_SHA}" in workflow
    assert "actions/attest-build-provenance" not in workflow
    for suffix in ("deb/*.deb", "appimage/*.AppImage", "rpm/*.rpm"):
        assert f"target/release/bundle/{suffix}" in workflow
    assert "distribution/linux/oracle-builder/*.deb" in workflow
    assert "distribution/linux/oracle-builder/*.AppImage" in workflow
    assert "distribution/linux/oracle-builder/*.rpm" in workflow
    assert "sha256sum -- *.deb *.AppImage *.rpm > SHA256SUMS" in workflow
    assert "source-run.json" in workflow
    assert "id: attest" in workflow
    assert "steps.attest.outputs.bundle-path" in workflow
    assert "attestation.json" in workflow


def test_policy_test_is_isolated_and_uses_ci_proven_rust() -> None:
    workflow = WORKFLOW.read_text()
    assert "uv run --no-project --python 3.12 --with pytest==9.1.1 pytest --noconftest" in workflow
    assert "toolchain: '1.100.1'" in workflow
    assert "Expected one .deb" in workflow
    assert "Expected one .AppImage" in workflow
    assert "Expected one .rpm" in workflow


def test_every_action_reference_is_immutable() -> None:
    workflow = WORKFLOW.read_text()
    for line in workflow.splitlines():
        if "uses: " in line:
            reference = line.split("uses: ", 1)[1].strip()
            assert "@" in reference
            assert len(reference.rsplit("@", 1)[1]) == 40


def test_attestation_does_not_publish_or_create_releases() -> None:
    workflow = WORKFLOW.read_text().lower()
    assert "gh release" not in workflow
    assert "softprops/action-gh-release" not in workflow
    assert "git tag" not in workflow
