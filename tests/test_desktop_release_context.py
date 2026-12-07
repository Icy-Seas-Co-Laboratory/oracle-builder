from __future__ import annotations

import base64
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("desktop_release_context", Path("scripts/desktop_release_context.py"))
assert SPEC and SPEC.loader
context = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(context)

SHA = "a" * 40


def install_api(monkeypatch: pytest.MonkeyPatch, *, tag: str = "v0.4.0", source: str = SHA,
                release_id: int = 42, project_version: str = "0.4.0", annotated: bool = False,
                compare_status: str = "identical", draft: bool = False, published: str | None = "2026-12-07T00:00:00Z") -> None:
    calls: list[str] = []
    def fake(endpoint: str) -> dict:
        calls.append(endpoint)
        if endpoint.endswith(f"/releases/tags/{tag}"):
            return {"tag_name": tag, "draft": draft, "published_at": published, "id": release_id}
        if endpoint.endswith(f"/git/ref/tags/{tag}"):
            return {"object": {"type": "tag", "sha": "b" * 40}} if annotated else {"object": {"type": "commit", "sha": source}}
        if endpoint.endswith("/git/tags/" + "b" * 40): return {"object": {"type": "commit", "sha": source}}
        if "/compare/" in endpoint: return {"status": compare_status}
        if "/contents/pyproject.toml?ref=" in endpoint:
            content = base64.b64encode(f"[project]\nname='oracle-builder'\nversion='{project_version}'\n".encode()).decode()
            return {"content": content}
        raise AssertionError(endpoint)
    monkeypatch.setattr(context, "gh_json", fake)
    monkeypatch.setattr(context, "_calls", calls, raising=False)


def test_prepare_manual_and_pr_are_read_only_without_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*_: object) -> dict: raise AssertionError("network should not be used")
    monkeypatch.setattr(context, "gh_json", forbidden)
    expected = {"source_sha": SHA, "publish": "false", "release_tag": "", "version": "", "release_id": ""}
    assert context.prepare("bad", "", "pull_request", "", "main", SHA) == expected
    assert context.prepare("bad", "", "workflow_dispatch", "refs/heads/main", "main", SHA) == expected


def test_prepare_release_requires_default_branch_or_matching_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    install_api(monkeypatch)
    with pytest.raises(ValueError, match="default branch"):
        context.prepare("icy/oracle-builder", "v0.4.0", "workflow_dispatch", "refs/heads/other", "main", SHA)
    with pytest.raises(ValueError, match="default branch"):
        context.prepare("icy/oracle-builder", "v0.4.0", "release", "refs/tags/v0.2.0", "main", SHA)
    assert context.prepare("icy/oracle-builder", "v0.4.0", "workflow_dispatch", "refs/heads/main", "main", SHA)["publish"] == "true"
    with pytest.raises(ValueError, match="moved"):
        context.prepare("icy/oracle-builder", "v0.4.0", "release", "refs/tags/v0.4.0", "main", "c" * 40)


@pytest.mark.parametrize("kwargs, message", [
    ({"draft": True}, "published release"), ({"published": None}, "published release"),
    ({"project_version": "9.9.9"}, "version differ"), ({"compare_status": "behind"}, "default branch"),
])
def test_published_source_rejects_invalid_release_state(monkeypatch: pytest.MonkeyPatch, kwargs: dict, message: str) -> None:
    install_api(monkeypatch, **kwargs)
    with pytest.raises(ValueError, match=message): context.published_source("icy/oracle-builder", "v0.4.0", "main")


def test_published_source_peels_annotated_tag_and_returns_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    install_api(monkeypatch, annotated=True)
    assert context.published_source("icy/oracle-builder", "v0.4.0", "main") == {"source_sha": SHA, "release_tag": "v0.4.0", "version": "0.4.0", "release_id": "42", "publish": "true"}
    with pytest.raises(ValueError, match="Choose"):
        context.published_source("bad/repo/extra", "v0.4.0", "main")
    with pytest.raises(ValueError, match="release tag"):
        context.published_source("icy/oracle-builder", "v0.2", "main")


def test_verify_cli_rejects_changed_release_identity(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    install_api(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["desktop_release_context.py", "verify", "--repository", "icy/oracle-builder", "--tag", "v0.4.0", "--branch", "main", "--source-sha", SHA, "--release-id", "41"])
    with pytest.raises(ValueError, match="identity changed"): context.main()
    assert capsys.readouterr().out == ""

