#!/usr/bin/env python3
"""Resolve published release sources without giving build jobs write permission."""
from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from pathlib import Path
from urllib.parse import quote

TAG = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*)?")
SHA = re.compile(r"[0-9a-f]{40}")


def gh_json(endpoint: str) -> dict:
    return json.loads(subprocess.check_output(["gh", "api", endpoint], text=True))


def published_source(repository: str, tag: str, branch: str) -> dict[str, str]:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository) or not TAG.fullmatch(tag):
        raise ValueError("Choose a vMAJOR.MINOR.PATCH release tag (optional prerelease suffix).")
    root = f"repos/{repository}"
    release = gh_json(f"{root}/releases/tags/{tag}")
    if release.get("tag_name") != tag or release.get("draft") is not False or not release.get("published_at"):
        raise ValueError("The target must be an existing published release.")
    obj = gh_json(f"{root}/git/ref/tags/{tag}")["object"]
    for _ in range(10):
        if obj["type"] != "tag":
            break
        obj = gh_json(f"{root}/git/tags/{obj['sha']}")["object"]
    source_sha = obj["sha"]
    if obj["type"] != "commit" or not SHA.fullmatch(source_sha):
        raise ValueError("Release tag must resolve to a commit.")
    comparison = gh_json(f"{root}/compare/{source_sha}...{quote(branch, safe='')}")
    if comparison["status"] not in {"ahead", "identical"}:
        raise ValueError("Release source must belong to the default branch history.")
    contents = gh_json(f"{root}/contents/pyproject.toml?ref={source_sha}")
    project = tomllib.loads(base64.b64decode(contents["content"]).decode())["project"]
    if project["name"] != "oracle-builder" or project["version"] != tag[1:]:
        raise ValueError("Release tag and Oracle Builder package version differ.")
    return {"source_sha": source_sha, "release_tag": tag, "version": tag[1:],
            "release_id": str(int(release["id"])), "publish": "true"}


def prepare(repository: str, tag: str, event: str, workflow_ref: str, branch: str, source_sha: str) -> dict[str, str]:
    if not SHA.fullmatch(source_sha):
        raise ValueError("Invalid workflow source commit.")
    if not tag:
        if event not in {"pull_request", "workflow_dispatch"}:
            raise ValueError("Release events require a tag.")
        return {"source_sha": source_sha, "publish": "false", "release_tag": "", "version": "", "release_id": ""}
    if not ((event == "workflow_dispatch" and workflow_ref == f"refs/heads/{branch}") or
            (event == "release" and workflow_ref == f"refs/tags/{tag}")):
        raise ValueError("Release bundles require a published release event or dispatch from the default branch.")
    result = published_source(repository, tag, branch)
    if event == "release" and result["source_sha"] != source_sha:
        raise ValueError("Release tag moved after the event was created.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "verify"])
    parser.add_argument("--repository", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--branch", required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--release-id")
    parser.add_argument("--event")
    parser.add_argument("--workflow-ref")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.repository, args.tag, args.event, args.workflow_ref, args.branch, args.source_sha)
        if args.output is None:
            raise ValueError("An output file is required.")
        with args.output.open("a", encoding="utf-8") as output:
            output.write("".join(f"{key}={value}\n" for key, value in result.items()))
    else:
        result = published_source(args.repository, args.tag, args.branch)
        if result["source_sha"] != args.source_sha or result["release_id"] != args.release_id:
            raise ValueError("Release source or identity changed while bundles were building.")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
