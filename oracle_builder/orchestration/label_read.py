"""Bounded, runtime-free reads of sealed inference label catalogs."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from oracle_builder.inference.image_contract_v2 import normalize_label_catalog


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
MAX_LABEL_JSON_BYTES = 1 * 1024 * 1024


class LabelUnavailable(FileNotFoundError):
    pass


class LabelIntegrityError(ValueError):
    pass


def _verified_json(root: Path, inventory: dict[str, Any], relative: str) -> dict[str, Any] | None:
    path = root / relative
    if not path.is_file():
        return None
    if path.stat().st_size > MAX_LABEL_JSON_BYTES:
        raise LabelIntegrityError("label catalog exceeds the bounded read limit")
    expected = inventory.get(relative)
    if not expected or not _SHA256.fullmatch(str(expected.get("sha256", ""))):
        raise LabelIntegrityError("label catalog is absent from the sealed inventory")
    try:
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected["sha256"]:
            raise LabelIntegrityError("label catalog does not match the sealed inventory")
        decoded = json.loads(payload)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LabelIntegrityError("label catalog is corrupt") from exc
    if not isinstance(decoded, dict):
        raise LabelIntegrityError("label catalog must be an object")
    return decoded


def read_labels(root: Path, *, artifact_id: str, fingerprint: str, task: str) -> dict[str, Any]:
    """Return a verified label catalog without materializing or warming a model."""
    if str(task).strip().lower() not in {"classification", "embedding"}:
        raise LabelUnavailable("model task has no class label catalog")
    manifest_path = root / "artifact.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LabelIntegrityError("artifact manifest is corrupt") from exc
    if manifest.get("artifact_id") != artifact_id or manifest.get("fingerprint_sha256") != fingerprint:
        raise LabelIntegrityError("label artifact identity does not match the sealed catalog")
    inventory = {str(row.get("path")): row for row in manifest.get("inventory", []) if isinstance(row, dict)}
    model_manifest = _verified_json(root, inventory, "model/model_manifest.json")
    rows: Any = ((model_manifest or {}).get("outputs") or {}).get("labels")
    if not isinstance(rows, list) or not rows:
        config = _verified_json(root, inventory, "config/resolved.json")
        rows = (config or {}).get("neural_labels", ((config or {}).get("data") or {}).get("labels", []))
    if not isinstance(rows, list) or not rows:
        raise LabelUnavailable("sealed artifact has no class label catalog")
    try:
        labels = normalize_label_catalog(rows)
    except ValueError as exc:
        raise LabelIntegrityError(str(exc)) from exc
    return {
        "artifact_id": artifact_id,
        "artifact_fingerprint_sha256": fingerprint,
        "labels": labels,
    }
