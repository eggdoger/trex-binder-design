"""Asset manifest checks and legacy archive schema identifiers.

New execution provenance is recorded by trex_codex.runner from the bundle.
No source checkout or local model server is inspected here.
"""


from __future__ import annotations

import os
from pathlib import Path
from typing import Any


PROVENANCE_SCHEMA = "v7.3.3_run_provenance_v2"


LEGACY_PROVENANCE_SCHEMAS = frozenset(
    {
        "v7.3.3_run_provenance_v1",
    }
)


SUPPORTED_PROVENANCE_SCHEMAS = LEGACY_PROVENANCE_SCHEMAS | {PROVENANCE_SCHEMA}


MODEL_MANIFEST_SCHEMA = "v7.3.3_model_manifest_v1"


def verify_model_manifest(
    model_path: Path,
    manifest: dict[str, Any],
) -> tuple[int, int]:
    """Check the declaration and the name, type, readability and size of each file."""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != MODEL_MANIFEST_SCHEMA:
        raise ValueError("unsupported model manifest schema")
    expected = manifest.get("files")
    if not isinstance(expected, list) or not expected:
        raise ValueError("model manifest is incomplete")
    seen: set[Path] = set()
    total_bytes = 0
    for row in expected:
        if (not isinstance(row, dict) or not isinstance(row.get("path"), str)
                or type(row.get("size")) is not int or row["size"] < 0):
            raise ValueError("model manifest row must contain a path and a nonnegative integer size")
        relative = Path(row["path"])
        if (not relative.parts or relative.is_absolute() or ".." in relative.parts
                or relative in seen):
            raise ValueError(f"unsafe or duplicate model path: {row['path']!r}")
        seen.add(relative)
        size = row["size"]
        total_bytes += size
        path = model_path / relative
        if not path.is_file():
            raise FileNotFoundError(f"model file missing or not a regular file: {path}")
        if path.stat().st_size != size:
            raise ValueError(f"model file size changed: {path}")
        with path.open("rb") as handle:
            if size and not handle.read(1):
                raise ValueError(f"cannot read nonempty model file: {path}")
    n_files = manifest.get("n_files")
    if n_files is not None and (type(n_files) is not int or n_files != len(seen)):
        raise ValueError("model manifest n_files does not match its file rows")
    declared_bytes = manifest.get("total_bytes")
    if declared_bytes is not None and (type(declared_bytes) is not int or declared_bytes != total_bytes):
        raise ValueError("model manifest total_bytes does not match its file rows")
    return len(seen), total_bytes


def model_digest_from_env() -> str | None:
    value = os.environ.get("TREX_MODEL_DIGEST", "").strip()
    return value or None

