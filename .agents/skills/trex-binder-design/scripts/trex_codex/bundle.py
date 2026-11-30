"""Inspect the standalone skill's declared files and entry points."""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath


LEGACY_BUNDLE_SCHEMA = "binder.runtime-bundle.v1"
BUNDLE_SCHEMA = "binder.runtime-bundle.v2"
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
REQUIRED_FILES = {
    "SKILL.md", "scripts/doctor.py", "scripts/trex_skill.py",
    "scripts/binder_runtime/__init__.py", "scripts/trex_codex/__init__.py",
    "scripts/binder_runtime/controller.py", "scripts/binder_runtime/live_tick.py",
    "scripts/binder_runtime/decisions.py", "scripts/trex_codex/runner.py",
    "scripts/trex_codex/mailbox.py",
}


def inspect_bundle_files(root: Path, manifest_path: Path | None = None) -> dict:
    """Validate readable regular files and reject stray execution modules."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"skill directory is not a regular directory: {root}")
    manifest_path = manifest_path or root / "assets/runtime-manifest.json"
    if (manifest_path.is_symlink() or manifest_path.parent.is_symlink()
            or not manifest_path.is_file() or manifest_path.stat().st_size > MAX_MANIFEST_BYTES):
        raise ValueError("missing or invalid bundle manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema = manifest.get("schema_version") if isinstance(manifest, dict) else None
    if schema not in (BUNDLE_SCHEMA, LEGACY_BUNDLE_SCHEMA):
        raise ValueError("unsupported bundle manifest")
    skill_version = manifest.get("skill_version")
    if schema == BUNDLE_SCHEMA and (not isinstance(skill_version, str) or not skill_version.strip()):
        raise ValueError("bundle manifest is missing its release version")
    entries = manifest.get("files")
    if schema == LEGACY_BUNDLE_SCHEMA and isinstance(entries, dict):
        entries = list(entries)
    if not isinstance(entries, list) or not entries:
        raise ValueError("bundle manifest has no file inventory")

    files = set()
    for name in entries:
        if not isinstance(name, str) or not name or "\\" in name or ":" in name:
            raise ValueError(f"invalid bundle manifest entry: {name!r}")
        relative = PurePosixPath(name)
        if (relative.is_absolute() or not relative.parts or relative.as_posix() != name
                or any(part in {"..", ".env"} for part in relative.parts) or name in files):
            raise ValueError(f"invalid or duplicate bundle manifest entry: {name!r}")
        files.add(name)
        path = root.joinpath(*relative.parts)
        if (any(root.joinpath(*parent.parts).is_symlink() for parent in (relative, *relative.parents))
                or not path.is_file() or not os.access(path, os.R_OK)):
            raise ValueError(f"bundled file is missing, unreadable, or a symlink: {name}")

    required = REQUIRED_FILES | ({"scripts/trex_codex/bundle.py"} if schema == BUNDLE_SCHEMA else set())
    if not required.issubset(files):
        raise ValueError(f"manifest omits required files: {', '.join(sorted(required - files))}")
    for path in (root / "scripts").rglob("*"):
        if path.is_symlink():
            raise ValueError(f"symlink in bundled execution files: {path.relative_to(root)}")
        if path.is_dir() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        relative = path.relative_to(root).as_posix()
        if not path.is_file() or relative not in files:
            raise ValueError(f"undeclared or invalid bundled execution file: {relative}")

    return {"root": str(root), "schema_version": schema, "file_count": len(files),
            "skill_version": skill_version, "upstream_commit": manifest.get("upstream_commit")}
