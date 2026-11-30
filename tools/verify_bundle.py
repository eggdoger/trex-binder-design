#!/usr/bin/env python3
"""Check the release ZIP against the published skill files with standard Python."""

import json
from pathlib import Path, PurePosixPath
import re
import stat
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / ".agents/skills/trex-binder-design"
MANIFEST = "assets/runtime-manifest.json"
REQUIRED_FILES = {
    "SKILL.md",
    "requirements.txt",
    "scripts/doctor.py",
    "scripts/trex_skill.py",
    "scripts/binder_runtime/controller.py",
    "scripts/trex_codex/bundle.py",
}


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def source_file(name):
    require(isinstance(name, str) and name, "Invalid manifest path")
    relative = PurePosixPath(name)
    require(
        not relative.is_absolute()
        and relative.parts
        and name == relative.as_posix()
        and ".." not in relative.parts
        and "\\" not in name
        and ":" not in name,
        f"Invalid manifest path: {name}",
    )
    source = SKILL
    for part in relative.parts:
        source = source / part
        require(not source.is_symlink(), f"Symbolic link in published files: {name}")
    require(source.is_file(), f"Missing regular file: {name}")
    return source


def main():
    require(SKILL.is_dir() and not SKILL.is_symlink(), "Invalid published skill directory")
    manifest = json.loads(source_file(MANIFEST).read_text(encoding="utf-8"))
    require(isinstance(manifest, dict) and manifest.get("schema_version") == "binder.runtime-bundle.v2",
            "Unsupported manifest schema")
    version = manifest.get("skill_version")
    require(isinstance(version, str) and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version),
            "Invalid release version")
    files = manifest.get("files")
    require(isinstance(files, list), "Manifest requires a list of files")
    expected = {name: source_file(name) for name in files}
    require(MANIFEST not in expected and len(expected) == len(files), "Duplicate manifest paths")
    require(REQUIRED_FILES <= expected.keys(), "Manifest omits required entrypoints")
    expected[MANIFEST] = source_file(MANIFEST)

    package = ROOT / "dist" / f"trex-binder-design-v{version}.zip"
    prefix = "trex-binder-design/"
    with zipfile.ZipFile(package) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "Duplicate ZIP entries")
        require(set(names) == {prefix + name for name in expected}, "Unexpected ZIP contents")
        for name, source in expected.items():
            entry = archive.getinfo(prefix + name)
            require(stat.S_ISREG(entry.external_attr >> 16), f"ZIP entry is not a regular file: {name}")
            require(archive.read(entry) == source.read_bytes(), f"ZIP differs from published source: {name}")

    print(json.dumps({
        "ok": True,
        "version": version,
        "managed_files": len(files),
        "delivered_files": len(expected),
        "gpu_environment_checked": False,
    }, indent=2))


if __name__ == "__main__":
    main()
