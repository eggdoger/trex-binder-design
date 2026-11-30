"""Write immutable, user-inspectable campaign input artifacts."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .models import ResolvedCampaign


INPUT_ARTIFACT_NAME = "campaign_input.yaml"
RESOLVED_ARTIFACT_NAME = "campaign_resolved.json"
TARGET_CONSTRAINT_ARTIFACT_NAME = "campaign_target_constraint.json"
TARGET_STRUCTURE_ARTIFACT_NAME = "campaign_target.pdb"


@dataclass(frozen=True)
class CampaignArtifacts:
    input_path: Path
    resolved_path: Path
    target_pdb_path: Path
    target_constraint_path: Path

    def references(self) -> dict[str, str]:
        """Report paths relative to the archive for portable provenance."""
        return {field: path.name for field, path in vars(self).items()}


def _atomic_write(path: Path, content: bytes, *, temporary_dir: Path | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=temporary_dir or path.parent
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _available(path: Path, content: bytes) -> bool:
    return not path.is_symlink() and (not path.exists() or (path.is_file() and path.read_bytes() == content))


def _read_regular_file(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"not a regular input file: {path}")
    return path.read_bytes()


def campaign_artifact_paths(root: Path) -> CampaignArtifacts:
    return CampaignArtifacts(
        root / INPUT_ARTIFACT_NAME, root / RESOLVED_ARTIFACT_NAME,
        root / TARGET_STRUCTURE_ARTIFACT_NAME, root / TARGET_CONSTRAINT_ARTIFACT_NAME,
    )


def write_campaign_artifacts(
    campaign: ResolvedCampaign, *, session_id: str, temporary_dir: Path | None = None,
) -> CampaignArtifacts:
    """Persist exact input and resolved input without overwriting prior runs."""

    root = campaign.config.run.archive_root
    resolved_content = (
        json.dumps(campaign.as_dict(), indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    paths = tuple(vars(campaign_artifact_paths(root)).values())
    contents = (
        campaign.source_content, resolved_content,
        _read_regular_file(campaign.target.pdb_path), _read_regular_file(campaign.target.config_path),
    )
    if temporary_dir is not None:
        compare_initializing_campaign_inputs(campaign)
    elif not all(_available(path, content) for path, content in zip(paths, contents, strict=True)):
        paths = tuple(path.with_name(f"{path.stem}_{session_id}{path.suffix}") for path in paths)
        if not all(_available(path, content) for path, content in zip(paths, contents, strict=True)):
            raise RuntimeError(f"campaign session artifacts already exist with different contents: {session_id}")
    created = []
    try:
        for path, content in zip(paths, contents, strict=True):
            if not path.exists():
                _atomic_write(path, content, temporary_dir=temporary_dir)
                created.append(path)
    except OSError:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return CampaignArtifacts(*paths)


def _archive_input_path(root: Path, value: object, *, legacy: bool) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("missing archive input path")
    recorded_path = Path(value)
    if recorded_path.name in {"", ".", ".."} or (not legacy and recorded_path.name != value):
        raise ValueError(f"invalid archive input path: {value}")
    return root / recorded_path.name


def _resume_contract(resolved: dict) -> dict:
    """Select execution settings while allowing a new Codex session and skill path."""
    return {
        "schema_version": resolved["schema_version"],
        "campaign_name": resolved["campaign"]["name"],
        "decision_provider": resolved["llm"]["base_url"],
        "target": {key: resolved["target"][key] for key in ("name", "target_id", "registered")},
        "run": resolved["run"],
        "policy": resolved["policy"],
        "memory": resolved["memory"],
        "backends": resolved["backends"],
    }


def compare_initializing_campaign_inputs(campaign: ResolvedCampaign) -> None:
    """Check every first-run snapshot that has already been published."""
    paths = campaign_artifact_paths(campaign.config.run.archive_root)
    for path, original, label in (
        (paths.input_path, campaign.source_content, "campaign configuration"),
        (paths.target_pdb_path, campaign.target.pdb_path, "target structure"),
        (paths.target_constraint_path, campaign.target.config_path, "target constraint"),
    ):
        if path.exists() or path.is_symlink():
            expected = original if isinstance(original, bytes) else _read_regular_file(original)
            if _read_regular_file(path) != expected:
                raise ValueError(f"interrupted first launch records a different {label}")
    if paths.resolved_path.exists() or paths.resolved_path.is_symlink():
        saved = json.loads(_read_regular_file(paths.resolved_path))
        if _resume_contract(saved) != _resume_contract(campaign.as_dict()):
            raise ValueError("interrupted first launch records different resolved campaign settings")


def compare_campaign_inputs(campaign: ResolvedCampaign, inputs: dict, *, legacy: bool) -> None:
    """Check archived config and concrete target inputs before continuing a campaign."""
    root = campaign.config.run.archive_root
    archived_input = _archive_input_path(root, inputs.get("input_path"), legacy=legacy)
    archived_resolved = _archive_input_path(root, inputs.get("resolved_path"), legacy=legacy)
    if _read_regular_file(archived_input) != campaign.source_content:
        raise ValueError("archive records a different campaign configuration")
    resolved = json.loads(_read_regular_file(archived_resolved))
    if _resume_contract(resolved) != _resume_contract(campaign.as_dict()):
        raise ValueError("archive records different resolved campaign settings")

    if legacy:
        target = resolved["target"]
        old_pdb = Path(target["pdb_path"])
        old_constraint = Path(target["config_path"])
        if not old_pdb.is_absolute() or not old_constraint.is_absolute():
            raise ValueError("legacy archive does not record absolute original target paths")
    else:
        old_pdb = _archive_input_path(root, inputs.get("target_pdb_path"), legacy=False)
        old_constraint = _archive_input_path(root, inputs.get("target_constraint_path"), legacy=False)
    if (_read_regular_file(old_pdb) != _read_regular_file(campaign.target.pdb_path)
            or _read_regular_file(old_constraint) != _read_regular_file(campaign.target.config_path)):
        raise ValueError("archive records a different target structure or constraint")
