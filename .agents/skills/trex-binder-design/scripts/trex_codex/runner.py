"""Run the skill's embedded deterministic workflow with decisions authored in Codex.

This adapter never creates a network model client. Its bounded synchronous
mailbox services existing workers on the controller thread while a decision
is pending. A scheduler allocation still enforces hard resource deadlines.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import fcntl
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import tempfile
import sys
from typing import Any, Sequence
import uuid

from .bundle import LEGACY_BUNDLE_SCHEMA, inspect_bundle_files
from .mailbox import (
    DEFAULT_DECISION_TIMEOUT_SECONDS, MAX_DECISION_TIMEOUT_SECONDS, MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES, PROTOCOL_VERSION, Mailbox, _BINDINGS, _read_json, validate_decision_timeout,
)

BUNDLE_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = BUNDLE_ROOT / "assets" / "runtime-manifest.json"
RESUME_CONTRACT = "binder.codex-campaign-resume.v1"
PROVENANCE_SCHEMA = "binder.codex-provenance.v2"
LEGACY_PROVENANCE_SCHEMA = "binder.codex-provenance.v1"
_INITIALIZATION_DIRECTORY = ".codex-initializing"
_MODEL_ENV = ("TREX_MODEL_DIGEST", "TREX_QWEN_MODEL_PATH", "TREX_MODEL_MANIFEST",
              "TREX_CROSS_CAMPAIGN_MEMORY", "TREX_REPO_ROOT")


def _bundle_info() -> dict[str, Any]:
    """Check the execution bundle and the source of the loaded runtime."""
    import binder_runtime
    expected_package = BUNDLE_ROOT / "scripts" / "binder_runtime"
    origin = binder_runtime.__file__
    if origin is None or Path(origin).resolve().parent != expected_package.resolve():
        raise ValueError("another binder_runtime package was imported; use this skill's entrypoint")
    return {**inspect_bundle_files(BUNDLE_ROOT, MANIFEST), "resume_contract": RESUME_CONTRACT}


def _workers(value: Sequence[str] | str) -> list[str]:
    workers = value.split(",") if isinstance(value, str) else list(value)
    workers = [str(item).strip() for item in workers]
    if (not workers or any(not item or any(c in item for c in ",\r\n") for item in workers)
            or len(set(workers)) != len(workers)):
        raise ValueError("worker_gpus must contain unique non-empty allocation GPU identifiers")
    return workers


def _model_label(model: str | None) -> str:
    if model is None:
        return "codex-external:unknown"
    model = model.strip()
    if not model or any(char in model for char in "\r\n"):
        raise ValueError("model label must be a non-empty single line")
    return model if model.startswith("codex-external:") else "codex-external:" + model


def init_campaign(out: str | Path, *, target: str,
                  archive_root: str, worker_gpus: Sequence[str] | str,
                  hours: float = 1.0, name: str | None = None,
                  asset_root: str | None = None, target_constraint: str | None = None,
                  target_pdb: str | None = None, families: Sequence[str] | str | None = None,
                  seed: int = 0, model: str | None = None) -> Path:
    """Create a normal campaign contract with every listed GPU used as a worker."""
    from binder_runtime.campaign.template import campaign_template
    import yaml
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError("hours must be finite and positive")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    workers = _workers(worker_gpus)
    def absolute(value):
        return str(Path(value).expanduser().resolve()) if value is not None else None
    if not isinstance(target, str) or not target.strip():
        raise ValueError("target must be a non-empty name")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("name must be non-empty")
    payload = campaign_template(name=name or target, target=target,
        archive_root=absolute(archive_root), asset_root=absolute(asset_root),
        target_constraint=absolute(target_constraint), target_pdb=absolute(target_pdb),
        max_wall_hours=hours, total_gpus=len(workers))
    payload["run"].update(worker_gpus=workers, seed=seed)
    if families is not None:
        selected = families.split(",") if isinstance(families, str) else list(families)
        if not selected or any(not isinstance(item, str) or not item.strip() for item in selected):
            raise ValueError("families must contain at least one backend family")
        from binder_runtime.campaign.config import _effective_families
        selected = [item.strip() for item in selected]
        if len(selected) != len(set(selected)):
            raise ValueError("families must not contain duplicates")
        _effective_families(tuple(selected))
        payload["run"]["enabled_families"] = selected
    payload["llm"] = {"base_url": "codex://mailbox", "model": _model_label(model)}
    rendered = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    path = Path(out).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(rendered)
    return path


@contextmanager
def _environment(values: dict[str, str]):
    keys = set(values) | set(_MODEL_ENV)
    previous = {key: os.environ.get(key) for key in keys}
    try:
        for key in _MODEL_ENV:
            os.environ.pop(key, None)
        os.environ.update(values)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def _mailbox_lease(root: str | Path):
    path = Path(root).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path / ".codex-run.lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"mailbox already has an active controller: {path}") from exc
        yield path
    finally:
        os.close(descriptor)


def _campaign(config: str | Path, model=None):
    from binder_runtime.campaign.config import load_campaign
    with _environment({}):
        campaign = load_campaign(config)
    current_model = campaign.config.llm.model
    effective_model = model if model is not None else (
        current_model if current_model.startswith("codex-external:") else None)
    effective = replace(campaign.config,
        llm=replace(campaign.config.llm, base_url="codex://mailbox", model=_model_label(effective_model)),
        backends=replace(campaign.config.backends, **{key: None for key in
            ("qwen_model_path", "qwen_model_manifest") if hasattr(campaign.config.backends, key)}))
    return replace(campaign, config=effective), BUNDLE_ROOT


def _initialization_temporary_files(directory: Path, artifacts: set[str]) -> list[Path]:
    """Recognize only files that first-launch writers can leave unpublished."""
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("invalid first-launch staging directory")
    allowed_prefixes = (".mailbox-", *(f".{name}." for name in sorted(artifacts)))
    files = list(directory.iterdir())
    for path in files:
        temporary = path.name.startswith(allowed_prefixes) and path.name.endswith(".tmp")
        unpublished = re.fullmatch(r"codex_provenance_[0-9a-f]{32}\.json", path.name)
        if path.is_symlink() or not path.is_file() or not (temporary or unpublished):
            raise ValueError(f"unexpected file in first-launch staging directory: {path.name}")
    return files


def _can_resume_initialization(archive: Path, campaign, entries: set[str]) -> bool:
    from binder_runtime.campaign.artifacts import (
        campaign_artifact_paths, compare_initializing_campaign_inputs,
    )

    lock = archive / ".campaign_run.lock"
    if lock.is_symlink() or not lock.is_file() or ".controller.lock" in entries:
        return False
    artifacts = set(campaign_artifact_paths(archive).references().values())
    staging = archive / _INITIALIZATION_DIRECTORY
    mailbox = archive / "codex_mailbox"
    allowed = artifacts | {lock.name, mailbox.name}
    if staging.name in entries:
        if entries - (allowed | {staging.name}):
            return False
        _initialization_temporary_files(staging, artifacts)
    elif not artifacts.issubset(entries) or entries - allowed:
        return False
    # An older launcher may have made the default mailbox before its
    # first provenance. Any request or other data rules out initialization.
    if mailbox.name in entries and (
        mailbox.is_symlink() or not mailbox.is_dir() or any(
            path.name != ".codex-run.lock" or path.is_symlink() or not path.is_file()
            for path in mailbox.iterdir()
        )
    ):
        return False
    compare_initializing_campaign_inputs(campaign)
    return True


def _archive_initialization_needed(archive: Path, campaign) -> bool:
    """Validate archive ownership and inputs before initializing or resuming."""
    from binder_runtime.campaign.artifacts import compare_campaign_inputs

    if not archive.exists():
        return True
    if not archive.is_dir():
        raise ValueError("archive path exists and is not a directory")
    entries = {path.name for path in archive.iterdir()}
    if not entries - {".campaign_run.lock"}:
        lock = archive / ".campaign_run.lock"
        if lock.is_symlink() or (lock.exists() and not lock.is_file()):
            raise ValueError("invalid campaign launcher lock")
        return True
    modern = []
    legacy = []
    for path in sorted(archive.glob("codex_provenance_*.json")):
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            if (isinstance(record, dict)
                    and record.get("provider") == "external Codex conversation"
                    and isinstance(record.get("session_id"), str) and record["session_id"]
                    and path.name == f"codex_provenance_{record['session_id']}.json"
                    and isinstance(record.get("model_label"), str)
                    and record["model_label"].startswith("codex-external:")
                    and isinstance(record.get("runtime_bundle"), dict)
                    and isinstance(record.get("inputs"), dict)):
                schema = record.get("schema_version")
                if schema == PROVENANCE_SCHEMA:
                    if record["runtime_bundle"].get("resume_contract") != RESUME_CONTRACT:
                        raise RuntimeError(
                            "archive uses an incompatible execution contract; an explicitly reviewed migration is needed"
                        )
                    modern.append(record["inputs"])
                elif schema == LEGACY_PROVENANCE_SCHEMA and (
                    record["runtime_bundle"].get("schema_version") == LEGACY_BUNDLE_SCHEMA
                ):
                    legacy.append(record["inputs"])
        except (OSError, ValueError, RecursionError):
            continue
    records = modern or legacy
    if not records:
        if _can_resume_initialization(archive, campaign, entries):
            return True
        raise ValueError(
            "nonempty archive has no valid external-Codex standalone provenance; use a fresh archive "
            "or an explicitly reviewed migration. Automatic migration of pending work from another runtime is unsupported"
        )
    try:
        for inputs in records:
            compare_campaign_inputs(campaign, inputs, legacy=not modern)
    except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError(
            f"cannot confirm archive input compatibility: {exc}; use the original inputs or an explicitly reviewed migration"
        ) from exc
    return False


def _archive_resume_error(archive: Path, campaign) -> str | None:
    try:
        _archive_initialization_needed(archive, campaign)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, RecursionError) as exc:
        return str(exc)
    return None


def _check(campaign, *, strict: bool) -> dict[str, Any]:
    from binder_runtime.campaign.preflight import preflight_campaign, PreflightReport
    from binder_runtime.validation import Check
    with _environment(campaign.environment()):
        original = preflight_campaign(campaign, require_backends=strict, require_model=False,
                                      verify_backend_installation=strict)
    checks = [item for item in original.checks if item.name != "LLM endpoint"]
    checks.append(Check("external Codex decisions", "ok", "file mailbox; no network model client"))
    checks.append(Check("fresh Codex decisions each tick", "fail" if campaign.config.policy.evidence_skip else "ok",
                        "policy.evidence_skip must be false" if campaign.config.policy.evidence_skip else "evidence_skip=false"))
    resume_error = _archive_resume_error(campaign.config.run.archive_root, campaign)
    checks.append(Check("external-Codex archive compatibility", "fail" if resume_error else "ok",
                        resume_error or "fresh archive, retryable first launch, or compatible embedded-runtime provenance"))
    try:
        bundle = _bundle_info()
        checks.append(Check("embedded runtime files", "ok", f"{bundle['file_count']} declared files; release={bundle['skill_version']}"))
    except (OSError, ValueError, RecursionError) as exc:
        checks.append(Check("embedded runtime files", "fail", str(exc)))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        allowed = {value.strip() for value in visible.split(",") if value.strip()}
        assigned = set(campaign.config.run.worker_gpus)
        valid = assigned.issubset(allowed) and allowed not in ({"-1"}, {"NoDevFiles"})
        checks.append(Check("allocation GPU mapping", "ok" if valid else "fail",
                            f"workers={sorted(assigned)} CUDA_VISIBLE_DEVICES={visible}"))
    report = PreflightReport(tuple(checks))
    return {"schema_version": "binder.codex-check.v1", "ok": report.ok,
            "resolved_campaign": campaign.as_dict(), "preflight": report.as_dict(),
            "decision_provider": "codex-external", "local_model_required": False,
            "synchronous_wait_limit_seconds": MAX_DECISION_TIMEOUT_SECONDS,
            "default_decision_timeout_seconds": DEFAULT_DECISION_TIMEOUT_SECONDS,
            "worker_supervision_during_wait": True,
            "hard_deadline": "enforce with scheduler allocation; controller drains existing workers"}


def check_campaign(config: str | Path, *, strict=False, model=None) -> dict[str, Any]:
    campaign, _ = _campaign(config, model=model)
    return _check(campaign, strict=strict)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    from .mailbox import _atomic_json
    _atomic_json(path, payload, limit=4 * 1024 * 1024)


def _write_outcome(path: Path, payload: dict[str, Any]) -> None:
    """Keep the original failure visible if durable outcome storage also fails."""
    try:
        _write_json(path, payload)
    except Exception as exc:
        try:
            print(f"trex-skill: outcome audit unavailable: {type(exc).__name__}: {exc}; "
                  f"controller exit={payload.get('exit_code')}, error={payload.get('controller_error')!r}",
                  file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass  # A full/broken scheduler log must not mask the original error.
        if payload.get("exit_code") in (None, 0):
            raise RuntimeError("controller finished but its outcome audit could not be saved") from exc


def _runtime_environment() -> dict[str, Any]:
    """Record this controller environment without importing scientific packages."""
    packages = {}
    errors = {}
    for name in ("biopython", "PyYAML", "numpy"):
        try:
            packages[name] = metadata.version(name)
        except (metadata.PackageNotFoundError, OSError, ValueError) as exc:
            packages[name] = None
            errors[name] = f"{type(exc).__name__}: {exc}"
    return {
        "python": {"version": sys.version, "executable": sys.executable,
                   "implementation": platform.python_implementation()},
        "platform": platform.platform(), "machine": platform.machine(),
        "packages": packages, "package_metadata_errors": errors,
    }


def _publish_active_session(path: Path, payload: dict[str, Any]) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=".codex-active-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _request_campaign_control(archive_root: str | Path, action: str) -> dict[str, Any]:
    """Publish an idempotent control signal bound to the held session lease."""
    if action not in {"stop", "drain"}:
        raise ValueError("unsupported campaign control action")
    archive = Path(archive_root).expanduser().resolve()
    active_path = archive / "codex_active_session.json"
    if not archive.is_dir() or not active_path.is_file() or active_path.is_symlink():
        raise ValueError("archive has no active Codex controller session")
    descriptor = os.open(archive / ".campaign_run.lock", os.O_RDWR | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise ValueError("archive has no active Codex controller session")
        from .mailbox import _atomic_json, _read_json
        active = _read_json(active_path, 16384)
        session_id = active.get("session_id")
        if (active.get("schema_version") != "binder.codex-active.v1"
                or not isinstance(session_id, str) or len(session_id) != 32
                or any(char not in "0123456789abcdef" for char in session_id)):
            raise ValueError("invalid active controller session metadata")
        lease_metadata = os.read(descriptor, 4096).decode("utf-8")
        if f"session_id={session_id}\n" not in lease_metadata:
            raise ValueError("archive has no matching active Codex controller session")
        path = archive / f"codex_{action}_{session_id}.json"
        schema = f"binder.codex-{action}.v1"
        request = {"schema_version": schema, "session_id": session_id,
                   "requested_at": datetime.now(timezone.utc).isoformat(),
                   "status": f"{action}_requested", "archive": str(archive),
                   "effect": ("stop new dispatch and drain running workers" if action == "stop" else
                              "stop generation and finish existing canonical evaluations")}
        try:
            _atomic_json(path, request, limit=16384)
        except ValueError:
            if not path.is_file():
                raise
            request = _read_json(path, 16384)
            if request.get("session_id") != session_id or request.get("schema_version") != schema:
                raise ValueError(f"existing {action} request is invalid")
        return request
    finally:
        os.close(descriptor)


def stop_campaign(archive_root: str | Path) -> dict[str, Any]:
    """Stop all new dispatch, then reap running workers."""
    return _request_campaign_control(archive_root, "stop")


def drain_campaign(archive_root: str | Path) -> dict[str, Any]:
    """Stop generation and continue canonical evaluations in the active session."""
    return _request_campaign_control(archive_root, "drain")


def run_campaign(config: str | Path, *, mailbox_root=None,
                 timeout_seconds=DEFAULT_DECISION_TIMEOUT_SECONDS,
                 model=None, maximum_iterations=None, evaluation_only=False) -> int:
    """Start embedded execution; return 75 for unavailable or invalid decisions."""
    timeout_seconds = validate_decision_timeout(timeout_seconds)
    campaign, _ = _campaign(config, model=model)
    checked = _check(campaign, strict=True)
    if not checked["preflight"]["ok"]:
        raise ValueError("campaign preflight failed: " + json.dumps(checked["preflight"]))
    import binder_runtime.controller as controller
    from binder_runtime.campaign.artifacts import campaign_artifact_paths, write_campaign_artifacts
    from binder_runtime.campaign.run_lock import campaign_run_lock
    from binder_runtime.campaign.runtime import ControllerLoopConfig
    from binder_runtime.validation import AF2_RUNTIME_IMPORT_CHECK, PROTEINMPNN_RUNTIME_IMPORT_CHECK
    runtime_import_checks = {
        item["name"]: item["detail"] for item in checked["preflight"].get("checks", ())
        if item["name"] in {AF2_RUNTIME_IMPORT_CHECK, PROTEINMPNN_RUNTIME_IMPORT_CHECK}
        and item["status"] == "ok"
    }
    loop = ControllerLoopConfig(maximum_iterations=maximum_iterations)
    archive = campaign.config.run.archive_root
    session_id = uuid.uuid4().hex
    with campaign_run_lock(archive), _environment(campaign.environment()), ExitStack() as resources:
        # Bind the held lease before publishing active metadata. A stale active
        # file left by SIGKILL cannot identify the next launch as its old session.
        with (archive / ".campaign_run.lock").open("a", encoding="utf-8") as lease:
            lease.write(f"session_id={session_id}\n")
        # Recheck under the archive lease before creating mailbox or artifacts.
        bundle = _bundle_info()
        initializing = _archive_initialization_needed(archive, campaign)
        (archive / "codex_active_session.json").unlink(missing_ok=True)
        requested_mailbox = Path(mailbox_root or archive / "codex_mailbox").expanduser().resolve()

        def open_mailbox() -> Mailbox:
            leased = resources.enter_context(_mailbox_lease(requested_mailbox))
            return Mailbox(leased, timeout_seconds=timeout_seconds, session_id=session_id,
                           stop_path=archive / f"codex_stop_{session_id}.json",
                           drain_path=archive / f"codex_drain_{session_id}.json",
                           mode_path=archive / "codex_execution_mode.json",
                           initial_evaluation_only=evaluation_only)

        temporary_dir = None
        if initializing:
            temporary_dir = archive / _INITIALIZATION_DIRECTORY
            temporary_dir.mkdir(mode=0o700, exist_ok=True)
            evaluation_only_at_start = bool(evaluation_only)
        else:
            mailbox = open_mailbox()
            evaluation_only_at_start = mailbox.evaluation_only_requested()
        artifacts = write_campaign_artifacts(campaign, session_id=session_id, temporary_dir=temporary_dir)
        provenance = {
            "schema_version": PROVENANCE_SCHEMA, "session_id": session_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "provider": "external Codex conversation", "model_label": campaign.config.llm.model,
            "token_usage": None,
            "publication_model_parity": False,
            "runtime_bundle": bundle,
            "runtime_environment": _runtime_environment(),
            "backend_verification": {
                "preflight": checked["preflight"],
                "resolved_paths": campaign.runtime_paths().as_dict(),
                "gpu_execution_tested": False,
            },
            "transport": {"runner_path": str(Path(__file__)),
                          "mailbox_path": str(Path(__file__).with_name("mailbox.py"))},
            "inputs": artifacts.references(),
            "worker_gpus": list(campaign.config.run.worker_gpus),
            "requested_execution_mode": "evaluation_only" if evaluation_only_at_start else "adaptive",
            "max_wall_hours": campaign.config.run.max_wall_hours,
            "mailbox_root": str(requested_mailbox.relative_to(archive)
                                if requested_mailbox.is_relative_to(archive) else requested_mailbox),
            "decision_timeout_seconds": timeout_seconds,
            "decision_wait_supervision": "same-thread worker supervision; no new dispatch; immutable prompt snapshot",
            "limitations": ["external Codex must service decisions before their deadline",
                            "wall limit stops new rounds; existing workers drain",
                            "scheduler must enforce hard allocation deadline"],
        }
        record_path = archive / f"codex_provenance_{session_id}.json"
        if temporary_dir is None:
            _write_json(record_path, provenance)
        else:
            # The first provenance is the point after which mailbox and
            # controller state may be created. Keep incomplete files private.
            staged_record = temporary_dir / record_path.name
            _write_json(staged_record, provenance)
            os.link(staged_record, record_path)
            for path in _initialization_temporary_files(
                temporary_dir, set(campaign_artifact_paths(archive).references().values()),
            ):
                path.unlink()
            temporary_dir.rmdir()
            mailbox = open_mailbox()
        print(json.dumps({"session_id": session_id, "mailbox": str(mailbox.root),
                          "model": campaign.config.llm.model}), flush=True)
        exit_code = None
        controller_error = None
        active_path = archive / "codex_active_session.json"
        _publish_active_session(active_path, {"schema_version": "binder.codex-active.v1",
                                            "session_id": session_id, "pid": os.getpid()})
        try:
            exit_code = int(controller.main(campaign.controller_argv(),
                runtime_paths=campaign.runtime_paths(), loop_config=loop,
                decision_provider=mailbox, backend_runtime_preflight=runtime_import_checks) or 0)
            return exit_code
        except BaseException as exc:
            controller_error = f"{type(exc).__name__}: {exc}"
            exit_code = (130 if isinstance(exc, KeyboardInterrupt) else
                         exc.code if isinstance(exc, SystemExit) and isinstance(exc.code, int) else 2)
            raise
        finally:
            active_path.unlink(missing_ok=True)
            records = []
            for request_file in sorted(mailbox.root.glob("*.request.json")):
                record = {"file": request_file.name}
                try:
                    if not request_file.is_file():
                        raise ValueError("request is not a regular file")
                    request = _read_json(request_file, MAX_REQUEST_BYTES)
                    if request.get("session_id") != session_id:
                        continue
                    request_id = request_file.name.removesuffix(".request.json")
                    if (request.get("request_id") != request_id
                            or request.get("role") not in ("planner", "supervisor")
                            or request.get("version") != PROTOCOL_VERSION):
                        raise ValueError("request is missing a valid ID, role, or protocol version")
                    record.update(request_id=request_id, response_file=None)
                    response_file = request_file.with_name(f"{request_id}.response.json")
                    if response_file.is_symlink() or response_file.exists():
                        if not response_file.is_file():
                            raise ValueError("response is not a regular file")
                        response = _read_json(response_file, MAX_RESPONSE_BYTES)
                        if (any(response.get(key) != request.get(key) for key in _BINDINGS)
                                or not isinstance(response.get("payload"), dict)):
                            raise ValueError("response does not match the request")
                        record["response_file"] = response_file.name
                except (OSError, ValueError, RecursionError) as exc:
                    # Transport corruption must not mask the controller's
                    # fail-closed exit or prevent an outcome audit being saved.
                    record.update(audit_error=f"{type(exc).__name__}: {exc}", session_verified=False)
                records.append(record)
            _write_outcome(archive / f"codex_outcome_{session_id}.json", {
                "schema_version": "binder.codex-outcome.v2", "session_id": session_id,
                "ended_at": datetime.now(timezone.utc).isoformat(),
                "exit_code": exit_code, "controller_error": controller_error,
                "stop_requested": mailbox.stop_path.is_file(),
                "drain_requested": mailbox.drain_path.is_file(),
                "execution_mode_file": str(mailbox.mode_path),
                "evaluation_only_requested_at_start": evaluation_only_at_start,
                "evaluation_only_state_file": str(archive / "evaluation_only_state.json"),
                "decisions": records})


__all__ = ["init_campaign", "check_campaign", "run_campaign", "stop_campaign", "drain_campaign"]
