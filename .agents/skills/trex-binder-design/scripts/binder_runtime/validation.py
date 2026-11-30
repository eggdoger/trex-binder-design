"""Fail-closed installation and target validation for T-REX.

This module validates the *execution contract* without launching an LLM or a
GPU worker.  It is intentionally stricter than an import smoke: enabled
families must have the executables and assets that their dispatch paths use,
and registered targets must match both their JSON constraint and PDB content.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from Bio.PDB import PDBParser

from .capability_registry import default_registry
from .backends.complexa import inspect_complexa_target
from .provenance import verify_model_manifest
from .resource_paths import embedded_runtime_root, publication_data_path
from .targets import _load_json_object, validate_target_constraint

if TYPE_CHECKING:
    from .campaign.runtime.paths import RuntimePaths


REPO_ROOT = embedded_runtime_root()
TARGET_REGISTRY = publication_data_path(REPO_ROOT, "config/targets/registry.json")
PRODUCTION_STACK = publication_data_path(
    REPO_ROOT, "config/reproducibility/production_stack.json"
)
AF2_ASSET_MANIFEST = publication_data_path(
    REPO_ROOT, "config/reproducibility/af2_parameters_manifest.json"
)
PROTEINMPNN_ASSET_MANIFEST = publication_data_path(
    REPO_ROOT, "config/reproducibility/proteinmpnn_weights_manifest.json"
)
COMPLEXA_ENVIRONMENT = publication_data_path(
    REPO_ROOT, "config/reproducibility/complexa_environment.json"
)
DEFAULT_FAMILIES = (
    "bindcraft",
    "boltzgen",
    "complexa_beam",
    "complexa_best_of_n",
    "complexa_fk_steering",
    "complexa_mcts",
    "proteinmpnn_redesign",
    "structure_refilter",
)
INSTALLATION_VALIDATION_SCHEMA_VERSION = "binder_runtime.installation-validation.v1"
AF2_RUNTIME_IMPORT_CHECK = "AF2 runtime imports"
PROTEINMPNN_RUNTIME_IMPORT_CHECK = "ProteinMPNN runtime imports"

# BindCraft's ColabDesign animation calls Matplotlib's HTML5 writer. Preserve
# its effective rcParams (including configured executable/arguments), while
# using only a headless 16x16 two-frame CPU fixture and no backend/model imports.
_BINDCRAFT_ANIMATION_PROBE = """
import json, sys, tempfile
tempfile.tempdir = sys.argv[1]
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.animation import ArtistAnimation
from matplotlib.patches import Rectangle
figure = plt.figure(figsize=(0.25, 0.25), dpi=64)
axes = figure.add_axes([0, 0, 1, 1])
axes.set_axis_off()
frames = []
for color in ('black', 'white'):
    artist = axes.add_patch(Rectangle((0, 0), 1, 1, facecolor=color, animated=True))
    frames.append([artist])
try:
    video = ArtistAnimation(figure, frames, interval=1000).to_html5_video()
    if 'data:video/mp4;base64,' not in video:
        raise RuntimeError('HTML5 animation did not contain an encoded MP4')
    print(json.dumps({'writer': matplotlib.rcParams['animation.writer'],
                     'ffmpeg_path': matplotlib.rcParams['animation.ffmpeg_path'],
                     'html_bytes': len(video)}))
finally:
    plt.close(figure)
"""


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str
    required: bool = True

    @property
    def passed(self) -> bool:
        return self.status == "ok" or not self.required


def _env_path(name: str, default: Path | None = None) -> Path | None:
    raw = os.environ.get(name, "").strip()
    if raw:
        return Path(raw).expanduser()
    return default


def _family_set(value: str | Iterable[str]) -> set[str]:
    items = value.split(",") if isinstance(value, str) else value
    return {str(item).strip() for item in items if str(item).strip()}


def _which(explicit: str | None, fallback: str) -> str | None:
    if explicit:
        path = Path(explicit).expanduser()
        return str(path) if path.is_file() and os.access(path, os.X_OK) else None
    return shutil.which(fallback)


def probe_backend_runtime_imports(
    paths: RuntimePaths,
    *,
    require_af2: bool,
    require_proteinmpnn: bool,
    timeout_s: float = 90.0,
) -> list[Check]:
    """Exercise enabled backend imports in their actual interpreters with GPUs hidden."""
    from .backends.process_management import isolated_subprocess_environment

    probes: dict[Path, dict[str, tuple[str, ...]]] = {}
    if require_af2:
        probes.setdefault(paths.af2_python or paths.complexa_python, {})[
            AF2_RUNTIME_IMPORT_CHECK
        ] = ("jax", "colabdesign")
    if require_proteinmpnn:
        probes.setdefault(paths.proteinmpnn_python or paths.complexa_python, {})[
            PROTEINMPNN_RUNTIME_IMPORT_CHECK
        ] = ("torch",)

    checks = []
    for python, backends in probes.items():
        modules = [module for names in backends.values() for module in names]
        probe = (
            "import importlib,sys;"
            f"mods={modules!r};"
            "[importlib.import_module(m) for m in mods];"
            "print('executable='+sys.executable);"
            "print('prefix='+sys.prefix);"
            "print('modules='+','.join(mods))"
        )
        status = "fail"
        if not python.is_file() or not os.access(python, os.X_OK):
            detail = f"backend Python is not executable: {python}"
        else:
            try:
                environment = isolated_subprocess_environment(python.parent.parent)
                environment["PYTHONPATH"] = (
                    f"{paths.repo_root}:{paths.community_models_root}:" + environment.get("PYTHONPATH", "")
                )
                environment["CUDA_VISIBLE_DEVICES"] = ""
                environment["PYTHONDONTWRITEBYTECODE"] = "1"
                completed = subprocess.run(
                    [str(python), "-c", probe], env=environment, stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    errors="replace", timeout=max(1.0, float(timeout_s)), check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                detail = f"backend import check failed for {python}: {type(exc).__name__}: {exc}"
            else:
                output = (completed.stdout or "").strip()
                lines = output.splitlines()
                module_report = "modules=" + ",".join(modules)
                confirmed = any(
                    executable.startswith("executable=") and executable != "executable="
                    and prefix.startswith("prefix=") and prefix != "prefix=" and imported == module_report
                    for executable, prefix, imported in zip(lines, lines[1:], lines[2:])
                )
                if completed.returncode:
                    detail = f"backend import check exited {completed.returncode} for {python}: {output[-4000:]}"
                elif not confirmed:
                    detail = f"backend import check returned no valid import result for {python}: {output[-4000:]}"
                else:
                    status = "ok"
                    detail = f"configured Python={python}\n{output[-4000:]}"
        checks.extend(
            Check(name, status, f"{', '.join(names)}: {detail}")
            for name, names in backends.items()
        )
    return checks


def _bindcraft_animation_check(
    repo: Path, environment_root: Path, *, required: bool, timeout_s: float = 30
) -> Check:
    """Exercise the H264 encoder used by BindCraft's HTML5 trajectory animation."""
    name = "BindCraft animation encoding"
    settings_path = (
        repo / "settings_advanced" / "default_4stage_multimer_mpnn_hardtarget.json"
    )
    failure = "fail" if required else "warn"
    try:
        settings = json.loads(settings_path.read_text())
        if not isinstance(settings, dict) or not isinstance(
            settings.get("save_design_animations"), bool
        ):
            raise ValueError("save_design_animations must be a boolean")
    except (OSError, UnicodeError, ValueError) as exc:
        return Check(
            name, failure,
            f"cannot read animation setting {settings_path}: {exc}", required,
        )
    # This setting is inherited unchanged by prepare_bindcraft_launch: it is
    # deliberately absent from ADVANCED_OVERRIDE_KEYS.
    if not settings["save_design_animations"]:
        return Check(
            name, "ok", f"disabled in {settings_path}; no encoder required", required,
        )

    from .backends.process_management import isolated_subprocess_environment

    try:
        environment = isolated_subprocess_environment(environment_root)
        # An installation check must not acquire a CUDA context for encoding.
        environment["CUDA_VISIBLE_DEVICES"] = ""
        executable = environment_root / "bin" / "python"
        # The outer directory also contains Matplotlib's nested video tempdir,
        # so timeout cleanup works even when its Python finally cannot run.
        with tempfile.TemporaryDirectory(prefix="trex-bindcraft-video-") as temporary:
            with (Path(temporary) / "stdout").open("w+b") as stdout, (
                Path(temporary) / "stderr"
            ).open("w+b") as stderr:
                with subprocess.Popen(
                    [str(executable), "-c", _BINDCRAFT_ANIMATION_PROBE, temporary],
                    env=environment, stdout=stdout, stderr=stderr,
                    start_new_session=True,
                ) as process:
                    try:
                        process.wait(timeout=timeout_s)
                    except subprocess.TimeoutExpired:
                        # start_new_session guarantees this group cannot be the
                        # controller's. Kill both Python and a stalled encoder.
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=5)
                        raise
                stdout.seek(0)
                observed = stdout.read(65536).decode(errors="replace").strip()
                stderr.seek(0, os.SEEK_END)
                stderr.seek(max(0, stderr.tell() - 2000))
                diagnostic = stderr.read().decode(errors="replace").strip()
            if process.returncode:
                return Check(
                    name, failure,
                    f"{executable}: HTML5 H264 encode exited {process.returncode}; {diagnostic}",
                    required,
                )
            report = json.loads(observed)
            if not isinstance(report, dict) or not report.get("html_bytes"):
                raise ValueError("animation probe produced no encoded HTML5 video")
    except subprocess.TimeoutExpired:
        return Check(
            name, failure, f"H264 encoding timed out after {timeout_s}s", required,
        )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return Check(name, failure, f"H264 encoding failed: {exc}", required)
    return Check(
        name, "ok",
        f"{executable}: encoded two HTML5 H264 frames; writer={report.get('writer')} "
        f"ffmpeg_path={report.get('ffmpeg_path')} html_bytes={report['html_bytes']}",
        required,
    )


def _git_head(path: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _git_file(path: Path, ref: str) -> bytes:
    result = subprocess.run(
        ["git", "show", ref], cwd=path, capture_output=True, timeout=15,
    )
    if result.returncode:
        raise ValueError(f"tracked file unavailable: {ref}")
    return result.stdout


def _expected_complexa_project(path: Path) -> bytes:
    profile = _load_json_object(COMPLEXA_ENVIRONMENT, label="Complexa installation profile")
    corrections = profile.get("metadata_corrections")
    if not isinstance(corrections, dict) or not corrections:
        raise ValueError("installation profile lacks dependency metadata corrections")
    project = _git_file(path, "HEAD:pyproject.toml")
    for name, correction in corrections.items():
        if not isinstance(correction, dict) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"invalid dependency metadata correction: {name}")
        versions = (correction.get("declared"), correction.get("installation"))
        if (any(not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9.+_-]+", version)
                for version in versions) or versions[0] == versions[1]):
            raise ValueError(f"invalid dependency metadata correction: {name}")
        before, after = (f'"{name}=={version}"'.encode() for version in versions)
        if project.count(before) != 1:
            raise ValueError(f"expected one declared dependency entry for {name}")
        project = project.replace(before, after, 1)
    return project


def _bindcraft_patch_checks(path: Path, patch_name: str | None) -> list[Check]:
    try:
        if not isinstance(patch_name, str) or not patch_name:
            raise ValueError("missing declared executable-mode patch")
        patch_path = publication_data_path(REPO_ROOT, patch_name)
        if not patch_path.is_file():
            raise ValueError("missing declared executable-mode patch")
        expected = patch_path.read_bytes().strip()
        if not expected:
            raise ValueError("empty executable-mode patch")
    except (OSError, ValueError) as exc:
        return [Check("bindcraft patch artifact", "fail", str(exc))]
    checks = [Check("bindcraft patch artifact", "ok", str(patch_path))]
    try:
        diff = subprocess.run(
            ["git", "-c", "core.filemode=true", "diff", "--binary", "--no-ext-diff",
             "--no-textconv", "--no-renames", "--ignore-submodules=none", "HEAD", "--"],
            cwd=path, capture_output=True, timeout=60,
        )
        if diff.returncode or diff.stdout.strip() != expected:
            raise ValueError("tracked changes differ from the bundled executable-mode patch")
        for relative in ("functions/DAlphaBall.gcc", "functions/dssp"):
            executable = path / relative
            if not executable.is_file() or not os.access(executable, os.X_OK):
                raise ValueError(f"missing executable helper: {executable}")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        checks.append(Check("bindcraft tracked patch", "fail", str(exc)))
    else:
        checks.append(Check("bindcraft tracked patch", "ok", "bundled executable-mode changes are present"))
    return checks


def _tracked_source_check(path: Path, component: str) -> Check:
    """Allow only Complexa's recorded dependency metadata installation patch."""
    name = f"{component} tracked source"
    if component != "proteina_complexa":
        try:
            unchanged = subprocess.run(
                ["git", "diff", "--quiet", "HEAD", "--"], cwd=path,
                capture_output=True, timeout=15,
            ).returncode == 0
        except (OSError, subprocess.SubprocessError):
            unchanged = False
        return Check(name, "ok" if unchanged else "fail",
                     "unchanged" if unchanged else "changed or unavailable")

    try:
        # Inspect both final working-tree contents and the index. Force mode
        # checks even in repositories configured with core.filemode=false.
        changes = []
        for cached in (False, True):
            result = subprocess.run(
                ["git", "-c", "core.filemode=true", "diff", "--raw", "-z",
                 "--no-ext-diff", "--no-textconv", "--no-renames",
                 "--ignore-submodules=none", *(["--cached"] if cached else []),
                 "HEAD", "--"], cwd=path, capture_output=True, timeout=15,
            )
            if result.returncode != 0:
                raise ValueError("tracked diff unavailable")
            changes.append(result.stdout)
        if not any(changes):
            return Check(name, "ok", "unchanged")
        for changed in changes:
            if not changed:
                continue
            header, *entries = changed.rstrip(b"\0").split(b"\0")
            old_mode, new_mode, _, _, status = header.split()
            if (entries != [b"pyproject.toml"]
                    or (old_mode, new_mode, status) != (b":100644", b"100644", b"M")):
                raise ValueError("tracked changes extend beyond dependency metadata contents")
        expected = _expected_complexa_project(path)
        project = path / "pyproject.toml"
        if project.is_symlink() or not project.is_file() or project.read_bytes() != expected:
            raise ValueError("pyproject.toml differs from the recorded installation patch")
        if changes[1] and _git_file(path, ":pyproject.toml") != expected:
            raise ValueError("staged pyproject.toml differs from the recorded installation patch")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return Check(name, "fail", f"changed or unavailable: {exc}")
    return Check(name, "ok", "only recorded dependency metadata patch")


def _actual_source_tree_check(label: str, source_dir: Path, entrypoint: str) -> Check:
    """Inspect the source directory selected by dispatch, including split checkouts."""
    try:
        start = source_dir / entrypoint
        if not start.is_file():
            raise ValueError(f"missing source entrypoint: {start}")
        if not ast.parse(start.read_bytes(), filename=str(start)).body:
            raise ValueError(f"empty source entrypoint: {start}")
        root = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], cwd=source_dir, capture_output=True,
            text=True, timeout=15,
        )
        if root.returncode:
            raise ValueError("external backend source must have verifiable Git metadata")
        git_root = Path(root.stdout.strip()).resolve()
        relative = source_dir.resolve().relative_to(git_root).as_posix()
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", Path(relative, entrypoint).as_posix()],
            cwd=git_root, capture_output=True, timeout=15,
        )
        if tracked.returncode:
            raise ValueError(f"untracked source entrypoint: {start}")
        for index in ([], ["--cached"]):
            diff = subprocess.run(
                ["git", "diff", "--quiet", *index, "HEAD", "--", relative],
                cwd=git_root, capture_output=True, timeout=15,
            )
            if diff.returncode:
                raise ValueError(f"tracked source changes or unavailable: {source_dir}")
        untracked = subprocess.run(
            ["git", "ls-files", "-z", "--others", "--exclude-standard", "--", relative],
            cwd=git_root, capture_output=True, text=True, timeout=15,
        )
        untracked_code = [
            name for name in untracked.stdout.split("\0")
            if Path(name).suffix in {".py", ".so", ".pyd"}
        ]
        if untracked.returncode or untracked_code:
            raise ValueError(f"source inventory unavailable or has untracked code: {untracked_code}")
    except (OSError, subprocess.SubprocessError, ValueError, SyntaxError) as exc:
        return Check(f"{label} source tree", "fail", str(exc))
    return Check(f"{label} source tree", "ok", f"readable entrypoint and clean tracked source: {start}")


def _target_checks(
    target: str,
    *,
    target_config: Path | None,
    target_pdb: Path | None,
    asset_root: Path | None,
) -> tuple[list[Check], Path | None, Path | None, str | None]:
    checks: list[Check] = []
    if TARGET_REGISTRY.is_file():
        registry = json.loads(TARGET_REGISTRY.read_text())
        entry = registry.get("targets", {}).get(target)
    else:
        registry = {}
        entry = None
    if entry is None and target_config is None:
        detail = (
            f"unknown target without --target-config: {target}"
            if TARGET_REGISTRY.is_file()
            else "bundled target registry is unavailable; pass --target-config and --target-pdb"
        )
        return [Check("target registry", "fail", detail)], None, None, None

    if entry is None:
        assert target_config is not None
        config = target_config
        pdb = target_pdb
        expected_id = None
        checks.append(
            Check(
                "target registry",
                "warn",
                "custom target; using the supplied constraint and structure",
                required=False,
            )
        )
    else:
        config = target_config or publication_data_path(
            REPO_ROOT, Path("config/targets") / entry["config"]
        )
        if target_pdb is not None:
            pdb = target_pdb
        elif asset_root is not None:
            direct = asset_root / entry["pdb"]
            nested = asset_root / "targets" / entry["pdb"]
            pdb = direct if direct.is_file() or not nested.is_file() else nested
        else:
            pdb = None
        expected_id = str(entry["target_id"])
    checks.append(
        Check("target config", "ok" if config.is_file() else "fail", str(config))
    )
    if not config.is_file():
        return checks, config, pdb, expected_id

    try:
        payload = _load_json_object(config, label="target constraint")
        validate_target_constraint(payload)
    except ValueError as exc:
        checks.append(Check("target constraint schema", "fail", str(exc)))
        return checks, config, pdb, expected_id
    actual_id = str(payload.get("target_id", ""))
    if expected_id is None:
        expected_id = actual_id or None
    checks.append(
        Check(
            "target id",
            "ok" if actual_id == expected_id else "fail",
            f"expected={expected_id} observed={actual_id or '<missing>'}",
        )
    )
    chains = [str(chain) for chain in payload.get("chain_ids", [])]
    checks.append(
        Check(
            "target chains",
            "ok" if chains and len(chains) == len(set(chains)) else "fail",
            ",".join(chains) if chains else "chain_ids is empty",
        )
    )
    if pdb is None:
        checks.append(
            Check(
                "target PDB",
                "warn",
                "not configured; set TREX_TARGET_ASSET_ROOT or pass --target-pdb",
                required=False,
            )
        )
        return checks, config, pdb, expected_id
    checks.append(Check("target PDB", "ok" if pdb.is_file() else "fail", str(pdb)))
    if not pdb.is_file():
        return checks, config, pdb, expected_id

    try:
        structure = PDBParser(QUIET=True).get_structure(target, str(pdb))
        model = next(structure.get_models())
        residues_by_chain = {
            chain.id: {
                (int(residue.id[1]), str(residue.id[2]).strip())
                for residue in chain.get_residues()
                if residue.id[0] == " "
            }
            for chain in model
        }
    except Exception as exc:
        checks.append(Check("PDB parse", "fail", f"{type(exc).__name__}: {exc}"))
        return checks, config, pdb, expected_id

    missing_chains = [chain for chain in chains if not residues_by_chain.get(chain)]
    checks.append(
        Check(
            "configured chains in PDB",
            "fail" if missing_chains else "ok",
            f"missing={missing_chains}" if missing_chains else ",".join(chains),
        )
    )

    bad_hotspots: list[str] = []
    for hotspot in payload.get("hotspots", []):
        text = str(hotspot)
        match = re.fullmatch(r"(.)(-?\d+)([A-Za-z]?)", text)
        if match is None:
            bad_hotspots.append(text)
            continue
        chain, residue_no, insertion = (
            match.group(1),
            int(match.group(2)),
            match.group(3),
        )
        if (residue_no, insertion) not in residues_by_chain.get(chain, set()):
            bad_hotspots.append(text)
    checks.append(
        Check(
            "hotspots in PDB",
            "fail" if bad_hotspots else "ok",
            f"missing_or_invalid={bad_hotspots}"
            if bad_hotspots
            else ",".join(payload.get("hotspots", [])),
        )
    )

    return checks, config, pdb, expected_id


def validate_install(
    *,
    target: str,
    enabled_families: str | Iterable[str] = DEFAULT_FAMILIES,
    target_config: Path | None = None,
    target_pdb: Path | None = None,
    asset_root: Path | None = None,
    require_backends: bool = False,
    require_model: bool = False,
    verify_backend_installation: bool = False,
) -> list[Check]:
    """Return all preflight checks; callers decide how to render failures."""
    families = _family_set(enabled_families)
    checks, resolved_target_config, resolved_target_pdb, resolved_target_id = _target_checks(
        target,
        target_config=target_config,
        target_pdb=target_pdb,
        asset_root=asset_root,
    )

    try:
        registry = default_registry()
    except Exception as exc:  # noqa: BLE001 - malformed operator plugin.
        checks.append(
            Check(
                "backend extension registry",
                "fail",
                f"{type(exc).__name__}: {exc}",
            )
        )
        registry = None
    if registry is not None:
        unknown = sorted(family for family in families if registry.get(family) is None)
        unavailable = sorted(
            family
            for family in families
            if (cap := registry.get(family)) is not None
            and cap.availability != "available"
        )
        checks.append(
            Check(
                "enabled family registry",
                "fail" if unknown or unavailable else "ok",
                f"unknown={unknown} unavailable={unavailable}"
                if unknown or unavailable
                else ",".join(sorted(families)) or "none",
            )
        )
        diagnostic = sorted(
            family
            for family in families
            if (cap := registry.get(family)) is not None and cap.outputs_diagnostic_only
        )
        if diagnostic and "structure_refilter" not in families:
            # Match the controller's fail-safe auto-enable behavior, and make
            # the resulting AF2 dependency visible during preflight.
            families.add("structure_refilter")
            checks.append(
                Check(
                    "canonical score-conversion route",
                    "warn",
                    f"auto-required for diagnostic families: {','.join(diagnostic)}",
                    required=False,
                )
            )
        for family in sorted(families):
            cap = registry.get(family)
            if cap is None or cap.preflight is None:
                continue
            try:
                ok, detail = cap.preflight()
            except Exception as exc:  # noqa: BLE001 - operator hook boundary.
                ok, detail = False, f"{type(exc).__name__}: {exc}"
            checks.append(
                Check(
                    f"{family} adapter preflight",
                    "ok" if ok else ("fail" if require_backends else "warn"),
                    detail,
                    required=require_backends,
                )
            )

    foldseek = _which(os.environ.get("TREX_FOLDSEEK_BIN"), "foldseek")
    checks.append(
        Check(
            "Foldseek executable",
            "ok" if foldseek else ("fail" if require_backends else "warn"),
            foldseek or "not found; set TREX_FOLDSEEK_BIN or PATH",
            required=require_backends,
        )
    )
    mmseqs = _which(os.environ.get("TREX_MMSEQS_BIN"), "mmseqs")
    checks.append(
        Check(
            "MMseqs2 executable",
            "ok" if mmseqs else ("fail" if require_backends else "warn"),
            mmseqs or "not found; set TREX_MMSEQS_BIN or PATH",
            required=require_backends,
        )
    )
    if verify_backend_installation:
        for label, executable in (
            ("Foldseek version", foldseek),
            ("MMseqs2 version", mmseqs),
        ):
            if not executable:
                continue
            try:
                observed = subprocess.run(
                    [executable, "version"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                detail = observed.stdout.strip() or observed.stderr.strip()
                if observed.returncode:
                    raise ValueError(f"version command exited {observed.returncode}: {detail}")
                ok = bool(detail)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                ok, detail = False, str(exc)
            checks.append(
                Check(
                    label,
                    "ok" if ok else "fail",
                    detail or "version command returned no output",
                )
            )

    need_complexa = any(family.startswith("complexa_") for family in families)
    need_af2 = bool({"structure_refilter", "proteinmpnn_redesign"} & families)
    need_bindcraft = "bindcraft" in families
    need_boltzgen = "boltzgen" in families
    # Imported lazily to keep config -> validation -> runtime free of a cycle.
    from .campaign.runtime.paths import RuntimePaths
    runtime_paths = RuntimePaths.from_environment()
    complexa = runtime_paths.complexa_repo
    complexa_python = runtime_paths.complexa_python
    bindcraft = runtime_paths.bindcraft_repo
    bindcraft_env = runtime_paths.bindcraft_env
    boltzgen = runtime_paths.boltzgen_repo
    boltzgen_bin = runtime_paths.boltzgen_binary
    af2_python = runtime_paths.af2_python or complexa_python
    mpnn_python = runtime_paths.proteinmpnn_python or complexa_python

    def path_check(
        name: str, path: Path | None, required: bool, kind: str = "exists"
    ) -> None:
        if kind == "file":
            ok = bool(path and path.is_file() and os.access(path, os.R_OK))
        elif kind == "directory":
            ok = bool(path and path.is_dir())
        elif kind == "exec":
            ok = bool(path and path.is_file() and os.access(path, os.X_OK))
        else:
            ok = bool(path and path.exists())
        checks.append(
            Check(
                name,
                "ok" if ok else ("fail" if required and require_backends else "warn"),
                str(path) if path else "not configured",
                required=required and require_backends,
            )
        )

    path_check("Proteina-Complexa checkout", complexa, need_complexa, "directory")
    path_check(
        "Proteina-Complexa env.sh",
        complexa / "env.sh" if complexa else None,
        need_complexa,
        "file",
    )
    path_check(
        "Complexa Python", complexa_python, need_complexa, "exec"
    )
    path_check(
        "Complexa checkpoint",
        complexa / "ckpts" / "complexa.ckpt" if complexa else None,
        need_complexa,
        "file",
    )
    path_check(
        "Complexa AE checkpoint",
        complexa / "ckpts" / "complexa_ae.ckpt" if complexa else None,
        need_complexa,
        "file",
    )
    if need_complexa:
        target_inputs_ready = (
            complexa and (complexa / "configs/targets/targets_dict.yaml").is_file()
            and resolved_target_config and resolved_target_config.is_file()
            and resolved_target_pdb and resolved_target_pdb.is_file()
        )
        if target_inputs_ready:
            try:
                payload = _load_json_object(resolved_target_config, label="target constraint")
                detail = inspect_complexa_target(
                    repo=complexa, target_id=resolved_target_id or str(payload["target_id"]),
                    target_pdb=resolved_target_pdb,
                    chain_ids=tuple(payload.get("chain_ids", [])),
                    hotspots=tuple(payload.get("hotspots", [])),
                )
                checks.append(Check("Complexa target binding", "ok", json.dumps(detail, sort_keys=True)))
            except (OSError, ValueError, KeyError) as exc:
                checks.append(Check("Complexa target binding", "fail", str(exc)))
        else:
            checks.append(Check(
                "Complexa target binding", "fail" if require_backends else "warn",
                "requires backend targets_dict.yaml and readable campaign target PDB/constraint",
                required=require_backends,
            ))
    path_check("AF2 Python", af2_python, need_af2, "exec")
    path_check("ColabDesign source", runtime_paths.community_models_root / "colabdesign" / "__init__.py", need_af2, "file")
    path_check("ProteinMPNN Python", mpnn_python, "proteinmpnn_redesign" in families, "exec")
    path_check("ProteinMPNN entrypoint", runtime_paths.proteinmpnn_dir / "protein_mpnn_run.py", "proteinmpnn_redesign" in families, "file")
    af2_root = runtime_paths.af2_data_dir
    path_check("AF2 parameters", af2_root, need_af2, "directory")
    for model_index in range(1, 6):
        path_check(
            f"AF2 multimer-v3 model {model_index}",
            af2_root / f"params_model_{model_index}_multimer_v3.npz"
            if af2_root
            else None,
            need_af2,
            "file",
        )
    mpnn_root = runtime_paths.proteinmpnn_weights_dir
    for model_name in ("v_48_002", "v_48_010", "v_48_020", "v_48_030"):
        path_check(
            f"ProteinMPNN weight {model_name}",
            mpnn_root / f"{model_name}.pt" if mpnn_root else None,
            "proteinmpnn_redesign" in families,
            "file",
        )

    def manifest_check(name: str, root: Path | None, manifest_path: Path) -> None:
        path_check(f"{name} manifest", manifest_path, True, "file")
        if not root or not root.is_dir() or not manifest_path.is_file():
            return
        try:
            file_count, total_bytes = verify_model_manifest(
                root, _load_json_object(manifest_path, label=f"{name} manifest"),
            )
        except (OSError, ValueError) as exc:
            checks.append(
                Check(
                    f"{name} verification",
                    "fail" if require_backends else "warn",
                    str(exc),
                    required=require_backends,
                )
            )
        else:
            checks.append(
                Check(
                    f"{name} verification",
                    "ok",
                    f"{file_count} readable files match declared sizes ({total_bytes} bytes)",
                    required=require_backends,
                )
            )

    if need_af2:
        manifest_check("AF2 parameters", af2_root, AF2_ASSET_MANIFEST)
    if "proteinmpnn_redesign" in families:
        manifest_check("ProteinMPNN weights", mpnn_root, PROTEINMPNN_ASSET_MANIFEST)

    path_check(
        "BindCraft checkout",
        bindcraft / "bindcraft.py" if bindcraft else None,
        need_bindcraft,
        "file",
    )
    path_check(
        "BindCraft Python",
        bindcraft_env / "bin" / "python" if bindcraft_env else None,
        need_bindcraft,
        "exec",
    )
    if need_bindcraft:
        checks.append(_bindcraft_animation_check(
            bindcraft, bindcraft_env, required=require_backends,
        ))
    path_check("BoltzGen checkout", boltzgen, need_boltzgen, "directory")
    path_check("BoltzGen executable", boltzgen_bin, need_boltzgen, "exec")

    if require_model:
        checks.append(Check("decision provider", "fail", "Local model serving is unsupported; use the external Codex mailbox provider."))

    if verify_backend_installation:
        checks.extend(probe_backend_runtime_imports(
            runtime_paths, require_af2=need_af2,
            require_proteinmpnn="proteinmpnn_redesign" in families,
        ))
        if not PRODUCTION_STACK.is_file():
            checks.append(
                Check(
                    "production stack manifest",
                    "fail",
                    f"not found: {PRODUCTION_STACK}",
                )
            )
            return checks
        stack = json.loads(PRODUCTION_STACK.read_text())
        paths = {
            "proteina_complexa": (complexa, need_complexa),
            "bindcraft": (bindcraft, need_bindcraft),
            "boltzgen": (boltzgen, need_boltzgen),
        }
        for label, source_dir, entrypoint, enabled in (
            ("ColabDesign", runtime_paths.community_models_root / "colabdesign", "__init__.py", need_af2),
            ("ProteinMPNN", runtime_paths.proteinmpnn_dir, "protein_mpnn_run.py", "proteinmpnn_redesign" in families),
        ):
            if enabled:
                checks.append(_actual_source_tree_check(label, source_dir, entrypoint))
        for name, (path, enabled) in paths.items():
            if not enabled:
                continue
            if not path or not path.is_dir():
                checks.append(Check(f"{name} source checkout", "fail",
                                    f"backend source directory unavailable: {path}"))
                continue
            identity = _git_head(path)
            checks.append(Check(f"{name} checkout identity", "ok" if identity else "warn",
                                identity or "Git commit label unavailable", required=False))
            if name == "bindcraft":
                component = stack.get("components", {}).get(name, {})
                checks.extend(_bindcraft_patch_checks(path, component.get("patch")))
            else:
                checks.append(_tracked_source_check(path, name))
    return checks


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", required=True, help="registered key or custom target label"
    )
    parser.add_argument("--target-config", type=Path)
    parser.add_argument("--target-pdb", type=Path)
    parser.add_argument(
        "--asset-root", type=Path, default=_env_path("TREX_TARGET_ASSET_ROOT")
    )
    parser.add_argument(
        "--enabled-families",
        default=os.environ.get("TREX_ENABLED_FAMILIES", ",".join(DEFAULT_FAMILIES)),
    )
    parser.add_argument("--require-backends", action="store_true")
    parser.add_argument("--verify-backend-installation", action="store_true")
    parser.add_argument("--verify-backend-revisions", action="store_true",
                        dest="verify_backend_installation", help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    checks = validate_install(
        target=args.target,
        enabled_families=args.enabled_families,
        target_config=args.target_config,
        target_pdb=args.target_pdb,
        asset_root=args.asset_root,
        require_backends=args.require_backends,
        verify_backend_installation=args.verify_backend_installation,
    )
    failed = [check for check in checks if check.required and check.status == "fail"]
    if args.as_json:
        print(
            json.dumps(
                {
                    "ok": not failed,
                    "schema_version": INSTALLATION_VALIDATION_SCHEMA_VERSION,
                    "failure_count": len(failed),
                    "checks": [asdict(check) for check in checks],
                },
                indent=2,
            )
        )
    else:
        width = max(len(check.name) for check in checks)
        for check in checks:
            print(f"{check.status.upper():4}  {check.name:<{width}}  {check.detail}")
        print(
            "\nPreflight passed."
            if not failed
            else f"\nPreflight failed: {len(failed)} required check(s).",
            file=sys.stdout if not failed else sys.stderr,
        )
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
