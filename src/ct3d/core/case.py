"""Case directories and atomic publication of file-based pipeline stages."""

import os
import re
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Event
from typing import get_args
from uuid import uuid4

from pydantic import JsonValue, TypeAdapter, ValidationError

from .cache import hash_inputs, stage_cache_key
from .cancellation import check_cancelled
from .grid import Grid
from .manifest import (
    CASE_ID_PATTERN,
    MANIFEST_SCHEMA_VERSION,
    CaseManifest,
    GridMetadata,
    ManifestError,
    Stage,
    StageHistory,
    StageRun,
)

_STAGES = get_args(Stage)
_PARAMETERS = TypeAdapter(dict[str, JsonValue])


class CaseDirectory:
    """Open or initialize a case under `root`, using a random pseudonym by default.

    An invalid case ID raises ValueError. An existing invalid manifest raises
    ManifestError. Filesystem failures raise OSError.
    """

    def __init__(
        self, case_id: str | None = None, *, root: str | Path = "cases"
    ) -> None:
        if case_id is None:
            case_id = f"case_{uuid4().hex}"
        if (
            not re.fullmatch(CASE_ID_PATTERN, case_id)
            or PureWindowsPath(case_id).is_reserved()
        ):
            raise ValueError("expected a portable, pseudonymous case ID")

        self._case_id = case_id
        self._path = Path(root).resolve() / case_id
        self.path.mkdir(parents=True, exist_ok=True)
        with self._locked():
            try:
                manifest = self._load_manifest()
            except FileNotFoundError:
                manifest = None
            for name in (*_STAGES, "logs"):
                (self.path / name).mkdir(exist_ok=True)
            if manifest is None:
                self._save_manifest(
                    CaseManifest(
                        schema_version=MANIFEST_SCHEMA_VERSION,
                        case_id=case_id,
                        stages={},
                    )
                )
            else:
                for stage in _STAGES:
                    self._recover_publications(stage, manifest)

    @property
    def path(self) -> Path:
        """Return the absolute case directory."""
        return self._path

    def read_manifest(self) -> CaseManifest:
        """Load a fresh manifest snapshot, raising ManifestError for invalid data."""
        with self._locked():
            return self._load_manifest()

    def select_stage_run(self, stage: Stage, run_id: str) -> Path:
        """Select an existing complete run. Raise ValueError for an unknown run."""
        with self._locked():
            manifest = self._load_manifest()
            history = manifest.stages.get(stage)
            if history is None:
                raise ValueError(f"unknown run for stage {stage}")
            run = next((run for run in history.runs if run.run_id == run_id), None)
            if run is None:
                raise ValueError(f"unknown run for stage {stage}")
            directory = self.path / stage / run.run_id
            if not all((directory / output).is_file() for output in run.outputs):
                raise FileNotFoundError(f"incomplete run for stage {stage}")
            if history.current != run.run_id:
                history.current = run.run_id
                self._save_manifest(manifest)
            return directory

    def run_stage(
        self,
        stage: Stage,
        writer: Callable[[Path], Grid | None],
        *,
        version: str,
        inputs: Mapping[str, Path],
        parameters: dict[str, JsonValue],
        profile: str | None = None,
        force: bool = False,
        cancelled: Event | None = None,
        required_current: Mapping[Stage, str | None] | None = None,
    ) -> Path:
        """Return a published run directory, computing it on a cache miss.

        Input keys are logical names. Only the import stage accepts external
        files. The writer must close its outputs before returning and write
        only anonymized artifacts into the supplied temporary directory. It
        may return the primary output's Grid in LPS mm for the manifest.
        Set force to publish a new run for the same key. Invalid stage data
        raises ValueError, and writer and I/O errors propagate. Raises
        CancelledError if stopped before the publication decision under the lock.
        Required upstream selections must still match when choosing a result.
        """
        check_cancelled(cancelled)
        if stage not in _STAGES or not version:
            raise ValueError("expected a known stage and nonempty stage version")
        input_paths = {name: path.resolve() for name, path in inputs.items()}
        case_path = self.path.resolve()
        if stage != "00_input" and any(
            not path.is_relative_to(case_path) for path in input_paths.values()
        ):
            raise ValueError("stage inputs must be files inside the case")
        input_hashes = hash_inputs(input_paths, cancelled=cancelled)
        parameters = _PARAMETERS.validate_python(parameters, strict=True)
        key = stage_cache_key(stage, version, profile, parameters, input_hashes)
        if not force:
            with self._locked():
                manifest = self._load_manifest()
                self._recover_publications(stage, manifest)
                self._require_current(manifest, required_current)
                cached = self._find_cached(manifest, stage, key, cancelled)
                if cached is not None:
                    return cached

        stage_dir = self.path / stage
        with TemporaryDirectory(prefix=".pending-", dir=stage_dir) as temporary:
            workspace = Path(temporary)
            check_cancelled(cancelled)
            grid = writer(workspace)
            check_cancelled(cancelled)
            outputs = []
            for path in workspace.rglob("*"):
                check_cancelled(cancelled)
                if path.is_symlink() or path.resolve() != path:
                    raise ValueError("stage outputs must not contain links")
                if path.is_dir():
                    continue
                if not path.is_file() or path.stat().st_nlink != 1:
                    raise ValueError("stage outputs must be regular files")
                with path.open("rb+") as stream:
                    os.fsync(stream.fileno())
                outputs.append(path.relative_to(workspace).as_posix())
            if hash_inputs(input_paths, cancelled=cancelled) != input_hashes:
                raise ValueError("stage inputs changed during execution")

            run = StageRun(
                run_id=uuid4().hex,
                version=version,
                profile=profile,
                parameters=parameters,
                input_hashes=input_hashes,
                cache_key=key,
                outputs=sorted(outputs),
                geometry=GridMetadata.from_grid(grid) if grid is not None else None,
            )
            with self._locked():
                manifest = self._load_manifest()
                self._recover_publications(stage, manifest)
                self._require_current(manifest, required_current)
                if not force:
                    cached = self._find_cached(manifest, stage, key, cancelled)
                    if cached is not None:
                        return cached
                previous = manifest.stages.get(stage)
                manifest.stages[stage] = StageHistory(
                    current=run.run_id, runs=[*(previous.runs if previous else []), run]
                )
                destination = stage_dir / run.run_id
                if destination.exists():
                    raise FileExistsError("stage run ID already exists")
                check_cancelled(cancelled)
                marker = stage_dir / f".publishing-{run.run_id}"
                with marker.open("xb") as stream:
                    os.fsync(stream.fileno())
                try:
                    workspace.rename(destination)
                    self._save_manifest(manifest)
                except OSError:
                    self._recover_publications(stage, self._load_manifest())
                    raise
                with suppress(OSError):
                    marker.unlink()
                return destination

    @staticmethod
    def _require_current(
        manifest: CaseManifest, required: Mapping[Stage, str | None] | None
    ) -> None:
        for stage, expected in (required or {}).items():
            history = manifest.stages.get(stage)
            if (history.current if history is not None else None) != expected:
                raise ValueError(f"{stage} changed during processing; retry the stage")

    def _recover_publications(self, stage: Stage, manifest: CaseManifest) -> None:
        stage_dir = self.path / stage
        history = manifest.stages.get(stage)
        published = {run.run_id for run in history.runs} if history else set()
        for marker in stage_dir.glob(".publishing-*"):
            run_id = marker.name.removeprefix(".publishing-")
            if marker.is_symlink() or not marker.is_file():
                continue
            if re.fullmatch(r"[a-f0-9]{32}", run_id) is None:
                continue
            run = stage_dir / run_id
            if run_id not in published and run.exists():
                if not run.is_dir() or run.resolve() != run:
                    raise OSError("Invalid directory for interrupted stage publication")
                with TemporaryDirectory(prefix=".pending-", dir=stage_dir) as temporary:
                    run.rename(Path(temporary) / run_id)
            marker.unlink()

    def _find_cached(
        self, manifest: CaseManifest, stage: Stage, key: str, cancelled: Event | None
    ) -> Path | None:
        check_cancelled(cancelled)
        history = manifest.stages.get(stage)
        if history is None:
            return None
        for run in reversed(history.runs):
            if run.cache_key != key:
                continue
            directory = self.path / stage / run.run_id
            if all((directory / output).is_file() for output in run.outputs):
                check_cancelled(cancelled)
                if history.current != run.run_id:
                    history.current = run.run_id
                    self._save_manifest(manifest)
                return directory
        return None

    @contextmanager
    def _locked(self) -> Iterator[None]:
        # The OS releases this lock when the handle closes, even after a crash.
        with (self.path / ".manifest.lock").open("a+b") as lock:
            if sys.platform == "win32":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            yield

    def _load_manifest(self) -> CaseManifest:
        try:
            manifest = CaseManifest.model_validate_json(
                (self.path / "manifest.json").read_bytes()
            )
        except ValidationError:
            raise ManifestError("manifest.json is invalid or unsupported") from None
        if manifest.case_id != self._case_id:
            raise ManifestError("manifest.json case ID differs from its directory")
        return manifest

    def _save_manifest(self, manifest: CaseManifest) -> None:
        contents = manifest.model_dump_json(indent=2) + "\n"
        with NamedTemporaryFile(dir=self.path, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(contents.encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                temporary.replace(self.path / "manifest.json")
            finally:
                stream.close()
                temporary.unlink(missing_ok=True)
