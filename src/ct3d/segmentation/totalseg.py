"""TotalSegmentator adapter for anonymized case volumes."""

import json
import logging
import os
import re
import signal
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import CancelledError
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from typing import Literal, Protocol, TextIO
from uuid import uuid4

import numpy as np
import SimpleITK as sitk
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from ct3d.core.cache import hash_inputs
from ct3d.core.cancellation import check_cancelled
from ct3d.core.case import CaseDirectory
from ct3d.core.config import (
    PipelineConfig,
    SegmentationProfile,
    StructuresConfig,
    load_pipeline_config,
    load_structures_config,
)
from ct3d.core.grid import _ImageGetters
from ct3d.core.models import Grid, LabelMap, Volume

from .base import Provenance, SegmentationResult

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_WORKER = _PROJECT_ROOT / "segmentation" / "run_totalseg.py"
_CUDA_OUT_OF_MEMORY = 75  # Exit status reserved by the worker.


class SegmentationError(RuntimeError):
    """The segmentation request or its external process failed."""


class _RunReport(BaseModel):
    model_config = ConfigDict(strict=True)

    totalsegmentator_version: str
    device: Literal["gpu", "cpu"]
    classes: dict[str, str]
    weights_version: str
    peak_memory_bytes: int


class _HeaderReader(_ImageGetters, Protocol):
    def SetFileName(self, filename: str) -> None: ...

    def ReadImageInformation(self) -> None: ...


class TotalSegmentator:
    """Run the pinned backend in its own Python environment for one case."""

    name = "totalseg"
    version = "2.18.0"

    def __init__(
        self,
        case: CaseDirectory,
        *,
        config: PipelineConfig | None = None,
        ontology: StructuresConfig | None = None,
        profile: Literal["debug", "standard", "cpu"] | None = None,
        python: Path | None = None,
        weights_dir: Path | None = None,
        cancelled: Event | None = None,
        warning: Callable[[str], None] | None = None,
    ) -> None:
        self._case = case
        self._cancelled = cancelled
        self._warning = warning
        config = config if config is not None else load_pipeline_config()
        self._ontology = ontology if ontology is not None else load_structures_config()
        self._profile = profile if profile is not None else config.default_profile
        self._settings: SegmentationProfile = getattr(config.profiles, self._profile)
        environment = _PROJECT_ROOT / os.environ.get(
            "UV_PROJECT_ENVIRONMENT", ".venv-seg"
        )
        executable = "Scripts/python.exe" if os.name == "nt" else "bin/python"
        # Preserve the venv launcher on Linux, where python is usually a symlink.
        self._python = (
            python if python is not None else environment / executable
        ).absolute()
        cache = _PROJECT_ROOT / os.environ.get("TOTALSEG_HOME_DIR", ".totalseg-cache")
        default_weights = _PROJECT_ROOT / os.environ.get(
            "TOTALSEG_WEIGHTS_PATH", cache / "nnunet" / "results"
        )
        self._weights_dir = (
            weights_dir if weights_dir is not None else default_weights
        ).resolve()

    def segment(self, volume: sitk.Image, structures: list[str]) -> SegmentationResult:
        """Segment an anonymized 3D int16 CT in HU and return labels in LPS mm.

        Raises ValueError for invalid volume geometry or type and
        SegmentationError for invalid structures or a failed model run.
        Raises CancelledError on cancellation.
        """
        check_cancelled(self._cancelled)
        Volume(volume)
        mapping = self._mapping(structures)
        with TemporaryDirectory(prefix=".totalseg-", dir=self._case.path) as temporary:
            path = Path(temporary) / "volume.nii.gz"
            # SimpleITK's generated stubs omit the copy and metadata signatures.
            image = sitk.Image(volume)  # type: ignore[no-untyped-call]
            for key in image.GetMetaDataKeys():  # type: ignore[no-untyped-call]
                image.EraseMetaData(key)  # type: ignore[no-untyped-call]
            sitk.WriteImage(image, str(path))
            return self._segment_file(path, mapping, self._known_source_labels())

    def segment_case(self, structures: list[str], *, force: bool = False) -> Path:
        """Publish the current prepared CT's segmentation and provenance.

        Returns the directory of a cached or new run. Raises SegmentationError
        when the prepared CT is missing, the profile differs, or inference or
        mask serialization fails. Raises CancelledError on cancellation.
        """
        check_cancelled(self._cancelled)
        history = self._case.read_manifest().stages.get("00_preparation")
        if history is None:
            raise SegmentationError("Prepare the working CT before segmentation")
        prepared = next(run for run in history.runs if run.run_id == history.current)
        if prepared.profile != self._profile:
            raise SegmentationError(
                "Prepare the working CT with the segmentation profile"
            )
        source = self._case.path / "00_preparation" / prepared.run_id / "volume.nii.gz"
        mapping = self._mapping(structures)
        known_sources = self._known_source_labels()
        parameters: dict[str, JsonValue] = {
            "model_version": self.version,
            "settings": self._settings.model_dump(mode="json"),
            "structures": {
                source: [label, name] for source, (label, name) in mapping.items()
            },
            "known_model_structures": [*sorted(known_sources)],
        }

        def write_result(workspace: Path) -> Grid:
            result = self._segment_file(source, mapping, known_sources)
            check_cancelled(self._cancelled)
            grid = self._write_labels(result.labels, workspace / "auto_labels.nii.gz")
            (workspace / "labels.json").write_text(
                json.dumps({"schema_version": 1, "names": result.labels.names}),
                encoding="utf-8",
            )
            (workspace / "provenance.json").write_text(
                result.provenance.model_dump_json(indent=2), encoding="utf-8"
            )
            return grid

        return self._case.run_stage(
            "01_segmentation",
            write_result,
            version="4",
            inputs={"volume": source},
            parameters=parameters,
            profile=self._profile,
            force=force,
            cancelled=self._cancelled,
            required_current={"00_preparation": prepared.run_id},
        )

    @staticmethod
    def _write_labels(labels: LabelMap, path: Path) -> Grid:
        grid = labels.grid
        reader_factory: Callable[[], _HeaderReader] = sitk.ImageFileReader
        reader = reader_factory()
        try:
            sitk.WriteImage(labels.image, str(path))
            reader.SetFileName(str(path))
            # Check the persisted geometry without reading a second full mask.
            reader.ReadImageInformation()
            saved_grid = Grid.from_image(reader)
        except (RuntimeError, ValueError):
            raise SegmentationError(
                "Cannot write or read back auto_labels.nii.gz"
            ) from None
        if reader.GetPixelID() != sitk.sitkInt16 or not grid.is_close(
            saved_grid, position_atol_mm=1e-3, direction_atol=1e-5
        ):
            raise SegmentationError(
                "Saved auto_labels.nii.gz changed pixel type or grid"
            )
        return grid

    def _mapping(self, structures: list[str]) -> dict[str, tuple[int, str]]:
        if not structures:
            raise SegmentationError("Select at least one structure")
        mapping = {}
        for name in sorted(set(structures)):
            structure = self._ontology.structures.get(name)
            source = structure.sources.get(self.name) if structure is not None else None
            if (
                structure is None
                or source is None
                or not re.fullmatch(r"[a-z0-9_]+", source)
            ):
                raise SegmentationError(
                    "A requested structure has no valid TotalSegmentator mapping"
                )
            mapping[source] = (structure.label_id, name)
        return mapping

    def _known_source_labels(self) -> set[str]:
        return {
            structure.sources[self.name]
            for structure in self._ontology.structures.values()
            if self.name in structure.sources
        }

    def _segment_file(
        self,
        source: Path,
        mapping: dict[str, tuple[int, str]],
        known_sources: set[str],
    ) -> SegmentationResult:
        check_cancelled(self._cancelled)
        started = monotonic()
        log_path = self._case.path / "logs" / f"totalseg-{uuid4().hex}.log"
        logger = logging.Logger(__name__)
        with (
            log_path.open("a", encoding="utf-8") as log,
            TemporaryDirectory(prefix=".totalseg-", dir=self._case.path) as temporary,
        ):
            handler = logging.StreamHandler(log)
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s %(message)s")
            )
            logger.addHandler(handler)

            def warn(message: str) -> None:
                logger.warning("%s", message)
                if self._warning is not None:
                    self._warning(message)

            reader_factory: Callable[[], _HeaderReader] = sitk.ImageFileReader
            reader = reader_factory()
            reader.SetFileName(str(source))
            workspace = Path(temporary)
            device = "cpu" if self._settings.device == "cpu" else "gpu"
            try:
                reader.ReadImageInformation()
                input_hash = hash_inputs({"volume": source}, cancelled=self._cancelled)[
                    "volume"
                ]
                runner_args = [
                    str(self._python),
                    "-I",
                    str(_WORKER),
                    "--structures",
                    *mapping,
                    "-i",
                    str(source),
                    "-o",
                    "mask.nii.gz",
                    "--report",
                    "report.json",
                    "--ml",
                    "--task",
                    "total",
                ]
                if self._settings.fast:
                    runner_args.append("--fast")
                if self._settings.force_split:
                    runner_args.append("--force_split")
                if self._settings.roi_subset:
                    runner_args.extend(["--roi_subset", *mapping])
                while True:
                    with TemporaryDirectory(dir=workspace) as attempt:
                        output = Path(attempt)
                        status = self._run(runner_args, device, output, log, logger)
                        check_cancelled(self._cancelled)
                        if status != _CUDA_OUT_OF_MEMORY or device == "cpu":
                            report, labels, unknown, missing = self._read_result(
                                status, output, reader, mapping, known_sources
                            )
                            break
                    warn(
                        f"GPU ran out of memory (exit {status}). Retrying on CPU. "
                        "This may take longer."
                    )
                    device = "cpu"
                if device == "gpu" and report.device == "cpu":
                    warn("No usable GPU. CPU inference may take longer.")
                if unknown:
                    warn(f"Skipping unknown model label IDs: {unknown}")
                if missing:
                    summary = (
                        "Empty segmentation; no requested structures detected"
                        if len(missing) == len(mapping)
                        else "Requested structures absent from the segmentation"
                    )
                    warn(f"{summary}: {', '.join(missing)}")
                check_cancelled(self._cancelled)
                logger.info("Completed on %s", report.device)
            except CancelledError:
                logger.info("TotalSegmentator cancelled")
                raise
            except (OSError, RuntimeError, ValueError) as error:
                message = (
                    str(error)
                    if isinstance(error, SegmentationError)
                    else type(error).__name__
                )
                logger.error("TotalSegmentator failed: %s", message)
                raise SegmentationError(
                    f"{message}. See logs/{log_path.name}"
                ) from None

        return SegmentationResult(
            labels,
            Provenance(
                schema_version=1,
                model=self.name,
                model_version=report.totalsegmentator_version,
                weights_version=report.weights_version,
                parameters={
                    "structures": [name for _, name in mapping.values()],
                    "model_structures": list(mapping),
                    "unknown_model_label_ids": [*unknown],
                    "missing_structures": [*missing],
                    "task": "total",
                    "settings": self._settings.model_dump(mode="json"),
                    "device": report.device,
                },
                input_sha256=input_hash,
                profile=self._profile,
                duration_seconds=monotonic() - started,
                peak_memory_bytes=report.peak_memory_bytes,
            ),
        )

    def _run(
        self,
        arguments: list[str],
        device: str,
        workspace: Path,
        log: TextIO,
        logger: logging.Logger,
    ) -> int:
        check_cancelled(self._cancelled)
        env = os.environ.copy()
        env.update(
            TOTALSEG_HOME_DIR=str(workspace / "config"),
            TOTALSEG_WEIGHTS_PATH=str(self._weights_dir),
            TMP=str(workspace),
            TEMP=str(workspace),
            TMPDIR=str(workspace),
        )
        logger.info("Starting profile=%s device=%s", self._profile, device)
        creationflags = 0
        if sys.platform == "win32":
            creationflags = subprocess.CREATE_NO_WINDOW
        try:
            with subprocess.Popen(
                [*arguments, "--device", device],
                cwd=workspace,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=log,
                start_new_session=sys.platform != "win32",
                creationflags=creationflags,
            ) as process:
                try:
                    timeout = self._settings.timeout_seconds
                    if self._cancelled is None:
                        return process.wait(timeout=timeout)
                    deadline = monotonic() + timeout
                    while (remaining := deadline - monotonic()) > 0:
                        check_cancelled(self._cancelled)
                        try:
                            return process.wait(timeout=min(remaining, 0.2))
                        except subprocess.TimeoutExpired:
                            continue
                    raise subprocess.TimeoutExpired(process.args, timeout)
                except BaseException:
                    _stop_process_tree(process)
                    raise
        except subprocess.TimeoutExpired:
            timeout = self._settings.timeout_seconds
            raise SegmentationError(
                f"TotalSegmentator timed out after {timeout:g} s on {device}"
            ) from None
        except OSError as error:
            raise SegmentationError(
                f"Cannot launch TotalSegmentator (errno={error.errno})"
            ) from None

    def _read_result(
        self,
        status: int,
        workspace: Path,
        reader: _HeaderReader,
        mapping: dict[str, tuple[int, str]],
        known_sources: set[str],
    ) -> tuple[_RunReport, LabelMap, list[int], list[str]]:
        if status:
            raise SegmentationError(f"TotalSegmentator exited with code {status}")
        try:
            report = _RunReport.model_validate_json(
                (workspace / "report.json").read_bytes()
            )
            mask = sitk.ReadImage(str(workspace / "mask.nii.gz"))
            classes = {int(label): name for label, name in report.classes.items()}
        except (OSError, RuntimeError, ValidationError, ValueError):
            raise SegmentationError(
                "TotalSegmentator produced a missing or invalid mask or report"
            ) from None
        if (
            report.totalsegmentator_version != self.version
            or not report.weights_version
            or report.peak_memory_bytes <= 0
            or any(not 1 <= label <= 255 for label in classes)
            or set(mapping) - set(classes.values())
        ):
            raise SegmentationError(
                "TotalSegmentator returned incompatible provenance or classes"
            )
        mask_info: _ImageGetters = mask
        if mask_info.GetPixelID() != sitk.sitkUInt8 or not Grid.from_image(
            reader
        ).is_close(Grid.from_image(mask), position_atol_mm=1e-3, direction_atol=1e-5):
            raise SegmentationError(
                "TotalSegmentator returned an unexpected mask type or grid"
            )

        voxels = sitk.GetArrayViewFromImage(mask)
        lut = np.zeros(256, dtype=np.int16)
        present = {
            int(value) for plane in voxels for value in np.unique(plane) if value != 0
        }
        source_names = {classes.get(label) for label in present}
        missing = [
            name for source, (_, name) in mapping.items() if source not in source_names
        ]
        unknown = sorted(
            label for label in present if classes.get(label) not in known_sources
        )
        for label, name in classes.items():
            if name in mapping:
                lut[label] = mapping[name][0]
        result = sitk.GetImageFromArray(lut[voxels])
        # SimpleITK's generated stub does not type CopyInformation.
        result.CopyInformation(mask)  # type: ignore[no-untyped-call]
        return (
            report,
            LabelMap(result, {label: name for label, name in mapping.values()}),
            unknown,
            missing,
        )


def _stop_process_tree(process: subprocess.Popen[bytes]) -> None:
    if sys.platform == "win32":
        try:
            stopped = subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                capture_output=True,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            if process.poll() is None:
                process.kill()
            raise SegmentationError(
                "Cannot stop the TotalSegmentator process tree"
            ) from error
        if stopped.returncode and process.poll() is None:
            process.kill()
            raise SegmentationError("Cannot stop the TotalSegmentator process tree")
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()
