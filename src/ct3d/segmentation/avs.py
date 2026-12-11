"""Local binary vessel models. Each phase has a separate checkpoint."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from typing import Literal

import numpy as np
import SimpleITK as sitk

from ct3d.core.cache import hash_inputs
from ct3d.core.cancellation import check_cancelled
from ct3d.core.case import CaseDirectory
from ct3d.core.config import SegmentationProfile, StructuresConfig
from ct3d.core.models import Grid, LabelMap, Volume

from .base import Provenance, SegmentationResult
from .totalseg import SegmentationError, _stop_process_tree

_WORKER = Path(__file__).resolve().parents[3] / "segmentation/run_avs.py"
_MODELS = {"arterial": ("art", "Arteries"), "venous": ("vein", "Veins")}


class AVS:
    """Run an isolated nnU-Net predictor on one native contrast phase."""

    name = "avs"
    version = "1.0.0"

    def __init__(
        self,
        case: CaseDirectory,
        phase: str,
        ontology: StructuresConfig,
        settings: SegmentationProfile,
        profile: str,
        cancelled: Event,
        variant: Literal["std", "skel"] = "std",
    ) -> None:
        if phase not in _MODELS or variant not in ("std", "skel"):
            raise SegmentationError("Unsupported AVS phase or model")
        self.case, self.phase, self.variant = case, phase, variant
        self.settings, self.profile, self.cancelled = settings, profile, cancelled
        folder, self.source_label = _MODELS[phase]
        home = Path.home() / ".ct3d-avs"
        self.python = (
            home
            / "avs-env"
            / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        )
        self.model = home / "avs" / folder / variant
        matches = [
            (n, s.label_id)
            for n, s in ontology.structures.items()
            if s.sources.get(self.name) == self.source_label
        ]
        if len(matches) != 1:
            raise SegmentationError("Missing AVS class mapping")
        self.structure, self.label = matches[0]

    def _hashes(self) -> dict[str, str]:
        paths = {
            name: self.model / name
            for name in ("plans.json", "dataset.json", "fold_0/checkpoint_final.pth")
        }
        if not self.python.is_file() or not all(p.is_file() for p in paths.values()):
            raise SegmentationError("AVS environment or weights unavailable")
        return hash_inputs(paths, cancelled=self.cancelled)

    def segment(self, volume: sitk.Image, structures: list[str]) -> SegmentationResult:
        """Return labels on the input LPS grid in mm or raise SegmentationError."""
        if structures != [self.structure]:
            raise SegmentationError("AVS phase and requested class differ")
        grid = Volume(volume).grid
        with TemporaryDirectory(dir=self.case.path) as temp:
            path = Path(temp) / "ct.nii.gz"
            # Drop all metadata except LPS geometry before invoking the worker.
            image = sitk.GetImageFromArray(sitk.GetArrayViewFromImage(volume))
            image.CopyInformation(volume)  # type: ignore[no-untyped-call]
            sitk.WriteImage(image, str(path))
            return self._predict(path, grid, self._hashes())

    def publish(self, source: Path) -> Path:
        """Cache a review mask independently of the automatic organ labels."""
        hashes = self._hashes()

        def write(workspace: Path) -> Grid:
            grid = Grid.from_image(sitk.ReadImage(str(source)))
            result = self._predict(source, grid, hashes)
            sitk.WriteImage(result.labels.image, str(workspace / "labels.nii.gz"))
            (workspace / "provenance.json").write_text(
                result.provenance.model_dump_json(indent=2), encoding="utf-8"
            )
            return grid

        return self.case.run_stage(
            "reports",
            write,
            version="avs-1",
            inputs={"ct": source},
            parameters={
                "phase": self.phase,
                "variant": self.variant,
                "label": self.label,
                "structure": self.structure,
                "weights": dict(hashes),
                "device": self.settings.device,
            },
            profile=self.profile,
            cancelled=self.cancelled,
        )

    def _predict(
        self, source: Path, grid: Grid, hashes: dict[str, str]
    ) -> SegmentationResult:
        start = monotonic()
        digest = hash_inputs({"ct": source}, cancelled=self.cancelled)["ct"]
        with TemporaryDirectory(dir=self.case.path) as temp:
            workspace = Path(temp)
            target = workspace / "mask.nii.gz"
            device = "cpu" if self.settings.device == "cpu" else "cuda"
            code = self._run(source, target, device)
            if code == 75 and device == "cuda":
                device = "cpu"
                code = self._run(source, target, device)
            if code or hashes != self._hashes():
                raise SegmentationError(
                    f"AVS inference failed or weights changed ({code})"
                )
            mask = sitk.ReadImage(str(target))
            peak = int((workspace / "peak.txt").read_text(encoding="ascii"))
            if not grid.is_close(
                Grid.from_image(mask), position_atol_mm=1e-3, direction_atol=1e-5
            ):
                raise SegmentationError("AVS geometry mismatch")
            data = sitk.GetArrayViewFromImage(mask)
            if data.ndim != 3 or np.unique(data).tolist() != [0, 1]:
                raise SegmentationError(
                    "Expected a nonempty binary AVS mask with background"
                )
            image = sitk.GetImageFromArray(data.astype(np.int16) * self.label)
            # SimpleITK generates an untyped geometry setter.
            image.CopyInformation(mask)  # type: ignore[no-untyped-call]
            return SegmentationResult(
                LabelMap(image, {self.label: self.structure}),
                Provenance(
                    schema_version=1,
                    model=self.name,
                    model_version=self.version,
                    weights_version=hashes["fold_0/checkpoint_final.pth"],
                    profile=self.profile,
                    input_sha256=digest,
                    peak_memory_bytes=peak,
                    duration_seconds=monotonic() - start,
                    parameters={
                        "phase": self.phase,
                        "device": device,
                        "fold": 0,
                        "mirroring": False,
                        "nnunetv2": "2.8.1",
                        "variant": self.variant,
                        "structure": self.structure,
                    },
                ),
            )

    def _run(self, source: Path, target: Path, device: str) -> int:
        check_cancelled(self.cancelled)
        deadline = monotonic() + self.settings.timeout_seconds
        with (
            (self.case.path / "logs/avs.log").open("ab") as log,
            subprocess.Popen(
                [
                    str(self.python),
                    "-E",
                    str(_WORKER),
                    str(self.model),
                    str(source),
                    str(target),
                    device,
                    self.source_label,
                ],
                cwd=target.parent,
                stdout=log,
                stderr=log,
                stdin=subprocess.DEVNULL,
                start_new_session=sys.platform != "win32",
                creationflags=subprocess.CREATE_NO_WINDOW
                if sys.platform == "win32"
                else 0,
            ) as process,
        ):
            try:
                while process.poll() is None:
                    check_cancelled(self.cancelled)
                    if monotonic() > deadline:
                        raise SegmentationError("AVS timeout")
                    try:
                        return process.wait(timeout=0.2)
                    except subprocess.TimeoutExpired:
                        continue
                return process.returncode
            except BaseException:
                _stop_process_tree(process)
                raise
