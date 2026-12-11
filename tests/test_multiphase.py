from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np
import pytest
import SimpleITK as sitk

from ct3d.core.case import CaseDirectory
from ct3d.core.config import load_pipeline_config, load_structures_config
from ct3d.multiphase import Alignment, align_phase, run_study
from ct3d.segmentation import SegmentationError


@pytest.mark.parametrize(
    "phases",
    [
        ["noncontrast"],
        ["delayed"],
        ["arterial"],
        ["venous"],
        ["arterial", "venous"],
        ["noncontrast", "arterial", "venous", "delayed"],
    ],
)
def test_phase_dispatch(tmp_path: Path, phases: list[str]) -> None:
    case = CaseDirectory(root=tmp_path)
    folder = case.run_stage(
        "00_input",
        lambda p: (p / "volume.nii.gz").touch(),
        inputs={},
        parameters={},
        version="study-1",
    )
    reference = "venous" if "venous" in phases else phases[0]
    messages = []
    with (
        patch("ct3d.multiphase.import_study", return_value=folder),
        patch("ct3d.multiphase.align_phase", side_effect=RuntimeError),
        patch("ct3d.multiphase.prepare_working_volume"),
        patch("ct3d.multiphase.TotalSegmentator") as organs,
        patch("ct3d.multiphase.AVS") as avs,
    ):
        organs.return_value.name = "totalseg"
        organs.return_value.segment_case.return_value = tmp_path
        avs.return_value.publish.side_effect = SegmentationError("missing")
        result = run_study(
            case,
            {p: tmp_path for p in phases},
            reference,
            load_pipeline_config(),
            load_structures_config(),
            "standard",
            Event(),
            messages.append,
        )
        assert organs.called == ("venous" in phases)
        assert [c.args[1] for c in avs.call_args_list] == [
            p for p in ("arterial", "venous") if p in phases
        ]
        assert not result.alignments and not result.vessels
        assert messages[0] == "00_input"
        assert any("missing" in getattr(m, "text", "") for m in messages) == avs.called


def test_registration_coverage_and_cache(tmp_path: Path) -> None:
    case = CaseDirectory(root=tmp_path)
    fixed, moving = [case.path / f"{name}.nii.gz" for name in ("fixed", "moving")]
    for path, z in [(fixed, 10), (moving, 4)]:
        image = sitk.Image([5, 6, z], sitk.sitkInt16)
        image.SetSpacing((0.6, 0.8, 2.5))
        sitk.WriteImage(image, str(path))
    transform = sitk.Euler3DTransform()
    transform.SetTranslation((0.0, 0.0, -2.5))
    with patch("ct3d.multiphase.estimate_rigid", return_value=transform) as estimate:
        a = align_phase(case, fixed, moving, Event())
        assert a.moving_to_reference_lps_mm[2][3] == 2.5
        assert not a.validated
        assert align_phase(case, fixed, moving, Event()) == a
        estimate.assert_called_once()
    coverage = next(case.path.rglob("coverage.nii.gz"))
    mask = sitk.GetArrayFromImage(sitk.ReadImage(str(coverage)))
    assert mask.shape == (10, 6, 5)
    np.testing.assert_array_equal(np.flatnonzero(mask[:, 0, 0]), [1, 2, 3, 4])
    with pytest.raises(ValueError):
        Alignment(
            schema_version=1,
            moving_to_reference_lps_mm=np.diag([-1.0, 1.0, 1.0, 1.0]).tolist(),
            validated=False,
        )
