import sys
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event

import numpy as np
import pytest
import SimpleITK as sitk

from ct3d.core.case import CaseDirectory
from ct3d.core.config import load_pipeline_config, load_structures_config
from ct3d.segmentation import SegmentationError, Segmenter, avs
from ct3d.segmentation.avs import AVS


@pytest.fixture
def model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AVS:
    case = CaseDirectory(root=tmp_path)
    adapter = AVS(
        case,
        "arterial",
        load_structures_config(),
        load_pipeline_config().profiles.standard,
        "standard",
        Event(),
    )
    adapter.model = tmp_path / "weights"
    adapter.python = Path(sys.executable)
    (adapter.model / "fold_0").mkdir(parents=True)
    for name in ("fold_0/checkpoint_final.pth", "dataset.json", "plans.json"):
        (adapter.model / name).write_bytes(b"fixture")
    script = tmp_path / "fake.py"
    script.write_text("""
import sys
from pathlib import Path
import SimpleITK as sitk
model,source,target,device,label=sys.argv[1:]
assert label=="Arteries"
if device=="cuda":
    sys.exit(75)
image=sitk.ReadImage(source)
sitk.WriteImage(image>0,target)
Path("peak.txt").write_text("4096")
""")
    monkeypatch.setattr(avs, "_WORKER", script)
    return adapter


def test_binary_avs_geometry_and_cache(model: AVS) -> None:
    image = sitk.GetImageFromArray(np.eye(6, dtype=np.int16)[None].repeat(3, 0))
    image.SetSpacing((0.6, 0.8, 2.5))
    image.SetDirection((0, 1, 0, -1, 0, 0, 0, 0, 1))
    image.SetOrigin((-4, 33, 8))
    segmenter: Segmenter = model
    result = segmenter.segment(image, [model.structure])
    assert result.provenance.parameters["device"] == "cpu"
    assert result.labels.grid.is_close(
        avs.Grid.from_image(image), position_atol_mm=1e-4, direction_atol=1e-5
    )
    np.testing.assert_array_equal(
        sitk.GetArrayViewFromImage(result.labels.image),
        sitk.GetArrayViewFromImage(image) * model.label,
    )
    source = model.case.path / "test.nii.gz"
    sitk.WriteImage(image, str(source))
    run = model.publish(source)
    assert model.publish(source) == run
    model.cancelled.set()
    with pytest.raises(CancelledError):
        model.publish(source)
    model.cancelled.clear()
    (model.model / "plans.json").unlink()
    with pytest.raises(SegmentationError, match="unavailable"):
        model.publish(source)
    assert model.case.read_manifest().stages["reports"].current == run.name


def test_reject_empty_and_wrong_class(model: AVS) -> None:
    image = sitk.Image([5, 6, 7], sitk.sitkInt16)
    with pytest.raises(SegmentationError, match="requested class"):
        model.segment(image, ["other"])
    with pytest.raises(SegmentationError, match="nonempty"):
        model.segment(image, [model.structure])
    with pytest.raises(SegmentationError, match="Unsupported"):
        AVS(
            model.case,
            "delayed",
            load_structures_config(),
            model.settings,
            model.profile,
            Event(),
        )
