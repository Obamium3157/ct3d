from pathlib import Path

import pytest
import SimpleITK as sitk
from pydantic import ValidationError

from ct3d.core.models import LabelMap
from ct3d.segmentation import Provenance, SegmentationResult, Segmenter

_INPUT_SHA256 = "0123456789abcdef" * 4


class _FakeSegmenter:
    name = "phantom"
    version = "1.2.3"

    def segment(self, volume: sitk.Image, structures: list[str]) -> SegmentationResult:
        image = sitk.Image(volume.GetSize(), sitk.sitkInt16)
        image.CopyInformation(volume)
        image[1, 0, 0] = 7
        image[0, 1, 0] = 12
        return SegmentationResult(
            labels=LabelMap(image, dict(zip((7, 12), structures, strict=True))),
            provenance=Provenance(
                schema_version=1,
                model=self.name,
                model_version=self.version,
                weights_version="test-weights",
                parameters={"structures": structures, "options": {"fast": False}},
                input_sha256=_INPUT_SHA256,
                profile="standard",
                duration_seconds=0.25,
                peak_memory_bytes=1024,
            ),
        )


def test_segmenter_returns_multilabel_mask_and_provenance(tmp_path: Path) -> None:
    volume = sitk.Image((3, 4, 5), sitk.sitkInt16)
    volume.SetOrigin((10.0, -20.0, 30.0))
    volume.SetSpacing((0.5, 1.25, 2.5))
    volume.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    segmenter: Segmenter = _FakeSegmenter()

    result = segmenter.segment(volume, ["phantom_left", "phantom_right"])

    assert result.labels.names == {7: "phantom_left", 12: "phantom_right"}
    assert result.labels.image[0, 0, 0] == 0
    assert result.labels.image[1, 0, 0] == 7
    assert result.labels.image[0, 1, 0] == 12
    assert result.labels.image.GetOrigin() == volume.GetOrigin()
    assert result.labels.image.GetSpacing() == volume.GetSpacing()
    assert result.labels.image.GetDirection() == volume.GetDirection()

    path = tmp_path / "provenance.json"
    path.write_text(result.provenance.model_dump_json(), encoding="utf-8")
    restored = Provenance.model_validate_json(path.read_bytes())
    assert restored == result.provenance
    assert restored.model_version == segmenter.version
    assert restored.parameters == {
        "structures": ["phantom_left", "phantom_right"],
        "options": {"fast": False},
    }
    assert restored.input_sha256 == _INPUT_SHA256


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("schema_version", 2),
        ("input_sha256", "invalid-digest"),
        ("model_version", ""),
        ("parameters", {"options": {"value": float("nan")}}),
        ("duration_seconds", -1.0),
        ("peak_memory_bytes", -1),
    ],
)
def test_provenance_rejects_invalid_metadata(field: str, invalid_value: object) -> None:
    volume = sitk.Image((3, 4, 5), sitk.sitkInt16)
    data = _FakeSegmenter().segment(volume, ["left", "right"]).provenance.model_dump()
    data[field] = invalid_value

    with pytest.raises(ValidationError, match=field):
        Provenance.model_validate(data)
