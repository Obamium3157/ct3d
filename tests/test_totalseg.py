import json
import sys
from pathlib import Path
from typing import Literal

import pytest
import SimpleITK as sitk

from ct3d.core.cache import hash_inputs
from ct3d.core.case import CaseDirectory
from ct3d.core.config import load_pipeline_config
from ct3d.pipeline import prepare_working_volume
from ct3d.segmentation import Provenance, SegmentationError, TotalSegmentator, totalseg

_FAKE_WORKER = """
import argparse
import json
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--structures", nargs="+", required=True)
parser.add_argument("-i", required=True)
parser.add_argument("-o", required=True)
parser.add_argument("--report", required=True)
parser.add_argument("--ml", action="store_true", required=True)
parser.add_argument("--task", choices=["total"], required=True)
parser.add_argument("--fast", action="store_true")
parser.add_argument("--force_split", action="store_true")
parser.add_argument("--roi_subset", nargs="+")
parser.add_argument("--device", choices=["gpu", "cpu"], required=True)
args = parser.parse_args()
assert args.structures == ["small_bowel"]
assert args.fast != args.force_split
assert args.roi_subset == (None if args.fast else args.structures)
scenario = os.environ.get("CT3D_TEST_WORKER")
print("worker stderr on " + args.device, file=sys.stderr, flush=True)
if scenario == "timeout":
    time.sleep(120)
if scenario == "error":
    sys.exit(12)
if scenario == "oom" and args.device == "gpu":
    sys.exit(75)
if scenario == "no_output":
    sys.exit(0)

import SimpleITK as sitk
source = sitk.ReadImage(args.i)
mask = sitk.Image(source.GetSize(), sitk.sitkUInt8)
mask.CopyInformation(source)
mask[0, 0, 0] = 77
mask[1, 0, 0] = 88
mask[2, 0, 0] = 222
if scenario == "bad_grid":
    mask.SetOrigin((0, 0, 0))
sitk.WriteImage(mask, args.o)
Path(args.report).write_text(json.dumps({
    "totalsegmentator_version": "2.18.0",
    "device": "cpu" if scenario == "no_gpu" else args.device,
    "classes": {"77": "small_bowel", "88": "aorta"},
    "weights_version": "test-weights",
    "peak_memory_bytes": 4096,
}))
"""


@pytest.fixture
def worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "fake worker.py"
    path.write_text(_FAKE_WORKER, encoding="utf-8")
    monkeypatch.setattr(totalseg, "_WORKER", path)
    return Path(sys.executable)


@pytest.fixture
def case(tmp_path: Path) -> CaseDirectory:
    case = CaseDirectory(root=tmp_path / "case workspace")
    image = sitk.Image([5, 6, 7], sitk.sitkInt16)
    image.SetSpacing((1.5, 2.5, 3.0))
    image.SetOrigin((10.0, -20.0, 30.0))
    image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))

    def write_input(workspace: Path) -> None:
        sitk.WriteImage(image, str(workspace / "volume.nii.gz"))

    case.run_stage("00_input", write_input, version="1", inputs={}, parameters={})
    return case


@pytest.mark.parametrize(
    ("profile", "scenario", "device", "attempts"),
    [
        ("debug", "no_gpu", "cpu", ["gpu"]),
        ("standard", "oom", "cpu", ["gpu", "cpu"]),
        ("cpu", "", "cpu", ["cpu"]),
    ],
)
def test_segment_case(
    case: CaseDirectory,
    worker: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: Literal["debug", "standard", "cpu"],
    scenario: str,
    device: str,
    attempts: list[str],
) -> None:
    monkeypatch.setenv("CT3D_TEST_WORKER", scenario)
    prepared = prepare_working_volume(case, profile=profile) / "volume.nii.gz"
    backend = TotalSegmentator(case, python=worker, profile=profile)
    output = backend.segment_case(["small_bowel"])

    result = sitk.ReadImage(str(output / "auto_labels.nii.gz"))
    source = sitk.ReadImage(str(prepared))
    assert result.IsSameImageGeometryAs(source)
    assert result[0, 0, 0] == 20
    assert result[1, 0, 0] == result[2, 0, 0] == 0
    assert json.loads((output / "labels.json").read_text()) == {
        "schema_version": 1,
        "names": {"20": "small_bowel"},
    }
    provenance = Provenance.model_validate_json(
        (output / "provenance.json").read_bytes()
    )
    assert provenance.profile == profile
    assert provenance.parameters["device"] == device
    assert provenance.peak_memory_bytes == 4096
    assert provenance.input_sha256 == hash_inputs({"volume": prepared})["volume"]
    assert backend.segment_case(["small_bowel", "small_bowel"]) == output
    (log,) = (case.path / "logs").glob("*.log")
    contents = log.read_text(encoding="utf-8")
    assert [
        line for line in contents.splitlines() if line.startswith("worker stderr")
    ] == ["worker stderr on " + attempt for attempt in attempts]
    assert "Skipping unknown model label IDs" in contents
    if scenario == "oom":
        assert "Retrying on CPU" in contents


@pytest.mark.parametrize(
    ("scenario", "message"),
    [
        ("error", "exited with code 12"),
        ("timeout", "timed out"),
        ("no_output", "missing or invalid mask or report"),
        ("bad_grid", "unexpected mask type or grid"),
    ],
)
def test_failed_attempt_is_logged_and_not_published(
    case: CaseDirectory,
    worker: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    message: str,
) -> None:
    monkeypatch.setenv("CT3D_TEST_WORKER", scenario)
    config = load_pipeline_config()
    if scenario == "timeout":
        config.profiles.standard.timeout_seconds = 2.0
    prepare_working_volume(case, config=config)
    backend = TotalSegmentator(case, python=worker, config=config)
    with pytest.raises(SegmentationError, match=message):
        backend.segment_case(["small_bowel"])
    assert "01_segmentation" not in case.read_manifest().stages
    assert list((case.path / "01_segmentation").iterdir()) == []
    (log,) = (case.path / "logs").glob("*.log")
    contents = log.read_text(encoding="utf-8")
    assert "worker stderr on gpu" in contents
    assert message in contents
    assert "Retrying on CPU" not in contents
