import json
import sys
from pathlib import Path
from typing import Literal

import pytest
import SimpleITK as sitk

from ct3d.core.cache import hash_inputs
from ct3d.core.case import CaseDirectory
from ct3d.core.config import load_pipeline_config, load_structures_config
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
assert args.structures in (
    ["small_bowel"], ["inferior_vena_cava"], ["aorta", "small_bowel"]
)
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
if scenario != "empty":
    mask[0, 0, 0] = 77
mask[1, 0, 0] = 88
mask[2, 0, 0] = 222
mask[0, 1, 0] = 219
if scenario == "bad_grid":
    mask.SetOrigin((0, 0, 0))
sitk.WriteImage(mask, args.o)
Path(args.report).write_text(json.dumps({
    "totalsegmentator_version": "2.18.0",
    "device": "cpu" if scenario == "no_gpu" else args.device,
    "classes": {
        "77": args.structures[-1],
        "88": "aorta",
        "219": "unmapped_class",
        "220": "unmapped_class_absent_from_mask",
    },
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


def test_empty_requested_mask_is_reported(
    case: CaseDirectory, worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CT3D_TEST_WORKER", "empty")
    prepare_working_volume(case, profile="debug")
    warnings: list[str] = []
    adapter = TotalSegmentator(
        case, python=worker, profile="debug", warning=warnings.append
    )
    result = adapter.segment_case(["small_bowel"])
    provenance = Provenance.model_validate_json(
        (result / "provenance.json").read_bytes()
    )
    assert provenance.parameters["missing_structures"] == ["small_bowel"]
    assert any(
        "Empty segmentation" in warning and "small_bowel" in warning
        for warning in warnings
    )
    mask = sitk.ReadImage(str(result / "auto_labels.nii.gz"))
    assert not sitk.GetArrayViewFromImage(mask).any()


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
    assert result[1, 0, 0] == result[2, 0, 0] == result[0, 1, 0] == 0
    assert json.loads((output / "labels.json").read_text()) == {
        "schema_version": 1,
        "names": {"20": "small_bowel"},
    }
    provenance = Provenance.model_validate_json(
        (output / "provenance.json").read_bytes()
    )
    assert provenance.profile == profile
    assert provenance.model_version == "2.18.0"
    assert provenance.weights_version == "test-weights"
    assert provenance.parameters["settings"] == getattr(
        load_pipeline_config().profiles, profile
    ).model_dump(mode="json")
    assert provenance.parameters["device"] == device
    assert provenance.parameters["unknown_model_label_ids"] == [219, 222]
    assert provenance.peak_memory_bytes == 4096
    assert provenance.input_sha256 == hash_inputs({"volume": prepared})["volume"]
    assert backend.segment_case(["small_bowel", "small_bowel"]) == output
    (log,) = (case.path / "logs").glob("*.log")
    contents = log.read_text(encoding="utf-8")
    assert [
        line for line in contents.splitlines() if line.startswith("worker stderr")
    ] == ["worker stderr on " + attempt for attempt in attempts]
    assert "WARNING Skipping unknown model label IDs: [219, 222]" in contents
    if scenario == "oom":
        assert "Retrying on CPU" in contents


def test_segmentation_publishes_one_mask_per_immutable_run(
    case: CaseDirectory, worker: Path
) -> None:
    prepare_working_volume(case, profile="cpu")
    backend = TotalSegmentator(case, python=worker, profile="cpu")

    original = backend.segment_case(["aorta", "small_bowel"])
    outputs = ["auto_labels.nii.gz", "labels.json", "provenance.json"]
    assert sorted(path.name for path in original.iterdir()) == outputs
    mask = sitk.ReadImage(str(original / "auto_labels.nii.gz"))
    assert mask.GetPixelID() == sitk.sitkInt16
    assert [mask[x, 0, 0] for x in range(3)] == [20, 1, 0]
    assert json.loads((original / "labels.json").read_bytes()) == {
        "schema_version": 1,
        "names": {"1": "aorta", "20": "small_bowel"},
    }
    original_bytes = {name: (original / name).read_bytes() for name in outputs}

    rerun = backend.segment_case(["small_bowel", "aorta"], force=True)

    assert rerun != original
    assert sorted(path.name for path in rerun.iterdir()) == outputs
    assert all(
        (original / name).read_bytes() == data for name, data in original_bytes.items()
    )
    history = case.read_manifest().stages["01_segmentation"]
    assert history.current == rerun.name
    assert [run.run_id for run in history.runs] == [original.name, rerun.name]
    assert all(run.outputs == outputs for run in history.runs)


def test_invalid_saved_mask_keeps_previous_run(
    case: CaseDirectory, worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_working_volume(case, profile="cpu")
    backend = TotalSegmentator(case, python=worker, profile="cpu")
    original = backend.segment_case(["small_bowel"])
    write_image = sitk.WriteImage

    def write_shifted(image: sitk.Image, path: str) -> None:
        shifted = sitk.Image(image)
        shifted.SetOrigin((0.0, 0.0, 0.0))
        write_image(shifted, path)

    monkeypatch.setattr(sitk, "WriteImage", write_shifted)
    with pytest.raises(
        SegmentationError, match="auto_labels.nii.gz changed pixel type or grid"
    ):
        backend.segment_case(["small_bowel"], force=True)

    history = case.read_manifest().stages["01_segmentation"]
    assert history.current == original.name
    assert list(original.parent.iterdir()) == [original]


def test_segment_uses_project_name_and_id(case: CaseDirectory, worker: Path) -> None:
    volume = sitk.Image([5, 6, 7], sitk.sitkInt16)
    backend = TotalSegmentator(case, python=worker, profile="cpu")

    result = backend.segment(volume, ["ivc"])

    assert result.labels.names == {2: "ivc"}
    assert result.labels.image[0, 0, 0] == 2
    assert result.provenance.parameters["model_structures"] == ["inferior_vena_cava"]


def test_mapping_update_refreshes_cached_warnings(
    case: CaseDirectory, worker: Path, tmp_path: Path
) -> None:
    prepare_working_volume(case, profile="debug")
    previous = TotalSegmentator(case, python=worker, profile="debug").segment_case(
        ["small_bowel"]
    )
    path = tmp_path / "structures.yaml"
    path.write_text(
        Path("configs/structures.yaml")
        .read_text(encoding="utf-8")
        .replace("totalseg: urinary_bladder", "totalseg: unmapped_class"),
        encoding="utf-8",
    )
    backend = TotalSegmentator(
        case, python=worker, profile="debug", ontology=load_structures_config(path)
    )

    updated = backend.segment_case(["small_bowel"])

    assert updated != previous
    for run, unknown in [(previous, [219, 222]), (updated, [222])]:
        provenance = Provenance.model_validate_json(
            (run / "provenance.json").read_bytes()
        )
        assert provenance.parameters["unknown_model_label_ids"] == unknown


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
