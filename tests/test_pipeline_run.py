import sys
from concurrent.futures import CancelledError, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import pytest
import SimpleITK as sitk

from ct3d import pipeline
from ct3d.core.case import CaseDirectory
from ct3d.core.config import load_pipeline_config, load_structures_config
from ct3d.io.dicom_loader import DicomReadError
from ct3d.segmentation import Provenance, SegmentationError, TotalSegmentator, totalseg

_FAKE_WORKER = """
import json
import sys
from pathlib import Path
import SimpleITK as sitk

args = sys.argv
assert '--force_split' in args and '--roi_subset' in args
assert '--fast' not in args
if args[args.index('--device') + 1] == 'gpu':
    sys.exit(75)
classes = dict(enumerate(args[args.index('--structures') + 1:args.index('-i')], 1))
volume = sitk.ReadImage(args[args.index('-i') + 1])
assert volume.GetSpacing() == (1.5, 1.5, 1.5)
mask = sitk.Image(volume.GetSize(), sitk.sitkUInt8)
mask.CopyInformation(volume)
mask[0, 0, 0] = next(label for label, name in classes.items() if name == 'small_bowel')
sitk.WriteImage(mask, args[args.index('-o') + 1])
Path(args[args.index('--report') + 1]).write_text(json.dumps({
    'totalsegmentator_version': '2.18.0', 'device': 'cpu', 'classes': classes,
    'weights_version': 'test-weights', 'peak_memory_bytes': 4096,
}))
"""


def test_pipeline_publishes_case_and_cancels_worker(tmp_path, monkeypatch) -> None:
    worker = tmp_path / "fake worker.py"
    worker.write_text(_FAKE_WORKER, encoding="utf-8")
    monkeypatch.setattr(totalseg, "_WORKER", worker)
    monkeypatch.setattr(
        pipeline,
        "TotalSegmentator",
        partial(TotalSegmentator, python=Path(sys.executable)),
    )
    source = tmp_path / "synthetic.nii"
    image = sitk.Image([5, 6, 7], sitk.sitkInt16)
    image.SetSpacing((0.6, 0.8, 2.5))
    sitk.WriteImage(image, str(source))
    original_bytes = source.read_bytes()
    root = tmp_path / "cases"
    stages: list[str] = []
    messages: list[pipeline.PipelineMessage] = []
    cancelled = Event()
    run = partial(
        pipeline.run_pipeline,
        source,
        dicom=False,
        root=root,
        config=load_pipeline_config(),
        structures=load_structures_config(),
        profile="standard",
        cancelled=cancelled,
        progress=stages.append,
        message=messages.append,
    )

    mask = run()

    assert stages == ["00_input", "00_preparation", "01_segmentation"]
    case = CaseDirectory(mask.parents[2].name, root=root)
    manifest = case.read_manifest()
    assert all(
        history.runs[0].profile == "standard" for history in manifest.stages.values()
    )
    (warning,) = messages
    assert warning.level == "warning"
    assert "Retrying on CPU" in warning.text
    log = (case.path / "logs" / "pipeline.log").read_text(encoding="utf-8")
    assert f"WARNING 01_segmentation: {warning.text}" in log
    assert "Pipeline completed" in log
    assert (
        mask
        == case.path
        / "01_segmentation"
        / manifest.stages["01_segmentation"].current
        / "auto_labels.nii.gz"
    )
    assert sitk.ReadImage(str(mask))[0, 0, 0] == 20
    assert (
        Provenance.model_validate_json(
            mask.with_name("provenance.json").read_bytes()
        ).profile
        == "standard"
    )
    assert source.read_bytes() == original_bytes
    assert source.name not in (case.path / "manifest.json").read_text(encoding="utf-8")

    worker.write_text(
        "import subprocess, sys\n"
        "child = subprocess.Popen([sys.executable, '-I', '-c', "
        '"from pathlib import Path; import sys, time; '
        "output = Path('partial.nii.gz').open('wb'); "
        "output.write(b'partial'); output.flush(); "
        "print('worker ready', file=sys.stderr, flush=True); time.sleep(60)\"])\n"
        "child.wait()\n",
        encoding="utf-8",
    )
    with ThreadPoolExecutor() as pool:
        future = pool.submit(run)
        deadline = monotonic() + 10
        logs = []
        try:
            while not future.done() and monotonic() < deadline:
                logs = list(root.glob("*/logs/*.log"))
                if any(
                    "worker ready" in log.read_text(encoding="utf-8") for log in logs
                ):
                    break
                sleep(0.02)
            else:
                reason = future.exception() if future.done() else logs
                pytest.fail(f"Worker did not start: {reason}")
        finally:
            cancelled.set()
        with pytest.raises(CancelledError):
            future.result(timeout=5)

    assert list(root.glob("*/01_segmentation/*/auto_labels.nii.gz")) == [mask]
    assert not list(root.glob("*/01_segmentation/.pending-*"))
    assert not list(root.glob("*/.totalseg-*"))
    assert messages == [warning]

    cancelled.clear()
    worker.write_text("raise SystemExit(4)\n", encoding="utf-8")
    with pytest.raises(SegmentationError, match="exited with code 4"):
        run()
    failure = messages[-1]
    assert failure.level == "error"
    detail, log_path = failure.text.splitlines()
    assert "exited with code 4" in detail
    assert f"ERROR 01_segmentation: {detail}" in Path(log_path).read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize("aborted_stage", ["00_input", "00_preparation"])
def test_pipeline_cancels_during_volume_write(tmp_path, monkeypatch, aborted_stage):
    source = tmp_path / "synthetic.nii"
    sitk.WriteImage(sitk.Image([5, 6, 7], sitk.sitkInt16), str(source))
    cancelled = Event()
    write = sitk.WriteImage

    def write_and_cancel(image, path):
        write(image, path)
        if Path(path).parents[1].name == aborted_stage:
            cancelled.set()

    monkeypatch.setattr(sitk, "WriteImage", write_and_cancel)
    root = tmp_path / "cases"
    stages: list[str] = []
    with pytest.raises(CancelledError):
        pipeline.run_pipeline(
            source,
            dicom=False,
            root=root,
            config=load_pipeline_config(),
            structures=load_structures_config(),
            profile="cpu",
            cancelled=cancelled,
            progress=stages.append,
        )

    (directory,) = root.iterdir()
    case = CaseDirectory(directory.name, root=root)
    assert list(case.read_manifest().stages) == stages[:-1]
    assert stages[-1] == aborted_stage
    assert not list((directory / aborted_stage).iterdir())


@pytest.mark.parametrize(("dicom", "error"), [(True, DicomReadError), (False, OSError)])
def test_pipeline_logs_import_failure_without_source_path(tmp_path, dicom, error):
    source = tmp_path / "synthetic-missing-input.nii.gz"
    messages: list[pipeline.PipelineMessage] = []
    stages: list[str] = []
    with pytest.raises(error):
        pipeline.run_pipeline(
            source,
            dicom=dicom,
            root=tmp_path / "cases",
            config=load_pipeline_config(),
            structures=load_structures_config(),
            profile="cpu",
            cancelled=Event(),
            progress=stages.append,
            message=messages.append,
        )
    assert stages == ["00_input"]
    (failure,) = messages
    assert failure.level == "error"
    detail, log_path = failure.text.splitlines()
    log = Path(log_path).read_text(encoding="utf-8")
    assert f"ERROR 00_input: {detail}" in log
    assert source.name not in log
    assert source.name not in failure.text
