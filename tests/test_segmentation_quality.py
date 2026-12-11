import csv
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate-segmentation.py"


def test_score_uses_physical_grid_and_keeps_empty_cases_distinct(
    tmp_path: Path,
) -> None:
    labels = np.zeros((4, 5, 6), dtype=np.uint8)
    labels[1, 2, 1:3] = 1
    labels[1, 3, 1] = 2
    reference = sitk.GetImageFromArray(labels)
    reference.SetSpacing((0.8, 1.0, 2.5))
    reference.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))

    labels[labels == 2] = 3
    prediction = sitk.GetImageFromArray(labels)
    prediction.CopyInformation(reference)
    prediction.SetOrigin(reference.TransformIndexToPhysicalPoint((0, 0, 1)))
    pred_path, ref_path = (tmp_path / name for name in ("pred.nii.gz", "ref.nii.gz"))
    sitk.WriteImage(reference, str(ref_path))
    sitk.WriteImage(prediction, str(pred_path))

    result = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "score",
            str(pred_path),
            str(ref_path),
            "shifted:1:1",
            "missed:2:2",
            "extra:3:3",
            "absent:4:4",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = {row["structure"]: row for row in csv.DictReader(io.StringIO(result.stdout))}
    assert rows["shifted"]["dice"] == "0.000000"
    assert rows["shifted"]["hd_mm"] == "2.500000"
    assert rows["missed"]["status"] == "empty_prediction"
    assert rows["extra"]["status"] == "empty_reference"
    assert rows["absent"]["status"] == "both_empty"
    assert rows["absent"]["dice"] == ""
    assert all(rows[name]["hd_mm"] == "" for name in ("missed", "extra", "absent"))
