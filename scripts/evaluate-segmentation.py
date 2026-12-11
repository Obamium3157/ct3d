"""Run ct3d locally and score masks against labelled NIfTI references."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from ct3d.core.case import CaseDirectory
from ct3d.core.config import load_structures_config
from ct3d.core.grid import Grid
from ct3d.core.models import LabelMap, Volume
from ct3d.core.preparation import prepare_volume, resample_labels
from ct3d.pipeline import prepare_working_volume
from ct3d.segmentation import TotalSegmentator


def run(ct: Path, root: Path, profile: str, structures: list[str]) -> Path:
    """Run preparation and segmentation on a de-identified public CT in HU."""
    image = sitk.ReadImage(str(ct), sitk.sitkInt16)
    for key in image.GetMetaDataKeys():
        image.EraseMetaData(key)
    case = CaseDirectory(root=root)

    def write_volume(directory: Path) -> None:
        sitk.WriteImage(image, str(directory / "volume.nii.gz"))

    case.run_stage(
        "00_input", write_volume, version="1", inputs={"ct": ct}, parameters={}
    )
    prepare_working_volume(case, profile=profile)
    return TotalSegmentator(case, profile=profile).segment_case(structures)


def score(prediction: Path, reference: Path, pairs: list[str]) -> None:
    """Write per-label Dice and symmetric maximum surface Hausdorff in LPS mm."""
    reference_image = sitk.ReadImage(str(reference))
    grid = Grid.from_image(reference_image)
    if not np.allclose(grid.direction.T @ grid.direction, np.eye(3), atol=1e-6):
        raise ValueError("Hausdorff requires an orthonormal reference direction")

    prediction_image = sitk.ReadImage(str(prediction))
    if Grid.from_image(prediction_image) != grid:
        prediction_image = resample_labels(LabelMap(prediction_image, {}), grid).image

    # SimpleITK array order is (z, y, x), matching Grid.spacing.
    ref = sitk.GetArrayViewFromImage(reference_image)
    pred = sitk.GetArrayViewFromImage(prediction_image)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ("structure", "reference_voxels", "predicted_voxels", "dice", "hd_mm", "status")
    )
    for pair in pairs:
        name, predicted_id, reference_id = pair.split(":")
        if min(int(predicted_id), int(reference_id)) <= 0:
            raise ValueError("score pairs require positive foreground IDs")
        a = pred == int(predicted_id)
        b = ref == int(reference_id)
        a_count = np.count_nonzero(a)
        b_count = np.count_nonzero(b)
        if a_count and b_count:
            dice = 2 * np.count_nonzero(a & b) / (a_count + b_count)
            # Crop tightly around both masks before allocating distance maps.
            bounds = []
            for axis in range(3):
                other_axes = tuple(i for i in range(3) if i != axis)
                occupied = np.flatnonzero(
                    a.any(axis=other_axes) | b.any(axis=other_axes)
                )
                bounds.append(slice(occupied[0], occupied[-1] + 1))
            crop = tuple(bounds)
            a_surface = a[crop] & ~ndimage.binary_erosion(a[crop])
            b_surface = b[crop] & ~ndimage.binary_erosion(b[crop])
            hd = max(
                ndimage.distance_transform_edt(~b_surface, sampling=grid.spacing)[
                    a_surface
                ].max(),
                ndimage.distance_transform_edt(~a_surface, sampling=grid.spacing)[
                    b_surface
                ].max(),
            )
            metrics = (f"{dice:.6f}", f"{hd:.6f}", "ok")
        elif a_count or b_count:
            status = "empty_prediction" if b_count else "empty_reference"
            metrics = ("0.000000", "", status)
        else:
            metrics = ("", "", "both_empty")
        writer.writerow((name, b_count, a_count, *metrics))


def phantom(output: Path) -> None:
    """Generate an anisotropic CT phantom, reference and known perturbations."""
    output.mkdir(parents=True, exist_ok=True)
    # NumPy indices (z, y, x), with spacing (2.5, 0.8, 0.8) mm.
    z, y, x = np.ogrid[:28, :80, :80]
    reference = np.zeros((28, 80, 80), dtype=np.uint8)
    vessel = ((x - 16) ** 2 + (y - 16) ** 2 <= 9**2) & (z >= 4) & (z < 24)
    reference[vessel] = 1
    for y_center, label, radius_voxels in ((16, 2, 1.25), (22, 3, 2.5)):
        branch = (
            ((y - y_center) ** 2 + ((z - 9) * 2.5 / 0.8) ** 2 <= radius_voxels**2)
            & (x >= 26)
            & (x < 43)
        )
        reference[branch] = label
    bladder = ((x - 46) / 11) ** 2 + ((y - 56) / 14) ** 2 + ((z - 15) / 5) ** 2 <= 1
    prostate = ((x - 46) / 7) ** 2 + ((y - 56) / 9) ** 2 + ((z - 6) / 3) ** 2 <= 1
    reference[bladder] = 32
    reference[prostate] = 33
    shifted = np.roll(reference, 1, axis=0)
    shifted[shifted == 2] = 0
    ct = np.full(reference.shape, 30, dtype=np.int16)
    ct[(reference >= 1) & (reference <= 3)] = 240
    ct[bladder] = 10
    ct[prostate] = 55

    for name, array in (("ct", ct), ("reference", reference), ("perturbed", shifted)):
        image = sitk.GetImageFromArray(array)
        image.SetSpacing((0.8, 0.8, 2.5))
        image.SetOrigin((12.0, -20.0, 40.0))
        image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
        sitk.WriteImage(image, str(output / f"{name}.nii.gz"))

    volume = Volume(sitk.ReadImage(str(output / "ct.nii.gz")))
    reference_labels = LabelMap(sitk.ReadImage(str(output / "reference.nii.gz")), {})
    for step in (1.5, 3.0):
        target = prepare_volume(volume, spacing_mm=step).grid
        labels = resample_labels(reference_labels, target)
        sitk.WriteImage(labels.image, str(output / f"resampled-{step:g}mm.nii.gz"))


def main() -> None:
    """Parse an offline evaluation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("ct", type=Path)
    run_parser.add_argument("root", type=Path)
    run_parser.add_argument(
        "--profile", choices=("debug", "standard", "cpu"), required=True
    )
    run_parser.add_argument("--structures", nargs="+")
    score_parser = commands.add_parser("score")
    score_parser.add_argument("prediction", type=Path)
    score_parser.add_argument("reference", type=Path)
    score_parser.add_argument("pairs", metavar="NAME:PRED_ID:REF_ID", nargs="+")
    phantom_parser = commands.add_parser("phantom")
    phantom_parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        structures = args.structures or list(load_structures_config().structures)
        print(run(args.ct, args.root, args.profile, structures))
    elif args.command == "score":
        score(args.prediction, args.reference, args.pairs)
    else:
        phantom(args.output)


if __name__ == "__main__":
    main()
