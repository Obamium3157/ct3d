import numpy as np
import pytest
import SimpleITK as sitk

from ct3d.core.registration import estimate_rigid, transfer_labels


def test_rigid_phantom() -> None:
    z, y, x = np.indices((48, 96, 96))
    pixels = np.zeros_like(z, dtype=np.int16)
    for i, (a, b, c) in enumerate([(21, 22, 14), (44, 71, 33), (73, 33, 22)], 1):
        r = (x - a) ** 2 + (y - b) ** 2 + 5 * (z - c) ** 2
        pixels += np.rint(i * 300 * np.exp(-r / 70)).astype(np.int16)
    fixed = sitk.GetImageFromArray(pixels)
    fixed.SetSpacing((0.8, 0.9, 2.5))
    fixed.SetOrigin((45, -32, 18))
    fixed.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    known = sitk.Euler3DTransform()
    known.SetCenter(fixed.TransformIndexToPhysicalPoint((48, 48, 24)))
    known.SetRotation(0.01, -0.02, 0.05)
    known.SetTranslation((2, -3, 1))
    moving = sitk.Resample(fixed, fixed, known.GetInverse(), sitk.sitkLinear)
    estimated = estimate_rigid(fixed, moving)
    assert np.linalg.det(np.reshape(estimated.GetMatrix(), (3, 3))) == pytest.approx(1)
    for idx in [(21, 22, 14), (44, 71, 33), (73, 33, 22), (55, 44, 29)]:
        point = fixed.TransformIndexToPhysicalPoint(idx)
        expected = moving.TransformPhysicalPointToContinuousIndex(
            known.TransformPoint(point)
        )
        actual = moving.TransformPhysicalPointToContinuousIndex(
            estimated.TransformPoint(point)
        )
        assert np.max(np.abs(np.subtract(actual, expected))) <= 0.5
    labels = sitk.Cast(moving > 100, sitk.sitkUInt8) * 7
    mapped = transfer_labels(labels, fixed, estimated)
    assert mapped.GetOrigin() == fixed.GetOrigin()
    assert mapped.GetSpacing() == fixed.GetSpacing()
    assert mapped.GetDirection() == fixed.GetDirection()
    assert np.unique(sitk.GetArrayViewFromImage(mapped)).tolist() == [0, 7]
