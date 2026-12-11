"""Rigid alignment for review. No automatic fusion of unverified anatomy."""

from collections.abc import Callable
from math import prod
from threading import Event
from typing import Protocol

import SimpleITK as sitk

from ct3d.core.cancellation import check_cancelled
from ct3d.core.grid import Grid


class _Method(Protocol):
    """Typed subset of SimpleITK's generated registration bindings."""

    RANDOM: int

    def SetNumberOfThreads(self, count: int) -> None: ...
    def SetMetricAsMattesMutualInformation(self, bins: int) -> None: ...
    def SetMetricSamplingStrategy(self, strategy: int) -> None: ...
    def SetMetricSamplingPercentage(self, fraction: float, seed: int) -> None: ...
    def SetShrinkFactorsPerLevel(self, factors: list[int]) -> None: ...
    def SetSmoothingSigmasPerLevel(self, sigmas: list[int]) -> None: ...
    def SetSmoothingSigmasAreSpecifiedInPhysicalUnits(self, flag: bool) -> None: ...
    def SetInterpolator(self, interpolator: int) -> None: ...
    def SetInitialTransform(self, transform: sitk.Transform, inPlace: bool) -> None: ...
    def SetOptimizerAsRegularStepGradientDescent(
        self, rate: float, minimum: float, iterations: int
    ) -> None: ...
    def SetOptimizerScalesFromPhysicalShift(self) -> None: ...
    def StopRegistration(self) -> bool: ...
    def AddCommand(self, event: int, command: Callable[[], None]) -> None: ...
    def Execute(self, fixed: sitk.Image, moving: sitk.Image) -> sitk.Transform: ...


def estimate_rigid(
    fixed: sitk.Image, moving: sitk.Image, cancelled: Event | None = None
) -> sitk.Euler3DTransform:
    """Estimate fixed-to-moving LPS (x,y,z) mm for sampling, not validation.

    Initial alignment uses physical DICOM positions. Raises RuntimeError on
    optimizer failure and CancelledError on cancellation.
    """
    check_cancelled(cancelled)
    grid = Grid.from_image(fixed)
    z, y, x = grid.size
    # SimpleITK generates unannotated constructors and setters.
    transform = sitk.Euler3DTransform()  # type: ignore[no-untyped-call]
    center = grid.index_to_physical(((z - 1) / 2, (y - 1) / 2, (x - 1) / 2))
    transform.SetCenter(center)  # type: ignore[no-untyped-call]
    method: _Method = sitk.ImageRegistrationMethod()  # type: ignore[no-untyped-call]
    method.SetNumberOfThreads(1)
    method.SetMetricAsMattesMutualInformation(48)
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(min(0.25, 200000 / prod(grid.size)), 42)
    method.SetShrinkFactorsPerLevel([4, 2, 1])
    method.SetSmoothingSigmasPerLevel([2, 1, 0])
    method.SetSmoothingSigmasAreSpecifiedInPhysicalUnits(True)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetInitialTransform(transform, inPlace=True)
    method.SetOptimizerAsRegularStepGradientDescent(1.0, 0.005, 100)
    method.SetOptimizerScalesFromPhysicalShift()

    def stop() -> None:
        if cancelled is not None and cancelled.is_set():
            method.StopRegistration()

    method.AddCommand(sitk.sitkIterationEvent, stop)
    cast: Callable[[sitk.Image, int], sitk.Image] = sitk.Cast
    method.Execute(cast(fixed, sitk.sitkFloat32), cast(moving, sitk.sitkFloat32))
    check_cancelled(cancelled)
    return transform


def transfer_labels(
    moving: sitk.Image, fixed: sitk.Image, transform: sitk.Euler3DTransform
) -> sitk.Image:
    """Sample labels once on the fixed grid using fixed-to-moving LPS xyz mm."""
    return sitk.Resample(moving, fixed, transform, sitk.sitkNearestNeighbor, 0)
