"""Inference only. SkeletonRecall inherits the nnU-Net architecture builder."""

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainerSkeletonRecall(nnUNetTrainer):
    """Resolve the checkpoint's trainer name without importing training losses."""
