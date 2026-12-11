"""Offline AVS fold 0 inference in a separate locked environment."""

import os
import sys
from importlib.metadata import version
from pathlib import Path

from run_totalseg import peak_memory_bytes


def main() -> None:
    """Read an anonymized native CT and write one binary vessel mask."""
    os.environ.update(
        TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
        nnUNet_compile="false",
        nnUNet_extTrainer=str(Path(__file__).parent / "avs_inference"),
    )
    import numpy as np
    import SimpleITK as sitk
    import torch
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    if version("nnunetv2") != "2.8.1":
        raise RuntimeError("Use the locked nnU-Net version")
    model, source, target, device, label = sys.argv[1:]
    torch.serialization.add_safe_globals(
        [
            np.dtype,
            (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            type(np.dtype("float64")),
            type(np.dtype("float32")),
            type(np.dtype("int64")),
        ]
    )
    torch.set_num_threads(4)
    if device == "cuda" and not torch.cuda.is_available():
        sys.exit(75)
    try:
        predictor = nnUNetPredictor(
            device=torch.device(device),
            use_mirroring=False,
            perform_everything_on_device=False,
            allow_tqdm=False,
        )
        predictor.initialize_from_trained_model_folder(model, [0])
        if predictor.dataset_json["labels"] != {"background": 0, label: 1}:
            raise ValueError("Unexpected AVS class")
        pixels, props = SimpleITKIO().read_images([source])
        result = predictor.predict_single_npy_array(pixels, props)
    except torch.cuda.OutOfMemoryError:
        sys.exit(75)
    mask = sitk.GetImageFromArray(result.astype(np.uint8))
    mask.CopyInformation(sitk.ReadImage(source))
    sitk.WriteImage(mask, target)
    Path("peak.txt").write_text(str(peak_memory_bytes()), encoding="ascii")


if __name__ == "__main__":
    main()
