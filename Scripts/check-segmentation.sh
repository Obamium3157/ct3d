#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! -f "$1" ]]; then
    printf 'Usage: %s path/to/example_ct_sm.nii.gz\n' "$0" >&2
    exit 2
fi

source "$(dirname -- "${BASH_SOURCE[0]}")/segmentation-env.sh"

if [[ ! -d "$TOTALSEG_HOME_DIR/nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj" ]]; then
    printf 'Fast model weights missing. Run Scripts/download-segmentation-weights.sh first.\n' >&2
    exit 1
fi

python="$seg_bin/python$exe"
totalseg="$seg_bin/TotalSegmentator$exe"
input=$1
output=$(mktemp -d "$TOTALSEG_HOME_DIR/smoke.XXXXXX")

torch_info=$("$python" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())')
read -r torch_version cuda_version cuda_available <<< "$torch_info"
printf 'PyTorch %s, CUDA %s, CUDA available: %s\n' "$torch_version" "$cuda_version" "$cuda_available"

devices=(cpu)
if [[ "$cuda_available" == True ]]; then
    "$totalseg" -i "$input" -o "$output/mask-gpu.nii.gz" --fast --ml --device gpu --report "$output/gpu.json"
    devices+=(gpu)
fi

CUDA_VISIBLE_DEVICES="${CT3D_CPU_CUDA_VISIBLE_DEVICES:?Set CT3D_CPU_CUDA_VISIBLE_DEVICES in .env}" \
    "$totalseg" -i "$input" -o "$output/mask-cpu.nii.gz" --fast --ml --device gpu --report "$output/cpu.json"

"$python" - "$input" "$output" "${devices[@]}" <<'PY'
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

source = nib.load(sys.argv[1])
output = Path(sys.argv[2])
for device in sys.argv[3:]:
    report = json.loads((output / f"{device}.json").read_text(encoding="utf-8"))
    if report["device"] != device:
        raise SystemExit(f"Expected device {device}, got {report['device']}")
    mask = nib.load(output / f"mask-{device}.nii.gz")
    if mask.shape != source.shape or not np.allclose(mask.affine, source.affine):
        raise SystemExit(f"Input and {device} mask geometry differ")
    if not np.any(np.asanyarray(mask.dataobj)):
        raise SystemExit(f"The {device} mask contains no foreground labels")
    print(f"{device}: non-empty mask on the input grid")
print(f"Reports and masks: {output}")
PY
