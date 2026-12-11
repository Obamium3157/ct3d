#!/usr/bin/env bash
set -euo pipefail

case "${1:-total_fast}" in
    total_fast|total) task=${1:-total_fast} ;;
    *) printf 'Usage: %s [total_fast|total]\n' "$0" >&2; exit 2 ;;
esac

source "$(dirname -- "${BASH_SOURCE[0]}")/segmentation-env.sh"

"$seg_bin/python$exe" -c '
import os
from pathlib import Path

from totalsegmentator.config import setup_totalseg, set_config_key

Path(os.environ["TOTALSEG_HOME_DIR"]).mkdir(parents=True, exist_ok=True)
setup_totalseg()
set_config_key("send_usage_stats", False)
'
"$seg_bin/totalseg_download_weights$exe" --task "$task"
