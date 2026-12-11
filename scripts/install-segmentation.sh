#!/usr/bin/env bash
set -euo pipefail

case "${1:-cuda}" in
    cpu|cuda) backend=${1:-cuda} ;;
    *) printf 'Usage: %s [cpu|cuda]\n' "$0" >&2; exit 2 ;;
esac

source "$(dirname -- "${BASH_SOURCE[0]}")/segmentation-env.sh"

UV_PROJECT_ENVIRONMENT="$seg_env" uv sync --project "$project_root/segmentation" --locked --extra "$backend"
"$seg_bin/TotalSegmentator$exe" --version
