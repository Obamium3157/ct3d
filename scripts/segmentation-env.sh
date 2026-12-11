#!/usr/bin/env bash
# Shared settings for installation, weight download, and the smoke run.

case "$(uname -s)" in
    MINGW*|MSYS*) pwd_flag=-W; bin_dir=Scripts; exe=.exe ;;
    *) pwd_flag=-P; bin_dir=bin; exe= ;;
esac
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd "$pwd_flag")

: "${UV_PROJECT_ENVIRONMENT:=.venv-seg}"
: "${TOTALSEG_HOME_DIR:=.totalseg-cache}"
: "${CT3D_CPU_CUDA_VISIBLE_DEVICES:=-1}"

project_path() {
    case "$1" in
        /*|[a-zA-Z]:[\\/]*|\\\\*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "$project_root" "$1" ;;
    esac
}

seg_env=$(project_path "$UV_PROJECT_ENVIRONMENT")
TOTALSEG_HOME_DIR=$(project_path "$TOTALSEG_HOME_DIR")
export TOTALSEG_HOME_DIR

seg_bin="$seg_env/$bin_dir"
