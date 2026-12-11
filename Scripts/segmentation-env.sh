# Loaded by the segmentation scripts. Interpret .env values as literal strings.
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

for settings in "$project_root/.env.example" "$project_root/.env"; do
    [[ -f "$settings" ]] || continue
    while IFS='=' read -r key value || [[ -n "$key" ]]; do
        case "$key" in
            UV_PROJECT_ENVIRONMENT|TOTALSEG_HOME_DIR|CT3D_CPU_CUDA_VISIBLE_DEVICES)
                printf -v "$key" '%s' "${value%$'\r'}"
                ;;
        esac
    done < "$settings"
done

project_path() {
    case "$OSTYPE" in
        msys*|cygwin*) (cd -- "$project_root" && cygpath -am -- "$1") ;;
        *)
            case "$1" in
                /*) printf '%s\n' "$1" ;;
                *) printf '%s/%s\n' "$project_root" "$1" ;;
            esac
            ;;
    esac
}

seg_env=$(project_path "${UV_PROJECT_ENVIRONMENT:?Set UV_PROJECT_ENVIRONMENT in .env}")
TOTALSEG_HOME_DIR=$(project_path "${TOTALSEG_HOME_DIR:?Set TOTALSEG_HOME_DIR in .env}")
export TOTALSEG_HOME_DIR

case "$OSTYPE" in
    msys*|cygwin*) seg_bin="$seg_env/Scripts"; exe=.exe ;;
    *) seg_bin="$seg_env/bin"; exe= ;;
esac
