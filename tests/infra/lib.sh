# Helpers shared by the scripts in tests/infra. Source it; besides TMPDIR and UV_INDEX_STRATEGY (below) it does
# nothing by itself.
#
#   require_vars NAME...                    stop with a message when a variable is not set
#   toolchain_python <environment>          path of the Python of an environment; it is created or brought up to date
#   toolchain_python_version <environment>  the Python version of an environment
#   run_pytest <step> <environment> <pytest arguments...>   one pytest run in an environment
#   remove_run_containers                   remove the Triton containers of this run
#
# An environment is a file in tests/envs/gpu/, for example torch-2.8.txt: it pins every package, and its first line
# names the Python version. With TOOLCHAIN_FLAVOR=cpu the file comes from tests/envs/cpu/ instead (CPU builds, smaller).

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
flavor="${TOOLCHAIN_FLAVOR:-gpu}"

# The files of tests/envs/cpu/ add the PyTorch index for the CPU builds of torch. Like pip, uv then takes each pinned
# version from whichever index has it; by default it would look for a package only on the first index that knows it.
export UV_INDEX_STRATEGY=unsafe-best-match

# Temporary files of uv, build and the tests go to build/tmp, never to /tmp: unpacking torch and the ResNet-18 exports
# of the tests take several GB, and /tmp often sits on a small system partition shared with others.
export TMPDIR="$repo_root/build/tmp"
mkdir -p "$TMPDIR"

require_vars() {
    local name
    for name in "$@"; do
        if [[ -z "${!name:-}" ]]; then
            echo "set $name (no default: a run always says which versions it tested)" >&2
            exit 1
        fi
    done
}

toolchain_file() {
    echo "$repo_root/tests/envs/$flavor/$1.txt"
}

toolchain_python_version() {
    sed -n '1s/^# python //p' "$(toolchain_file "$1")"
}

toolchain_dir() {
    if [[ "$flavor" == "cpu" ]]; then
        echo "$repo_root/build/toolchains/cpu/$1"
    else
        echo "$repo_root/build/toolchains/$1"
    fi
}

toolchain_python() {
    tests/infra/make_venv.sh "$1" >&2
    echo "$(toolchain_dir "$1")/bin/python"
}

# One pytest run, stopped after DEEPBRIQ_MODEL_STEP_TIMEOUT seconds with SIGINT, so that the Triton fixture removes
# its container. The temporary data of the tests goes to the artefacts directory, not to /tmp (small on some hosts).
# Coverage is measured only when WITH_COVERAGE=1 (the unit run): a slice of tests gives a misleading figure.
run_pytest() {
    local step="$1" toolchain="$2" coverage_option="--no-cov"
    shift 2
    if [[ "${WITH_COVERAGE:-}" == "1" ]]; then coverage_option=""; fi
    echo "=== $step"
    DEEPBRIQ_MODEL_TOOLCHAIN="$toolchain" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" \
        timeout -s INT -k 120 "${DEEPBRIQ_MODEL_STEP_TIMEOUT:-5400}" \
        "$(toolchain_python "$toolchain")" -m pytest -p no:cacheprovider -q $coverage_option \
        --basetemp="$DEEPBRIQ_MODEL_ARTEFACTS/tmp/$step" \
        --junitxml="$DEEPBRIQ_MODEL_ARTEFACTS/junit-$step.xml" "$@"
    rm -rf "$DEEPBRIQ_MODEL_ARTEFACTS/tmp/$step"
}

# The label is set by tests/infra/triton.py from DEEPBRIQ_MODEL_RUN_ID.
remove_run_containers() {
    docker ps -aq --filter "label=deepbriq-model-tests=$DEEPBRIQ_MODEL_RUN_ID" | xargs -r docker rm -f > /dev/null 2>&1 || true
}
