#!/usr/bin/env bash
# Create the virtual environment of one test environment from its file in tests/envs/, or bring it up to date.
#
# Usage: tests/infra/make_venv.sh <environment>
#   <environment>  the name of a file in tests/envs/gpu/ (the CUDA builds of torch and ONNX Runtime, 6 to 7 GB) or, with
#                  TOOLCHAIN_FLAVOR=cpu, in tests/envs/cpu/ (CPU-only builds, about 1 GB), for example torch-2.8. The file
#                  pins every package, and its first line, "# python 3.12", names the Python version.
#
# The environment is build/toolchains/<environment> (cpu flavour: build/toolchains/cpu/<environment>). uv makes it hold
# exactly the packages of the file ("uv pip sync"); it downloads the Python version when the machine lacks it, and
# creates the environment anew when its Python version differs from the file. The package is installed in it in
# editable mode, without dependencies. To move an environment to newer releases, install the new packages into a fresh
# environment and write its "uv pip freeze --exclude-editable" below the first lines of the file.
set -euo pipefail
source "$(dirname "$0")/lib.sh"

environment="${1:?usage: make_venv.sh <environment>}"
file="$(toolchain_file "$environment")"
venv_dir="$(toolchain_dir "$environment")"
python_version="$(toolchain_python_version "$environment")"

venv_version="$(sed -n 's/^version_info = //p' "$venv_dir/pyvenv.cfg" 2> /dev/null || true)"
if [[ "$venv_version" != "$python_version".* ]]; then
    if [[ -e "$venv_dir" && ! -f "$venv_dir/pyvenv.cfg" ]]; then
        echo "refusing to remove $venv_dir: it is not a virtual environment" >&2
        exit 1
    fi
    uv venv --quiet --clear --python "$python_version" "$venv_dir"
fi
uv pip sync --quiet --python "$venv_dir/bin/python" "$file"
uv pip install --quiet --python "$venv_dir/bin/python" --no-deps -e "$repo_root"
echo "environment $environment is current in $venv_dir"
