#!/usr/bin/env bash
# Build the wheel and the sdist, check them, install the wheel into a clean virtual environment and run the
# unit tests against the installed wheel, not against src/.
#
# Usage: TOOLCHAIN=torch-2.8 tests/infra/check_wheel.sh
#   TOOLCHAIN  the environment (a file of tests/envs) that supplies torch, numpy and the test tools. The package itself
#              comes from the wheel only.
#
# Builds the environment when needed (tests/infra/make_venv.sh); needs network access for the build tools.
# Everything is written to build/wheel and recreated on every run.
set -euo pipefail

source "$(dirname "$0")/lib.sh"
require_vars TOOLCHAIN
toolchain="$TOOLCHAIN"
python_version="$(toolchain_python_version "$toolchain")"
work="$repo_root/build/wheel"

rm -rf "$work"
mkdir -p "$work"

# 1. build and check
uv build --quiet --out-dir "$work/dist" "$repo_root"
uvx twine@7.0.0 check "$work"/dist/*
# The documents that the README and the security policy refer to must travel with the sdist.
# The listing is read once: piping tar into grep -q kills tar with SIGPIPE, which pipefail reports as a failure.
sdist_listing="$(tar -tzf "$work"/dist/*.tar.gz)"
for document in README.md LICENSE NOTICE SECURITY.md FUTURE.md; do
    grep -q "/$document$" <<< "$sdist_listing" || { echo "the sdist lacks $document" >&2; exit 1; }
done

# 2. install the wheel alone into a clean environment; the toolchain's packages are added behind it
uv venv --quiet --python "$python_version" "$work/venv"
uv pip install --quiet --python "$work/venv/bin/python" --no-deps "$work"/dist/*.whl
toolchain_site="$("$(toolchain_python "$toolchain")" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "$toolchain_site" > "$work/venv/lib/python$python_version/site-packages/toolchain.pth"

# 3. the tests run from a copy without src/, so only the wheel can provide the package
mkdir -p "$work/run"
cp -r tests pyproject.toml "$work/run/"
cd "$work/run"
"$work/venv/bin/python" -c "
import deepbriq_inference_model
print('testing', deepbriq_inference_model.__file__)
assert deepbriq_inference_model.__file__.startswith('$work/venv/'), 'the package does not come from the installed wheel'
"
# The temporary data of the tests (several GB: the ResNet-18 exports) stays in build/, not in /tmp (small on some hosts).
"$work/venv/bin/python" -m pytest -p no:cacheprovider --no-cov -q -m unit --basetemp="$work/tmp" tests
