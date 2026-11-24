#!/usr/bin/env bash
# Run on this machine the tests that GitHub Actions runs (no GPU, no Docker), for every environment of tests/envs/cpu/:
# the unit tests with every torch, the export of the matrix models with every torch, and the run of every export with
# the ONNX Runtime of every environment. A file named torch-* is a torch to test; every file is an ONNX Runtime to test.
#
# Usage: tests/infra/test_cpu.sh          (no options)
# Builds the environments in build/toolchains/cpu/ (about 1 GB each) and writes the results to build/matrix-cpu/,
# which is emptied first. Stops at the first failing step.
set -euo pipefail
cd "$(dirname "$0")/../.."

export TOOLCHAIN_FLAVOR=cpu
export DEEPBRIQ_MODEL_ARTEFACTS="$PWD/build/matrix-cpu"
rm -rf "$DEEPBRIQ_MODEL_ARTEFACTS"
torches=$(basename -s .txt tests/envs/cpu/torch-*.txt)
environments=$(basename -s .txt tests/envs/cpu/*.txt)

for toolchain in $torches; do TOOLCHAIN=$toolchain tests/infra/run_unit.sh; done
for toolchain in $torches; do TOOLCHAIN=$toolchain tests/infra/export_onnx.sh; done
for toolchain in $environments; do TOOLCHAIN=$toolchain tests/infra/run_onnx_local.sh; done
echo "test_cpu: all steps passed"
