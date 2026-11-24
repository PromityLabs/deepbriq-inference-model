#!/usr/bin/env bash
# Run the exported ONNX files on the CUDA device in one environment, and the unit tests that need a GPU.
#
# Usage: TOOLCHAIN=torch-2.8 DEEPBRIQ_MODEL_ARTEFACTS=<dir with the exports> tests/infra/run_onnx_cuda.sh
#
# Needs the artefacts of export_onnx.sh and a CUDA device. The tests that need only the CPU are run by run_onnx_local.sh and
# run_unit.sh; the Triton tests that need a GPU are run by run_onnx_triton.sh.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
require_vars TOOLCHAIN DEEPBRIQ_MODEL_ARTEFACTS
export DEEPBRIQ_MODEL_ARTEFACTS
mkdir -p "$DEEPBRIQ_MODEL_ARTEFACTS/tmp"

run_pytest "run-onnx-cuda-$TOOLCHAIN" "$TOOLCHAIN" -m "gpu and not e2e" tests/matrix/test_run_local.py tests/test_models
