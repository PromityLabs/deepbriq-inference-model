#!/usr/bin/env bash
# Run the exported ONNX files on the CPU in one environment.
#
# Usage: TOOLCHAIN=torch-2.8 DEEPBRIQ_MODEL_ARTEFACTS=<dir with the exports> tests/infra/run_onnx_local.sh
#
# Needs the artefacts of export_onnx.sh. The ONNX Runtime that runs them is the one the environment pins.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
require_vars TOOLCHAIN DEEPBRIQ_MODEL_ARTEFACTS
export DEEPBRIQ_MODEL_ARTEFACTS
mkdir -p "$DEEPBRIQ_MODEL_ARTEFACTS/tmp"

run_pytest "run-onnx-local-$TOOLCHAIN" "$TOOLCHAIN" -m "run and not gpu" tests/matrix/test_run_local.py
