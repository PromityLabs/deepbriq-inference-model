#!/usr/bin/env bash
# Serve the exported ONNX files with one Triton version and call them over HTTP and gRPC.
#
# Usage: TOOLCHAIN=torch-2.8 TRITON=26.05-py3 DEEPBRIQ_MODEL_ARTEFACTS=<dir with the exports> tests/infra/run_onnx_triton.sh
#
# TOOLCHAIN is the environment of the client that calls Triton.
# Needs the artefacts of export_onnx.sh and Docker (where the user is not in the docker group: sg docker -c "...");
# Docker pulls a missing Triton image. Writes the results of the cells into <artefacts>/results/.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
require_vars TOOLCHAIN TRITON DEEPBRIQ_MODEL_ARTEFACTS
export DEEPBRIQ_MODEL_ARTEFACTS
export DEEPBRIQ_MODEL_TRITON_TAG="$TRITON"
mkdir -p "$DEEPBRIQ_MODEL_ARTEFACTS/tmp"

export DEEPBRIQ_MODEL_RUN_ID="triton-$$-$(date +%s)"
trap remove_run_containers EXIT
trap 'exit 130' INT TERM

run_pytest "run-onnx-triton-$TRITON" "$TOOLCHAIN" -m e2e tests/matrix/test_run_triton.py
