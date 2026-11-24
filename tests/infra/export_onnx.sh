#!/usr/bin/env bash
# Export the catalogue models to ONNX in one environment.
#
# Usage: TOOLCHAIN=torch-2.8 DEEPBRIQ_MODEL_ARTEFACTS=<working dir> tests/infra/export_onnx.sh
#
# Runs in the environment tests/envs/<flavour>/$TOOLCHAIN.txt and writes the exported files and their descriptors into
# <artefacts>/$TOOLCHAIN/. Every catalogue model is exported in every export mode (ONNX and TorchScript). With the
# CPU flavour (TOOLCHAIN_FLAVOR=cpu) the models are on the CPU while they are exported; with the GPU flavour (the
# default) they are on CUDA, which needs a CUDA device.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
require_vars TOOLCHAIN DEEPBRIQ_MODEL_ARTEFACTS
export DEEPBRIQ_MODEL_ARTEFACTS
mkdir -p "$DEEPBRIQ_MODEL_ARTEFACTS/tmp"

selection="export and gpu"
if [[ "$flavor" == "cpu" ]]; then selection="export and not gpu"; fi

run_pytest "export-onnx-$TOOLCHAIN" "$TOOLCHAIN" -m "$selection" tests/matrix/test_export.py
