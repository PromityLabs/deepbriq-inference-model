#!/usr/bin/env bash
# Unit tests of one toolchain, with a coverage report (no gate). Needs no Docker or GPU; torchvision downloads the
# pretrained ResNet-18 weights on first use.
#
# Usage: TOOLCHAIN=torch-2.8 DEEPBRIQ_MODEL_ARTEFACTS=<working dir> tests/infra/run_unit.sh
#
# Writes <artefacts>/junit-unit-<toolchain>.xml.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
require_vars TOOLCHAIN DEEPBRIQ_MODEL_ARTEFACTS
export DEEPBRIQ_MODEL_ARTEFACTS
mkdir -p "$DEEPBRIQ_MODEL_ARTEFACTS/tmp"

WITH_COVERAGE=1 COVERAGE_FILE="$DEEPBRIQ_MODEL_ARTEFACTS/.coverage-unit-$TOOLCHAIN" \
    run_pytest "unit-$TOOLCHAIN" "$TOOLCHAIN" -m unit \
    --cov-branch --cov-report=term
