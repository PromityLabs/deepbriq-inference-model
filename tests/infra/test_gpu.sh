#!/usr/bin/env bash
# Run the tests that need a GPU and Docker, for every environment of tests/envs/gpu/ and every Triton release below:
# the export of the matrix models from CUDA with every torch, the run of every export on the GPU with every
# environment, and every export served by every Triton release and called from every environment. A file named
# torch-* is a torch to test; every file is an ONNX Runtime and a Triton client to test. GitHub Actions has no GPU,
# so this runs elsewhere (Jenkins, a developer's machine).
#
# Usage: tests/infra/test_gpu.sh          (no options; where the user is not in the docker group:
#                                          sg docker -c tests/infra/test_gpu.sh)
# Builds the environments in build/toolchains/ (6 to 7 GB each) and writes the results to build/matrix-gpu/, which is
# emptied first. Docker pulls a missing Triton image (about 15 GB each). Stops at the first failing step.
set -euo pipefail
cd "$(dirname "$0")/../.."

# The Triton releases under test: the oldest tried, the release of the Triton client floor (tritonclient 2.69), and
# the newest.
triton_tags="25.06-py3 26.05-py3 26.11-py3"

export TOOLCHAIN_FLAVOR=gpu
export DEEPBRIQ_MODEL_ARTEFACTS="$PWD/build/matrix-gpu"
rm -rf "$DEEPBRIQ_MODEL_ARTEFACTS"
torches=$(basename -s .txt tests/envs/gpu/torch-*.txt)
environments=$(basename -s .txt tests/envs/gpu/*.txt)

for toolchain in $torches; do TOOLCHAIN=$toolchain tests/infra/export_onnx.sh; done
for toolchain in $environments; do TOOLCHAIN=$toolchain tests/infra/run_onnx_cuda.sh; done
for tag in $triton_tags; do
    for toolchain in $environments; do TRITON=$tag TOOLCHAIN=$toolchain tests/infra/run_onnx_triton.sh; done
done
echo "test_gpu: all steps passed"
