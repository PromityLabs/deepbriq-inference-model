#!/usr/bin/env bash
# Free disk space on a GitHub-hosted runner before a job builds a test environment (about 1 GB with the CPU builds of
# torch and ONNX Runtime) and runs the tests (several GB of temporary data per unit run: the ResNet-18 exports).
#
# Usage: tests/infra/free_disk.sh
#
# Removes software of the runner image that no test of this package uses. Needs sudo without a password, which the
# hosted runners have. A directory that the image does not have is skipped. Prints the free space before and after.
set -euo pipefail

df -h /
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /usr/local/.ghcup /opt/hostedtoolcache/CodeQL
df -h /
