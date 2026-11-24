#!/usr/bin/env bash
# Look up the frozen packages of one test environment in the advisory database (pip-audit) and list known advisories.
#
# Usage: tests/infra/check_dependencies.sh <environment>     (a file of tests/envs/gpu/, for example torch-latest)
# Exit status 1 when an advisory is found. The GitHub workflow and the Jenkinsfile run it on the newest environment
# and do not stop on it: an advisory in a dependency is worth seeing, but it is not a fault of the change under test. The older
# environments pin old releases on purpose (they are the versions under test) and are not audited.
# Needs network access to the advisory service.
set -euo pipefail

environment="${1:?usage: check_dependencies.sh <environment>}"
repo_root="$(cd "$(dirname "$0")/../.." && pwd)"

uvx pip-audit@2.10.1 --no-deps --disable-pip --desc off -r "$repo_root/tests/envs/gpu/$environment.txt"
