#!/usr/bin/env bash
# Static analysis for security faults: ruff with the bandit rules ("S") and bandit itself.
#
# Usage: tests/infra/check_static.sh [path ...]     (default: src)
# Exit status 0 when both tools find nothing, 1 otherwise. uvx runs the pinned version of each tool.
# A finding that is accepted on purpose carries a "# nosec" comment with its reason, next to the code.
set -uo pipefail

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
paths=("${@:-$repo_root/src}")
status=0
uvx ruff@0.17.6 check --no-cache --select S "${paths[@]}" || status=1
uvx bandit@1.9.4 --quiet --recursive --severity-level low --confidence-level low "${paths[@]}" || status=1
exit "$status"
