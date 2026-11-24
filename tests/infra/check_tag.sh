#!/usr/bin/env bash
# Check that a release tag names the version of the package: the tag "v1.2.0" is correct when
# src/deepbriq_inference_model/__init__.py says __version__ = "1.2.0". A release with another tag would publish files whose
# version does not match the tag that people see.
#
# Usage: tests/infra/check_tag.sh <tag>
# Called by the publish job of .github/workflows/ci.yml.
set -euo pipefail

source "$(dirname "$0")/lib.sh"
tag="${1:?usage: check_tag.sh <tag>}"

version="$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$repo_root/src/deepbriq_inference_model/__init__.py")"
if [[ -z "$version" ]]; then
    echo "found no __version__ in src/deepbriq_inference_model/__init__.py" >&2
    exit 1
fi

if [[ "$tag" != "v$version" ]]; then
    echo "the tag is $tag, but the package version is $version: tag the release v$version" >&2
    exit 1
fi
echo "tag $tag matches version $version"
