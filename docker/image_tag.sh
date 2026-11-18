#!/usr/bin/env bash
# Print the image tag: retdx:<12 hex of sha256(uv.lock)>-<8 hex of sha256(docker/Dockerfile)>.
#
# Usage: docker/image_tag.sh            (working tree)
#        docker/image_tag.sh <git-ref>  (files as committed at that ref)
# The lock fixes the Python environment and the Dockerfile the rest of the image, so a
# change in either gives a new tag.
set -euo pipefail
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"
if [[ $# -ge 1 ]]; then
    lock="$(git show "$1:uv.lock" | sha256sum | cut -c1-12)"
    dockerfile="$(git show "$1:docker/Dockerfile" | sha256sum | cut -c1-8)"
else
    lock="$(sha256sum uv.lock | cut -c1-12)"
    dockerfile="$(sha256sum docker/Dockerfile | cut -c1-8)"
fi
echo "retdx:${lock}-${dockerfile}"
