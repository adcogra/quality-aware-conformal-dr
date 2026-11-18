#!/usr/bin/env bash
# Build the image tagged by docker/image_tag.sh, unless that tag already exists.
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
tag="$(bash "$repo_root/docker/image_tag.sh")"

if docker image inspect "$tag" > /dev/null 2>&1; then
    echo "Image already exists: $tag"
    exit 0
fi

# The build context holds only what the image needs, never data or outputs.
context="$(mktemp -d)"
trap 'rm -rf "$context"' EXIT
mkdir -p "$context/packages/retdeg"
cp "$repo_root/pyproject.toml" "$repo_root/uv.lock" "$context/"
cp "$repo_root/packages/retdeg/pyproject.toml" "$context/packages/retdeg/"

docker build -t "$tag" -f "$repo_root/docker/Dockerfile" "$context"
echo "Built: $tag"
