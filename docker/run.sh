#!/usr/bin/env bash
# Run a command inside the project image, with the repository mounted read-only.
#
# Usage:
#   docker/run.sh --data DIR --outputs DIR [--gpus all|0|0,1] [--cpus N] -- command...
#
# Example:
#   docker/run.sh --data /path/to/data --outputs /path/to/outputs --gpus 0 --cpus 16 -- \
#       python scripts/train.py machine=example regime=c member=0
#
# The commit and a dirty flag are computed here, because the container has no git; runs that
# are not debug runs refuse to start from a tree with uncommitted changes. Inside the container
# the data and output folders are mounted at the same absolute paths as on the host, so the
# paths in configs/machine/*.yaml work unchanged.
set -euo pipefail

data="" outputs="" gpus="" cpus=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --data) data="$2"; shift 2 ;;
        --outputs) outputs="$2"; shift 2 ;;
        --gpus) gpus="$2"; shift 2 ;;
        --cpus) cpus="$2"; shift 2 ;;
        --) shift; break ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$data" && -n "$outputs" && $# -gt 0 ]] || { echo "--data, --outputs and a command are required." >&2; exit 2; }
data="$(cd "$data" && pwd)"
mkdir -p "$outputs"
outputs="$(cd "$outputs" && pwd)"

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"
commit="$(git rev-parse HEAD)"
dirty=false
[[ -z "$(git status --porcelain)" ]] || dirty=true
image="$(bash docker/image_tag.sh)"
docker image inspect "$image" > /dev/null || { echo "Missing image $image: run docker/build.sh first." >&2; exit 1; }

gpu_args=()
[[ -z "$gpus" ]] || gpu_args=(--gpus "\"device=$gpus\"")
[[ "$gpus" != "all" ]] || gpu_args=(--gpus all)
cpu_args=()
if [[ -n "$cpus" ]]; then
    # --cpus is a CPU quota: libraries still see every core, so thread counts are set too.
    cpu_args=(--cpus "$cpus" -e OMP_NUM_THREADS="$cpus" -e MKL_NUM_THREADS="$cpus")
fi

echo "commit=$commit dirty=$dirty image=$image command=$*"
docker run --rm \
    --user "$(id -u):$(id -g)" \
    --ipc=host \
    "${gpu_args[@]}" "${cpu_args[@]}" \
    -v "$repo_root:/repo:ro" \
    -v "$data:$data:ro" \
    -v "$outputs:$outputs:rw" \
    -e RETDX_GIT_COMMIT="$commit" \
    -e RETDX_GIT_DIRTY="$dirty" \
    -e RETDX_IMAGE_TAG="$image" \
    -e USER="$(id -un)" \
    -e HF_HOME="$outputs/hf_cache" \
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    "$image" "$@"
