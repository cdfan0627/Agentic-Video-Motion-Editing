#!/bin/bash
set -euo pipefail
if [ $# -lt 2 ]; then
    echo "usage: bash run_depthpro2.sh <video.mp4 | image | folder> <out_dir> [depth-pro-2 predict options]" >&2
    exit 2
fi
IN=$(realpath "$1"); OUT=$(realpath -m "$2"); shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
export HF_HUB_CACHE="{{tools.model_cache}}/huggingface/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="{{tools.model_cache}}/torch" DEPTHPRO2_CHECKPOINT_DIR="{{tools.model_cache}}/torch/hub/checkpoints"
export CUDA_HOME="{{tools.cuda_home}}" RAY_USAGE_STATS_ENABLED=0
mkdir -p "$OUT/tmp"; export TMPDIR="$OUT/tmp"
"$(dirname "{{tools.vipe_python}}")/depth-pro-2" predict -i "$IN" -o "$OUT/raw" -m depthpro2-h --save-npz "$@"
"{{tools.vipe_python}}" "$HERE/depthpro2_export.py" "$OUT/raw" "$OUT/depthpro2.npz"
