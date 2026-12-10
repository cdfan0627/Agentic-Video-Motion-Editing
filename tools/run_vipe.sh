#!/bin/bash
set -euo pipefail
if [ $# -lt 2 ]; then
    echo "usage: bash run_vipe.sh <video.mp4> <out_dir> [extra Hydra overrides]" >&2
    exit 2
fi
VIDEO=$(realpath "$1"); OUT=$(realpath -m "$2"); shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
export HF_HUB_CACHE="{{tools.model_cache}}/huggingface/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="{{tools.model_cache}}/torch" DEPTHPRO2_CHECKPOINT_DIR="{{tools.model_cache}}/torch/hub/checkpoints"
export CUDA_HOME="{{tools.cuda_home}}" RAY_USAGE_STATS_ENABLED=0
mkdir -p "$OUT/tmp"; export TMPDIR="$OUT/tmp"
cd "$OUT"
"{{tools.vipe_python}}" "{{tools.vipe}}/run.py" pipeline=default streams=raw_mp4_stream streams.base_path="$VIDEO" \
    pipeline.slam.keyframe_depth=depthpro2-h pipeline.post.depth_align_model=adaptive_unidepth-l_depthpro2-h \
    pipeline.output.path="$OUT/raw" pipeline.output.save_artifacts=true pipeline.output.save_viz=false \
    hydra.run.dir="$OUT/hydra" "$@"
"{{tools.vipe_python}}" "$HERE/vipe_export.py" "$OUT/raw" "$OUT/vipe.npz"
