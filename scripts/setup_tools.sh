#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

SAM3_COMMIT=8f0b7f4d4e7eda2ed606ebde6702c93359ad01da
ALLTRACKER_COMMIT=e7553135e7b361590dbccd10e2b274b024f41cd6
VIPE_COMMIT=d48641590f1431963d7b5363b7acf7dcbea6ab4d
DEPTHPRO2_COMMIT=aa389cbb0b74341664ed663a0966c859905cd6c0
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
WARMUP_VIDEO=${1:-}
CONSTRAINTS="$ROOT/scripts/constraints"

if ! "$CUDA_HOME/bin/nvcc" --version 2>/dev/null | grep -q "release 12\."; then
    echo "ViPE's CUDA extension must be built with the CUDA 12.8 toolkit, but CUDA_HOME=$CUDA_HOME has no CUDA 12 nvcc." >&2
    echo "Run: CUDA_HOME=/path/to/cuda-12.8 bash scripts/setup_tools.sh, and set the same path as cuda_home under [tools] in configs/default.toml." >&2
    exit 1
fi

clone https://github.com/facebookresearch/sam3.git "$THIRD/sam3" "$SAM3_COMMIT"
clone https://github.com/aharley/alltracker.git "$THIRD/alltracker" "$ALLTRACKER_COMMIT"
clone https://github.com/nv-tlabs/vipe.git "$THIRD/vipe" "$VIPE_COMMIT"
clone https://github.com/apple-aiml-research/ml-depth-pro-2.git "$THIRD/ml-depth-pro-2" "$DEPTHPRO2_COMMIT"

TOOLS="$ENVS/tools"
conda_env "$TOOLS" python=3.12
"$TOOLS/bin/python" -m pip install --upgrade pip
"$TOOLS/bin/python" -m pip install torch==2.11.0 torchvision==0.26.0 --index-url "$TORCH_INDEX"
"$TOOLS/bin/python" -m pip install --no-deps -e "$THIRD/sam3"
"$TOOLS/bin/python" -m pip install -c "$CONSTRAINTS/tools.txt" "timm>=1.0.17" numpy tqdm ftfy==6.1.1 regex "iopath>=0.1.10" typing_extensions \
    huggingface_hub einops matplotlib pillow opencv-python pandas pycocotools psutil safetensors

VIPE="$ENVS/vipe"
if [ ! -x "$VIPE/bin/python" ]; then
    "$TOOLS/bin/python" -m venv --system-site-packages "$VIPE"
fi
export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH" MAX_JOBS=${MAX_JOBS:-8}
"$VIPE/bin/python" -m pip install --upgrade pip
"$VIPE/bin/python" -m pip install -c "$CONSTRAINTS/vipe.txt" torch torchvision click einops gdown gtsam-develop huggingface_hub hydra-core \
    "imageio[ffmpeg]" kornia matplotlib ninja numpy omegaconf "opencv-python<5" "OpenEXR<3.3.0" "pydantic>=2,<3" \
    pillow python-pycg ray rerun-sdk safetensors scipy timm tqdm "transformers>=4,<5" viser "setuptools>=77" wheel
"$VIPE/bin/python" -m pip install --no-build-isolation --no-deps -e "$THIRD/vipe"
"$VIPE/bin/python" -m pip install --no-deps -e "$THIRD/ml-depth-pro-2"
"$VIPE/bin/python" -m pip install -c "$CONSTRAINTS/vipe.txt" av pillow-heif
"$VIPE/bin/python" -c "import torch, vipe, vipe_ext, depth_pro_2; print('vipe ok, torch', torch.__version__)"

"$TOOLS/bin/hf" download facebook/sam3.1 sam3.1_multiplex.pt --local-dir "$CKPT/sam3.1"
fetch https://huggingface.co/aharley/alltracker/resolve/main/alltracker.pth "$CKPT/alltracker/alltracker.pth"

CACHE="$CKPT/model_cache"
for name in depthpro2-h-eivtm5w7m5.pt depthpro2-fov-ew55zg4kq7.pt depthpro2-l-tegstu7fim.pt; do
    fetch "https://ml-site.cdn-apple.com/models/depth-pro-2/$name" "$CACHE/torch/hub/checkpoints/$name"
done

WORK=$(mktemp -d)
if [ -z "$WARMUP_VIDEO" ]; then
    WARMUP_VIDEO=$(ls "$ROOT"/examples/*/video.mp4 2>/dev/null | head -n 1 || true)
fi
if [ -z "$WARMUP_VIDEO" ]; then
    WARMUP_VIDEO="$WORK/warmup.mp4"
    ffmpeg -v error -y -f lavfi -i "testsrc2=size=832x480:rate=16" -frames:v 49 -pix_fmt yuv420p "$WARMUP_VIDEO"
fi
export HF_HUB_CACHE="$CACHE/huggingface/hub" TORCH_HOME="$CACHE/torch" \
    DEPTHPRO2_CHECKPOINT_DIR="$CACHE/torch/hub/checkpoints" RAY_USAGE_STATS_ENABLED=0 TMPDIR="$WORK"
(
    cd "$WORK"
    "$VIPE/bin/python" "$THIRD/vipe/run.py" pipeline=default streams=raw_mp4_stream streams.base_path="$WARMUP_VIDEO" \
        pipeline.slam.keyframe_depth=depthpro2-h pipeline.post.depth_align_model=adaptive_unidepth-l_depthpro2-h \
        pipeline.output.path="$WORK/raw" pipeline.output.save_artifacts=true pipeline.output.save_viz=false \
        hydra.run.dir="$WORK/hydra"
    "$VIPE/bin/depth-pro-2" predict -i "$WARMUP_VIDEO" -o "$WORK/depthpro2" -m depthpro2-h --save-npz
)
rm -rf "$WORK"
echo "tools are ready; model cache in $CACHE"
