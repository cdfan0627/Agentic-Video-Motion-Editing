#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

GWT_COMMIT=e9cf3aaa16084081b3f6586a60e4f2867fbbdf9b
LORA_REPO=${LORA_REPO:-fansam39/agentic-motion-editing}
LORA_STEP=001300

clone https://github.com/Eyeline-Labs/Go-with-the-Track.git "$THIRD/Go-with-the-Track" "$GWT_COMMIT"
GEN="$ENVS/generator"
CONSTRAINTS="$ROOT/scripts/constraints/generator.txt"
conda_env "$GEN" python=3.10
"$GEN/bin/python" -m pip install --upgrade pip setuptools wheel
(cd "$THIRD/Go-with-the-Track" && "$GEN/bin/python" -m pip install -c "$CONSTRAINTS" -e . --no-build-isolation)
"$GEN/bin/python" -m pip install -c "$CONSTRAINTS" "huggingface_hub>=0.34,<1"

HF_XET_HIGH_PERFORMANCE=1 "$GEN/bin/hf" download Eyeline-Labs/Go-with-the-Track \
    --local-dir "$CKPT/Go-with-the-Track" \
    --include "480P/*" \
    "ckpt_wan/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth" \
    "ckpt_wan/Wan-AI/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth" \
    "ckpt_wan/Wan-AI/Wan2.1-T2V-1.3B/google/*" \
    "ckpt_wan/Wan-AI/Wan2.2-T2V-A14B/*"

"$GEN/bin/hf" download "$LORA_REPO" "high_step$LORA_STEP.safetensors" "low_step$LORA_STEP.safetensors" \
    --local-dir "$CKPT/lora"
for expert in high low; do
    if [ ! -s "$CKPT/lora/${expert}_step$LORA_STEP.safetensors" ]; then
        echo "missing $CKPT/lora/${expert}_step$LORA_STEP.safetensors after the download from $LORA_REPO" >&2
        exit 1
    fi
done
"$GEN/bin/python" - "$THIRD/Go-with-the-Track" "$ROOT/v2v" <<'PY'
import sys
sys.path[0:0] = [sys.argv[1], sys.argv[1] + "/DiffSynth-Studio", sys.argv[2]]
import torch
from diffsynth.models.utils import load_state_dict
from diffsynth.pipelines.wan_video_new import ModelConfig, WanVideoUnit_PromptEmbedder
from model_MyWanPipeline import MyWanVideoPipeline
from peft import LoraConfig, inject_adapter_in_model
from utils import save_video
from dataset_v2v import build_sample
from pipeline_v2v import patch_pipeline_for_v2v
print("generator ok, torch", torch.__version__)
PY
echo "generator is ready"
