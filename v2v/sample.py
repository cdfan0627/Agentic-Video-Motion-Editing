import argparse
import gc
import json
import os
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
    "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
    "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)
MODEL_FILES = (
    "Wan-AI/Wan2.2-T2V-A14B:high_noise_model/diffusion_pytorch_model*.safetensors",
    "Wan-AI/Wan2.2-T2V-A14B:low_noise_model/diffusion_pytorch_model*.safetensors",
    "Wan-AI/Wan2.2-T2V-A14B:models_t5_umt5-xxl-enc-bf16.pth",
    "Wan-AI/Wan2.2-T2V-A14B:Wan2.1_VAE.pth",
)
LORA_TARGETS = ["self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "ffn.0", "ffn.2"]
LORA_RANK = 64
LORA_ALPHA = 64
CFG_SCALE = 3.0
STEPS = 50
SIGMA_SHIFT = 5.0
SWITCH_BOUNDARY = 0.875
FPS = 16


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render the edited video from the source video and its source and target point tracks "
                    "with our track-conditioned video-to-video model.")
    parser.add_argument("--source-video", required=True, help="832x480 source clip (49 frames at 16 fps)")
    parser.add_argument("--source-tracks", required=True, help="source_tracks_2d.npz")
    parser.add_argument("--target-tracks", required=True, help="target_tracks_2d.npz")
    parser.add_argument("--prompt-file", required=True, help="text file with the edit prompt")
    parser.add_argument("--output", required=True, help="output .mp4")
    parser.add_argument("--gwt-repo", default=str(ROOT / "third_party" / "Go-with-the-Track"),
                        help="pipeline code checkout (default: where setup_generator.sh puts it)")
    parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints" / "Go-with-the-Track"),
                        help="folder holding 480P/ and ckpt_wan/ (default: where setup_generator.sh puts it)")
    parser.add_argument("--lora-dir", default=str(ROOT / "checkpoints" / "lora"),
                        help="folder holding {high,low}_step<step>.safetensors (default: checkpoints/lora)")
    parser.add_argument("--step", type=int, default=1300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--offload", choices=("auto", "on", "off"), default="auto",
                        help="keep the models on the CPU between uses; auto offloads when less than "
                             "--offload-below-gib of GPU memory is free")
    parser.add_argument("--offload-below-gib", type=float, default=80.0)
    parser.add_argument("--metadata", help="optional JSON file for run statistics")
    return parser.parse_args()


def free_port():
    with socket.socket() as handle:
        handle.bind(("127.0.0.1", 0))
        return str(handle.getsockname()[1])


def single_process_group():
    if "RANK" in os.environ:
        return
    os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1", LOCAL_WORLD_SIZE="1",
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=free_port())


def main():
    args = parse_args()
    gwt = Path(args.gwt_repo).resolve()
    checkpoints = Path(args.checkpoints).resolve()
    lora_dir = Path(args.lora_dir).resolve()
    output = Path(args.output).resolve()
    prompt = Path(args.prompt_file).read_text().strip()
    assert prompt, "the prompt is empty"
    lora_files = {expert: lora_dir / f"{expert}_step{args.step:06d}.safetensors" for expert in ("high", "low")}
    for path in [*lora_files.values(), checkpoints / "480P" / "high.safetensors", checkpoints / "480P" / "low.safetensors"]:
        if not path.is_file():
            raise SystemExit(f"missing checkpoint: {path}")

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    single_process_group()
    sys.path[0:0] = [str(gwt), str(gwt / "DiffSynth-Studio")]

    import numpy as np
    import torch
    import torch.distributed as dist
    from diffsynth.models.utils import load_state_dict
    from diffsynth.pipelines.wan_video_new import ModelConfig, WanVideoUnit_PromptEmbedder
    from model_MyWanPipeline import MyWanVideoPipeline
    from peft import LoraConfig, inject_adapter_in_model
    from utils import save_video

    from dataset_v2v import build_sample
    from pipeline_v2v import allow_empty_tracks, keep_resident_models, make_resident, patch_pipeline_for_v2v

    class CachedPromptEmbedder(WanVideoUnit_PromptEmbedder):
        def __init__(self, contexts):
            super().__init__()
            self.contexts = contexts
            self.onload_model_names = ()

        def process(self, pipe, prompt, positive):
            return {"context": self.contexts[prompt].to(device=pipe.device)}

    @torch.inference_mode()
    def cache_prompts(pipe, prompts):
        embedders = [unit for unit in pipe.units if isinstance(unit, WanVideoUnit_PromptEmbedder)]
        assert len(embedders) == 1
        embedder = embedders[0]
        contexts = {}
        for text in dict.fromkeys(prompts):
            contexts[text] = embedder.process(pipe, text, positive=None)["context"].detach().cpu()
        pipe.units = [CachedPromptEmbedder(contexts) if unit is embedder else unit for unit in pipe.units]
        pipe.text_encoder = None
        pipe.prompter.text_encoder = None
        gc.collect()
        torch.cuda.empty_cache()

    def load_lora(pipe, path, expert):
        raw = load_state_dict(str(path), torch_dtype=torch.float32, device="cpu")
        state = {}
        for key, value in raw.items():
            if key.startswith("pipe."):
                key = key[5:]
            if expert == "low":
                key = key.replace("ref_emb", "ref_emb2").replace("dit.", "dit2.")
                key = key.replace("my_adapter.", "my_adapter2.")
            state[key] = value.to(torch.bfloat16)
        _, unexpected = pipe.load_state_dict(state, strict=False)
        assert unexpected == [], f"{expert}: {len(unexpected)} unexpected keys, e.g. {unexpected[:3]}"
        assert state, f"{expert}: nothing was loaded from {path}"
        print(f"[sample] {expert} LoRA: {len(state)} tensors from {path.name}", flush=True)

    def progress(timesteps):
        total = len(timesteps)
        for index, timestep in enumerate(timesteps, 1):
            print(f"[sample] step {index}/{total}", flush=True)
            yield timestep

    started = time.monotonic()
    keep_resident_models()
    torch.manual_seed(args.seed)
    device = torch.device(torch.cuda.current_device())
    print("[sample] loading the video-to-video model", flush=True)
    model_configs = [ModelConfig(model_id=item.split(":")[0], origin_file_pattern=item.split(":")[1], offload_device="cpu")
                     for item in MODEL_FILES]
    pipe = MyWanVideoPipeline.from_pretrained_wan(
        torch_dtype=torch.bfloat16, device="cpu", model_configs=model_configs, use_usp=False,
        local_model_path=str(checkpoints / "ckpt_wan") + os.sep, skip_download=True, vae_float32=True,
        adapter_track_id_embed_dim=156, adapter_patchified_dim=1536, adapter_dit_hidden_dim=5120,
    ).eval()
    pipe.load_trainable_checkpoints(str(checkpoints / "480P" / "high.safetensors"), torch_dtype=torch.bfloat16, device="cpu")
    pipe.load_trainable_checkpoints2(str(checkpoints / "480P" / "low.safetensors"), torch_dtype=torch.bfloat16, device="cpu")
    patch_pipeline_for_v2v(pipe)
    lora = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=LORA_TARGETS)
    pipe.dit = inject_adapter_in_model(lora, pipe.dit)
    pipe.dit2 = inject_adapter_in_model(lora, pipe.dit2)
    pipe.device = device

    free, _ = torch.cuda.mem_get_info()
    available_gib = (free + torch.cuda.memory_reserved()) / 2**30
    offload = args.offload == "on" or (args.offload == "auto" and available_gib < args.offload_below_gib)
    print(f"[sample] {available_gib:.1f} GiB free on the GPU; cpu offload {'on' if offload else 'off'}", flush=True)
    pipe.cpu_offload = offload
    pipe.enable_vram_management()

    if not offload:
        make_resident(pipe.text_encoder, device)
    cache_prompts(pipe, [prompt, NEGATIVE_PROMPT])
    allow_empty_tracks(pipe)
    if not offload:
        make_resident(pipe, device)
    pipe.requires_grad_(False)
    for expert in ("high", "low"):
        load_lora(pipe, lora_files[expert], expert)
    loaded = time.monotonic()

    data = build_sample(args.source_video, args.source_tracks, args.target_tracks, seed=args.seed)
    controls = int(data["vis_video"].shape[1])
    print(f"[sample] {controls} tracks condition the generation", flush=True)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        video = pipe(
            reference=data["reference"], uvz_video=data["uvz_video"],
            uvz_reference=data["uvz_reference"], uv_video_long=data["uv_video_long"],
            uv_reference_long=data["uv_reference_long"], vis_video=data["vis_video"],
            vis_reference=data["vis_reference"], instance_id=data["instance_id"],
            prompt=prompt, negative_prompt=NEGATIVE_PROMPT,
            seed=args.seed, tiled=True, height=data["H"], width=data["W"],
            num_frames=data["num_frames"], cfg_scale=CFG_SCALE,
            num_inference_steps=STEPS, sigma_shift=SIGMA_SHIFT, switch_DiT_boundary=SWITCH_BOUNDARY,
            progress_bar_cmd=progress)
    torch.cuda.synchronize()
    frames = np.stack([np.asarray(frame) for frame in video]).astype(np.uint8)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.stem + ".partial" + output.suffix)
    save_video(str(partial), frames, fps=FPS, quality=8)
    partial.replace(output)
    finished = time.monotonic()
    stats = {
        "output": str(output), "frames": int(frames.shape[0]), "height": int(frames.shape[1]),
        "width": int(frames.shape[2]), "fps": FPS, "tracks": controls, "cpu_offload": offload,
        "available_gib": round(available_gib, 2), "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "load_seconds": round(loaded - started, 1), "sample_seconds": round(finished - loaded, 1),
        "step": args.step, "seed": args.seed, "cfg_scale": CFG_SCALE, "num_inference_steps": STEPS,
        "sigma_shift": SIGMA_SHIFT, "switch_dit_boundary": SWITCH_BOUNDARY,
    }
    if args.metadata:
        Path(args.metadata).write_text(json.dumps(stats, indent=2) + "\n")
    print("[sample] done " + json.dumps(stats), flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
