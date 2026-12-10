from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from .common import log, read_json, run_process, write_json
from .config import V2V, resolve
from .media import render_generation


def generator_command(config: dict, run_dir: Path, generation: Path, seed: int) -> list[str]:
    settings = config["generator"]
    workspace = run_dir / "workspace"
    return [str(resolve(settings["python"])), str(V2V / "sample.py"),
            "--source-video", str(run_dir / "input" / "video.mp4"),
            "--source-tracks", str(workspace / "source_track" / "source_tracks_2d.npz"),
            "--target-tracks", str(workspace / "target_track" / "target_tracks_2d.npz"),
            "--prompt-file", str(run_dir / "input" / "prompt.txt"),
            "--output", str(generation / "generated.mp4"),
            "--gwt-repo", str(resolve(settings["gwt_repo"])),
            "--checkpoints", str(resolve(settings["checkpoints"])),
            "--lora-dir", str(resolve(settings["lora_dir"])),
            "--step", str(settings.get("step", 1300)),
            "--seed", str(seed),
            "--offload", str(settings.get("offload", "auto")),
            "--offload-below-gib", str(settings.get("offload_below_gib", 80)),
            "--metadata", str(generation / "sample.json")]


def generate(run_dir: Path, config: dict, seed: int = 0) -> dict:
    generation = run_dir / "generation"
    if generation.exists():
        shutil.rmtree(generation)
    generation.mkdir(parents=True)
    command = generator_command(config, run_dir, generation, seed)
    environment = dict(os.environ, PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    log(f"{run_dir.name}: the video-to-video model renders the edited video (log: {generation / 'generation.log'})")
    started = time.time()
    code = run_process(command, generation / "generation.log", config["generator"].get("timeout_sec"), environment)
    record: dict = {"exit_code": code, "seconds": round(time.time() - started, 1), "command": command,
                    "generated": None}
    output = generation / "generated.mp4"
    if code == 0 and output.is_file():
        render_generation(run_dir, output, generation / "comparison.mp4", generation / "target_overlay.mp4")
        record |= read_json(generation / "sample.json")
        record.update(generated=str(output), comparison=str(generation / "comparison.mp4"),
                      target_overlay=str(generation / "target_overlay.mp4"))
        log(f"{run_dir.name}: wrote {output}")
    else:
        log(f"{run_dir.name}: generation failed with exit code {code}; see {generation / 'generation.log'}")
    write_json(generation / "generation.json", record)
    return record
