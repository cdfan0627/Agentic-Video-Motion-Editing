from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .common import log, make_readonly, render, video_info, write_json
from .config import CHECKER, PROMPTS, TOOLS, existing, python_prefixes, resolve
from .media import HINT_COLORS, render_track_previews
from .session import run_agent

CHECK_TRACKS = CHECKER / "check_tracks.py"
HINT_TOLERANCE_PX = 3.0
TOOL_FILES = {"run_vipe.sh", "run_depthpro2.sh", "vipe_export.py", "depthpro2_export.py", "README.md"}


def tools_context(config: dict) -> dict:
    tools = config["tools"]
    return {
        "python": str(resolve(tools["python"])),
        "sam3": str(resolve(tools["sam3_repo"])),
        "sam3_checkpoint": str(resolve(tools["sam3_checkpoint"])),
        "alltracker": str(resolve(tools["alltracker_repo"])),
        "alltracker_checkpoint": str(resolve(tools["alltracker_checkpoint"])),
        "vipe": str(resolve(tools["vipe_repo"])),
        "vipe_python": str(resolve(tools["vipe_python"])),
        "model_cache": str(resolve(tools["model_cache"])),
        "cuda_home": str(resolve(tools.get("cuda_home", "/usr/local/cuda-12.8"))),
    }


def toolset(config: dict) -> dict:
    tools = config["tools"]
    python = str(resolve(tools["python"]))
    vipe_python = str(resolve(tools["vipe_python"]))
    read_only = [*python_prefixes(python), resolve(tools["sam3_repo"]), resolve(tools["sam3_checkpoint"]).parent,
                 resolve(tools["alltracker_repo"]), resolve(tools["alltracker_checkpoint"]).parent,
                 resolve(tools["vipe_repo"]), resolve(tools["model_cache"]),
                 resolve(tools.get("cuda_home", "/usr/local/cuda-12.8")), CHECKER,
                 *(python_prefixes(vipe_python) if Path(vipe_python).exists() else ()),
                 *[resolve(path) for path in tools.get("read_only", [])]]
    return {"python": python, "path": [str(Path(python).parent)], "ro": existing(read_only),
            "env": dict(tools.get("env", {}))}


def write_hints(hints: dict, run_dir: Path) -> tuple[Path, Path]:
    cleaned = [{"id": h["id"], "label": h.get("label") or f"hint_{index + 1}",
                **({"note": h["note"]} if h.get("note") else {}),
                "targets": sorted(({key: t[key] for key in ("frame", "x", "y")} for t in h["targets"]),
                                  key=lambda t: t["frame"])}
               for index, h in enumerate(hints["hints"]) if h.get("targets")]
    if not cleaned:
        raise ValueError("the hints contain no positions")
    path = run_dir / "input" / "hints.json"
    coordinates = hints.get("coordinates", "original video pixels; x right, y down; (0, 0) is the top-left corner "
                                           "of the top-left pixel")
    path.write_text(json.dumps({"coordinates": coordinates, "hints": cleaned}, indent=2) + "\n")
    image_path = run_dir / "input" / "hints.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(run_dir / "input" / "video.mp4"), "-frames:v", "1",
                    str(image_path)], check=True)
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for index, hint in enumerate(cleaned):
        tone, points = HINT_COLORS[index % len(HINT_COLORS)], hint["targets"]
        if len(points) > 1:
            draw.line([(t["x"], t["y"]) for t in points], fill=tone, width=1)
        for t in points:
            x, y = t["x"], t["y"]
            draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=tone, outline=(255, 255, 255))
            draw.text((x + 7, y - 12), f"{hint['id']} f{t['frame']}", fill=(255, 255, 255), font=font,
                      stroke_width=2, stroke_fill=(0, 0, 0))
    image.save(image_path)
    return path, image_path


def context_video_fields(video: Path, context: dict) -> None:
    context["context_video"] = video_info(video)
    context["paths"]["context_video"] = video
    note = video.with_name("context.txt")
    context["context_video_note"] = f"\n`{note}` notes what to take from it." if note.is_file() else ""


def copy_tools(config: dict, destination: Path, context: dict) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for path in TOOLS.iterdir():
        if path.name not in TOOL_FILES:
            continue
        text = render(path.read_text(encoding="utf-8"), context)
        (destination / path.name).write_text(text, encoding="utf-8")
        if path.suffix == ".sh":
            (destination / path.name).chmod(0o755)


def prepare_run(run_dir: Path, config: dict, video: Path, prompt: str, hints: dict | None = None,
                context_video: Path | None = None, context_note: str | None = None) -> dict:
    for name in ("input", "task", "workspace/tmp", "session", "logs", "results"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(video, run_dir / "input" / "video.mp4")
    (run_dir / "input" / "prompt.txt").write_text(prompt.strip() + "\n", encoding="utf-8")
    workspace = run_dir / "workspace"
    video_path = run_dir / "input" / "video.mp4"
    tools = tools_context(config)
    context = {
        "video": video_info(video_path),
        "tools": tools,
        "paths": {
            "video": video_path,
            "prompt": run_dir / "input" / "prompt.txt",
            "task": run_dir / "task",
            "tools": run_dir / "task" / "tools",
            "workspace": workspace,
            "source": workspace / "source_track",
            "target": workspace / "target_track",
            "checker": shlex.join([str(CHECK_TRACKS), "--workspace", str(workspace), "--video", str(video_path)]),
        },
    }
    template = (PROMPTS / "TASK.md").read_text(encoding="utf-8")
    if hints:
        hints_path, hints_image = write_hints(hints, run_dir)
        context["paths"] |= {"hints": hints_path, "hints_image": hints_image,
                             "checker": context["paths"]["checker"] + " --hints " + shlex.quote(str(hints_path))}
        context["hints"] = {"tolerance_px": f"{HINT_TOLERANCE_PX:g}"}
        context["video"]["frames_minus_one"] = context["video"]["frames"] - 1
        template = template.rstrip("\n") + "\n" + (PROMPTS / "HINTS.md").read_text(encoding="utf-8")
    if context_video:
        shutil.copyfile(context_video, run_dir / "input" / "context.mp4")
        if context_note and context_note.strip():
            (run_dir / "input" / "context.txt").write_text(context_note.strip() + "\n", encoding="utf-8")
        context_video_fields(run_dir / "input" / "context.mp4", context)
        template = template.rstrip("\n") + "\n" + (PROMPTS / "CONTEXT.md").read_text(encoding="utf-8")
    (run_dir / "task" / "TASK.md").write_text(render(template, context), encoding="utf-8")
    (run_dir / "task" / "track-format.md").write_text((PROMPTS / "track-format.md").read_text(encoding="utf-8"),
                                                       encoding="utf-8")
    copy_tools(config, run_dir / "task" / "tools", {"tools": tools, "paths": context["paths"]})
    make_readonly(run_dir / "input")
    return context


def check_tracks(run_dir: Path, config: dict, workspace: Path, hints: Path | None, tag: str = "") -> dict:
    command = [str(resolve(config["tools"]["python"])), str(CHECK_TRACKS), "--workspace", str(workspace),
               "--video", str(run_dir / "input" / "video.mp4"), "--json", str(run_dir / "results" / f"check{tag}.json")]
    if hints is not None:
        command += ["--hints", str(hints)]
    result = subprocess.run(command, capture_output=True, text=True)
    (run_dir / "logs" / f"check{tag}.log").write_text(result.stdout + result.stderr)
    return {"check_passed": result.returncode == 0, "check_log": str(run_dir / "logs" / f"check{tag}.log")}


def run_tracks(run_dir: Path, job: dict, config: dict, video: Path, prompt: str, hints: dict | None = None,
               context_video: Path | None = None, context_note: str | None = None) -> dict:
    context = prepare_run(run_dir, config, video, prompt, hints, context_video, context_note)
    record = {**job, "round": 0, "run_dir": str(run_dir), "video": context["video"],
              "hints": bool(hints), "context": bool(context_video)}
    log(f"agent {job['agent']} ({job['model']}, effort {job['effort']}) writes the tracks in {run_dir / 'workspace'}")
    record |= run_agent(run_dir, job, config, toolset(config))
    hints_path = run_dir / "input" / "hints.json" if hints else None
    record |= check_tracks(run_dir, config, run_dir / "workspace", hints_path)
    if record["check_passed"]:
        record["previews"] = render_track_previews(run_dir)
    write_json(run_dir / "run.json", record)
    return record
