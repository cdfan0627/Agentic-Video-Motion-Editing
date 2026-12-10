import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import gradio as gr

from agentic_motion import config as settings
from agentic_motion.agents import AGENTS
from agentic_motion.common import read_json
from agentic_motion.media import draw_hints, frames_of, prepare_video
from agentic_motion.pipeline import run_name

REPO = Path(__file__).resolve().parent
CONFIG_PATH = os.environ.get("AME_CONFIG")
CONFIG = settings.load(CONFIG_PATH)
RUNS = settings.resolve(CONFIG["runs_dir"])
WORK = Path(tempfile.mkdtemp(prefix="agentic_motion_ui_"))
FRAMES: dict[str, list] = {}
MEDIA_KEYS = ("generated", "comparison", "tracks")
EMPTY_HINTS = {"hints": [], "active": None, "history": []}


def clip_frames(clip: str | None) -> list:
    if not clip:
        return []
    if clip not in FRAMES:
        FRAMES.clear()
        FRAMES[clip] = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames_of(Path(clip))]
    return FRAMES[clip]


def frame_view(clip: str | None, hints: dict, frame: int):
    frames = clip_frames(clip)
    if not frames:
        return None
    index = max(0, min(int(frame or 0), len(frames) - 1))
    return draw_hints(frames[index], hints["hints"], index, hints["active"])


def hints_summary(hints: dict) -> str:
    if not hints["hints"]:
        return "No hints. Hints are optional."
    lines = []
    for hint in hints["hints"]:
        marker = "**→**" if hint["id"] == hints["active"] else "-"
        points = ", ".join(f"f{t['frame']} ({t['x']:.0f}, {t['y']:.0f})" for t in hint["targets"]) or "no points yet"
        lines.append(f"{marker} `{hint['id']}` {hint['label']}: {points}")
    return "\n".join(lines)


def prepare_clip(video: str | None, start: float):
    if not video:
        return None, gr.update(value=0, maximum=48), None, None, EMPTY_HINTS, hints_summary(EMPTY_HINTS)
    digest = hashlib.sha1(f"{Path(video).resolve()}:{os.path.getmtime(video)}:{start}".encode()).hexdigest()[:12]
    clip = WORK / f"clip_{digest}.mp4"
    try:
        if not clip.is_file():
            prepare_video(Path(video), clip, float(start or 0.0))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise gr.Error(str(error))
    frames = clip_frames(str(clip))
    hints = {"hints": [], "active": None, "history": []}
    return (str(clip), gr.update(value=0, maximum=len(frames) - 1), str(clip), frame_view(str(clip), hints, 0),
            hints, hints_summary(hints))


def new_hint(hints: dict, label: str, clip: str | None, frame: int):
    number = len(hints["hints"]) + 1
    while any(hint["id"] == f"h{number}" for hint in hints["hints"]):
        number += 1
    hint = {"id": f"h{number}", "label": (label or "").strip() or f"hint_{number}", "targets": []}
    hints = {**hints, "hints": [*hints["hints"], hint], "active": hint["id"]}
    return hints, frame_view(clip, hints, frame), hints_summary(hints), gr.update(value="")


def add_point(hints: dict, clip: str | None, frame: int, event: gr.SelectData):
    if not clip:
        raise gr.Error("Upload a video first.")
    if hints["active"] is None:
        hints, *_ = new_hint(hints, "", clip, frame)
    x, y = event.index
    frame = int(frame)
    updated, previous = [], None
    for hint in hints["hints"]:
        if hint["id"] == hints["active"]:
            previous = next((t for t in hint["targets"] if t["frame"] == frame), None)
            targets = [t for t in hint["targets"] if t["frame"] != frame]
            targets.append({"frame": frame, "x": float(x) + 0.5, "y": float(y) + 0.5})
            hint = {**hint, "targets": sorted(targets, key=lambda t: t["frame"])}
        updated.append(hint)
    hints = {**hints, "hints": updated, "history": [*hints["history"], [hints["active"], frame, previous]]}
    return hints, frame_view(clip, hints, frame), hints_summary(hints)


def undo_point(hints: dict, clip: str | None, frame: int):
    if not hints["history"]:
        return hints, frame_view(clip, hints, frame), hints_summary(hints)
    hint_id, point_frame, previous = hints["history"][-1]
    updated = []
    for hint in hints["hints"]:
        if hint["id"] == hint_id:
            targets = [t for t in hint["targets"] if t["frame"] != point_frame] + ([previous] if previous else [])
            hint = {**hint, "targets": sorted(targets, key=lambda t: t["frame"])}
        updated.append(hint)
    hints = {**hints, "hints": updated, "history": hints["history"][:-1]}
    return hints, frame_view(clip, hints, frame), hints_summary(hints)


def clear_hints(clip: str | None, frame: int):
    hints = {"hints": [], "active": None, "history": []}
    return hints, frame_view(clip, hints, frame), hints_summary(hints)


def select_hint(hints: dict, choice: str | None, clip: str | None, frame: int):
    if choice and any(hint["id"] == choice for hint in hints["hints"]):
        hints = {**hints, "active": choice}
    return hints, frame_view(clip, hints, frame), hints_summary(hints)


def hint_choices(hints: dict):
    return gr.update(choices=[hint["id"] for hint in hints["hints"]], value=hints["active"])


def agent_defaults(agent: str):
    settings_of = CONFIG["agents"][agent]
    return gr.update(value=settings_of["model"]), gr.update(choices=list(AGENTS[agent].efforts),
                                                            value=settings_of["effort"])


def run_dirs() -> list[str]:
    if not RUNS.is_dir():
        return []
    return sorted((path.name for path in RUNS.iterdir() if (path / "request.json").is_file()), reverse=True)


def pid_alive(pid: object) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def active_run() -> str | None:
    for name in run_dirs():
        status = read_json(RUNS / name / "status.json")
        if status.get("state") == "running" and pid_alive(status.get("pid")):
            return name
    return None


def start_run(clip, prompt, hints, context_video, context_note, physics, agent, model, effort, rounds, seed,
              skip_generation):
    if not clip:
        raise gr.Error("Upload a video first.")
    if not (prompt or "").strip():
        raise gr.Error("Write an edit prompt.")
    used_hints = [hint for hint in hints["hints"] if hint["targets"]]
    if physics and (used_hints or context_video):
        raise gr.Error("Physics mode takes neither hints nor a context video.")
    busy = active_run()
    if busy:
        raise gr.Error(f"Run {busy} is still running. Stop it or wait until it finishes.")
    name = run_name(prompt)
    root = RUNS / name
    root.mkdir(parents=True)
    inputs = WORK / name
    inputs.mkdir()
    (inputs / "prompt.txt").write_text(prompt.strip() + "\n", encoding="utf-8")
    command = [sys.executable, str(REPO / "run.py"), "--video", clip, "--prompt-file", str(inputs / "prompt.txt"),
               "--name", name, "--runs-dir", str(RUNS), "--agent", agent, "--model", model.strip(),
               "--effort", effort, "--review-rounds", str(int(rounds)), "--seed", str(int(seed))]
    if CONFIG_PATH:
        command += ["--config", CONFIG_PATH]
    if used_hints:
        hints_path = inputs / "hints.json"
        hints_path.write_text(json.dumps({"hints": [{key: hint[key] for key in ("id", "label", "targets")}
                                                    for hint in used_hints]}, indent=2) + "\n")
        command += ["--hints", str(hints_path)]
    if context_video:
        command += ["--context-video", context_video]
        if (context_note or "").strip():
            command += ["--context-note", context_note.strip()]
    if physics:
        command.append("--physics")
    if skip_generation:
        command.append("--skip-generation")
    with (root / "pipeline.log").open("w", encoding="utf-8") as handle:
        subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, cwd=str(REPO), start_new_session=True)
    gr.Info(f"Started {name}")
    return name, gr.update(choices=run_dirs(), value=name)


def stop_run(name: str | None):
    if not name:
        raise gr.Error("No run selected.")
    status = read_json(RUNS / name / "status.json")
    if status.get("state") != "running" or not pid_alive(status.get("pid")):
        raise gr.Error(f"{name} is not running.")
    os.kill(int(status["pid"]), signal.SIGTERM)
    gr.Info(f"Stopping {name}")


def latest_dir(root: Path, request: dict) -> Path:
    if request.get("mode") == "physics":
        return root / "edit" if (root / "edit").is_dir() else root / "reconstruct"
    rounds = sorted((root / "rounds").glob("r*"), key=lambda path: int(path.name[1:]) if path.name[1:].isdigit() else 0)
    for path in reversed(rounds):
        if (path / "generation" / "generated.mp4").is_file():
            return path
    return root


def media_of(root: Path, request: dict, result: dict) -> dict:
    final = result.get("final") or {}
    run_dir = Path(final["run_dir"]) if final.get("run_dir") else latest_dir(root, request)
    found = {"generated": run_dir / "generation" / "generated.mp4",
             "comparison": run_dir / "generation" / "comparison.mp4",
             "tracks": run_dir / "workspace" / "target_track" / "source_vs_target.mp4"}
    if request.get("mode") == "physics" and not found["comparison"].is_file():
        found["comparison"] = run_dir / "results" / "comparison.mp4"
    return {key: str(path) if path.is_file() else None for key, path in found.items()}


def review_markdown(root: Path, result: dict) -> str:
    rounds = result.get("rounds")
    if rounds is None:
        rounds = [read_json(path / "run.json") for path in sorted((root / "rounds").glob("r*"))]
    lines = []
    for record in rounds:
        if not record:
            continue
        lines.append(f"**Round {record.get('round')}: {record.get('verdict') or 'no verdict'}**")
        if record.get("summary"):
            lines.append(record["summary"])
        for issue in record.get("issues") or []:
            lines.append(f"- frames {issue.get('frames')}: {issue.get('description')}")
        lines.append("")
    return "\n".join(lines) or "No review yet."


def status_markdown(name: str, request: dict, status: dict, result: dict) -> str:
    state = status.get("state", "unknown")
    if state == "running" and not pid_alive(status.get("pid")):
        state = "interrupted"
    lines = [f"### {name}", f"**State:** {state}  ·  **Stage:** {status.get('stage', '-')}",
             f"**Mode:** {request.get('mode', '-')}  ·  **Agent:** {request.get('agent')} "
             f"({request.get('model')}, effort {request.get('effort')})  ·  "
             f"**Review rounds:** {request.get('review_rounds')}"]
    if status.get("message"):
        lines.append(status["message"])
    if result.get("warning"):
        lines.append(f"**Warning:** {result['warning']}")
    if result.get("error"):
        lines.append(f"**Error:** {result['error']}")
    lines.append(f"**Prompt:** {request.get('prompt', '')}")
    return "\n\n".join(lines)


def tail(path: Path, count: int = 80) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - 64 * 1024))
        text = handle.read().decode("utf-8", errors="replace")
    return "\n".join(text.splitlines()[-count:])


def poll(name: str | None, shown: dict):
    if not name or not (RUNS / name).is_dir():
        return ("Start a run, or pick one under **Runs**.", "", gr.update(), gr.update(), gr.update(),
                "No review yet.", shown)
    root = RUNS / name
    request = read_json(root / "request.json")
    status = read_json(root / "status.json")
    result = read_json(root / "result.json")
    media = media_of(root, request, result) if request else dict.fromkeys(MEDIA_KEYS)
    updates = []
    for key in MEDIA_KEYS:
        updates.append(gr.update(value=media[key]) if shown.get(key) != media[key] else gr.update())
    shown = {**media, "run": name}
    return (status_markdown(name, request, status, result), tail(root / "pipeline.log"), *updates,
            review_markdown(root, result), shown)


def show_run(name: str | None):
    return name, {}


def build() -> gr.Blocks:
    default_agent = CONFIG["defaults"]["agent"]
    with gr.Blocks(title="Agentic Motion Editing") as demo:
        gr.Markdown("# Agentic Motion Editing\nA coding agent turns your edit prompt into point tracks with vision "
                    "tools, our video-to-video model renders the edited video, and a fresh session reviews it and "
                    "fixes the tracks. Clips are 832×480, 49 frames at 16 fps.")
        clip = gr.State(None)
        hints = gr.State(EMPTY_HINTS)
        active = gr.State(None)
        shown = gr.State({})
        with gr.Row():
            with gr.Column(scale=5):
                with gr.Row():
                    video = gr.Video(label="Input video", sources=["upload"])
                    preview = gr.Video(label="Clip used (832×480, 49 frames)", interactive=False)
                with gr.Row():
                    start = gr.Number(label="Start time (s)", value=0.0, minimum=0.0, step=0.1)
                    prepare = gr.Button("Cut clip from start time")
                prompt = gr.Textbox(label="Edit prompt", lines=4,
                                    placeholder="Describe the new motion, e.g. The ball bounces twice and rolls "
                                                "out of the frame to the right.")
                with gr.Accordion("User hints (optional): where points must be in the edited video", open=False):
                    gr.Markdown("Pick a frame, then click the image to place the active hint's point at that "
                                "frame. Make one hint per physical point, such as the ball or a hand.")
                    frame = gr.Slider(label="Frame", minimum=0, maximum=48, step=1, value=0)
                    canvas = gr.Image(label="Click to place a point", type="numpy", interactive=False)
                    with gr.Row():
                        hint_label = gr.Textbox(label="New hint label", placeholder="e.g. ball", scale=3)
                        add_hint = gr.Button("New hint", scale=1)
                        hint_pick = gr.Dropdown(label="Active hint", choices=[], scale=2)
                    with gr.Row():
                        undo = gr.Button("Undo last point")
                        clear = gr.Button("Clear hints")
                    hint_list = gr.Markdown(hints_summary(EMPTY_HINTS))
                with gr.Accordion("In-context motion example (optional)", open=False):
                    context_video = gr.Video(label="Video that shows the motion to imitate", sources=["upload"])
                    context_note = gr.Textbox(label="What to take from it", lines=2)
                physics = gr.Checkbox(label="Complex physical interaction: reconstruct the scene in Blender and "
                                            "simulate the edit (no hints or context video)", value=False)
                with gr.Accordion("Agent and generation", open=False):
                    with gr.Row():
                        agent = gr.Dropdown(label="Agent", choices=sorted(AGENTS), value=default_agent)
                        model = gr.Textbox(label="Model", value=CONFIG["agents"][default_agent]["model"])
                        effort = gr.Dropdown(label="Reasoning effort", choices=list(AGENTS[default_agent].efforts),
                                             value=CONFIG["agents"][default_agent]["effort"],
                                             allow_custom_value=True)
                    with gr.Row():
                        rounds = gr.Number(label="Review rounds", value=CONFIG["defaults"]["review_rounds"],
                                           minimum=0, precision=0)
                        seed = gr.Number(label="Seed", value=0, precision=0)
                        skip_generation = gr.Checkbox(label="Tracks only (no video generation)", value=False)
                with gr.Row():
                    run = gr.Button("Run", variant="primary")
                    stop = gr.Button("Stop", variant="stop")
            with gr.Column(scale=6):
                with gr.Row():
                    runs = gr.Dropdown(label="Runs", choices=run_dirs(), value=None, scale=4)
                    refresh = gr.Button("Refresh", scale=1)
                status = gr.Markdown("Start a run, or pick one under **Runs**.")
                generated = gr.Video(label="Edited video", interactive=False)
                comparison = gr.Video(label="Source | target tracks | generated", interactive=False)
                tracks = gr.Video(label="Source tracks | target tracks", interactive=False)
                review = gr.Markdown("No review yet.")
                with gr.Accordion("Log", open=False):
                    log_box = gr.Textbox(label="pipeline.log", lines=18, max_lines=18, autoscroll=True)

        clip_outputs = [clip, frame, preview, canvas, hints, hint_list]
        video.change(prepare_clip, [video, start], clip_outputs).then(hint_choices, hints, hint_pick)
        prepare.click(prepare_clip, [video, start], clip_outputs).then(hint_choices, hints, hint_pick)
        frame.change(frame_view, [clip, hints, frame], canvas)
        canvas.select(add_point, [hints, clip, frame], [hints, canvas, hint_list]).then(hint_choices, hints, hint_pick)
        add_hint.click(new_hint, [hints, hint_label, clip, frame], [hints, canvas, hint_list, hint_label]).then(
            hint_choices, hints, hint_pick)
        hint_pick.input(select_hint, [hints, hint_pick, clip, frame], [hints, canvas, hint_list])
        undo.click(undo_point, [hints, clip, frame], [hints, canvas, hint_list])
        clear.click(clear_hints, [clip, frame], [hints, canvas, hint_list]).then(hint_choices, hints, hint_pick)
        agent.change(agent_defaults, agent, [model, effort])
        run.click(start_run, [clip, prompt, hints, context_video, context_note, physics, agent, model, effort, rounds,
                              seed, skip_generation], [active, runs])
        stop.click(stop_run, active, None)
        refresh.click(lambda: gr.update(choices=run_dirs()), None, runs)
        runs.input(show_run, runs, [active, shown])
        poll_outputs = [status, log_box, generated, comparison, tracks, review, shown]
        gr.Timer(3.0).tick(poll, [active, shown], poll_outputs)
    return demo


def main() -> None:
    global CONFIG, CONFIG_PATH, RUNS
    parser = argparse.ArgumentParser(description="Gradio interface for agentic motion editing.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--config", type=Path, help="TOML file whose values override configs/default.toml")
    args = parser.parse_args()
    if args.config:
        CONFIG_PATH = str(args.config.resolve())
        CONFIG = settings.load(CONFIG_PATH)
        RUNS = settings.resolve(CONFIG["runs_dir"])
    RUNS.mkdir(parents=True, exist_ok=True)
    build().queue().launch(server_name=args.host, server_port=args.port,
                           allowed_paths=[str(RUNS), str(WORK)])


if __name__ == "__main__":
    main()
