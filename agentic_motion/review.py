from __future__ import annotations

import shlex
import shutil
import subprocess
import uuid
from pathlib import Path

from .common import log, make_readonly, read_json, render, video_info, write_json
from .config import CHECKER, PROMPTS, resolve
from .media import render_track_previews
from .motion import context_video_fields, toolset
from .session import run_agent

CHECK_REVIEW = CHECKER / "check_review.py"
TRACK_DIRS = ("source_track", "target_track")


def requirements_text(trial: Path) -> str:
    lines = ["# Requirements", "", "## Edit prompt", "", (trial / "input" / "prompt.txt").read_text(encoding="utf-8").strip()]
    hints = read_json(trial / "input" / "hints.json").get("hints")
    if hints:
        lines += ["", "## User hints", "",
                  "The user also sketched where these points must be in the edited video "
                  "(original video pixels, x right, y down; 0-based frame indices):", ""]
        for hint in hints:
            positions = ", ".join(f"frame {t['frame']} ({t['x']:.1f}, {t['y']:.1f})" for t in hint["targets"])
            name = hint.get("label") or hint["id"]
            lines.append(f"- {hint['id']} ({name}): {positions}")
        lines += ["", "`hints.png` beside this file draws them over frame 0."]
    return "\n".join(lines) + "\n"


def run_check(round_dir: Path, config: dict, arguments: list[str], tag: str) -> bool:
    command = [str(resolve(config["tools"]["python"])), str(CHECK_REVIEW), *arguments,
               "--json", str(round_dir / "results" / f"check{tag}.json")]
    result = subprocess.run(command, capture_output=True, text=True)
    (round_dir / "logs" / f"check{tag}.log").write_text(result.stdout + result.stderr)
    return result.returncode == 0


def prepare_round(trial: Path, base: Path, generated: Path, overlay: Path, index: int) -> Path:
    round_dir = trial / "rounds" / f"r{index}"
    if round_dir.exists():
        raise SystemExit(f"{round_dir} already exists")
    for name in ("input", "task", "workspace/tmp", "session", "logs", "results", "review_materials", "materials/tracks"):
        (round_dir / name).mkdir(parents=True)
    for name in ("video.mp4", "prompt.txt", "hints.json", "hints.png"):
        if (trial / "input" / name).is_file():
            shutil.copyfile(trial / "input" / name, round_dir / "input" / name)
    shutil.copytree(trial / "task" / "tools", round_dir / "task" / "tools")
    shutil.copy2(trial / "task" / "track-format.md", round_dir / "task" / "track-format.md")
    materials = round_dir / "review_materials"
    shutil.copy2(generated, materials / "generated.mp4")
    shutil.copy2(overlay, materials / "target_overlay.mp4")
    (materials / "requirements.md").write_text(requirements_text(trial), encoding="utf-8")
    for name in ("context.mp4", "context.txt", "hints.png"):
        if (trial / "input" / name).is_file():
            shutil.copy2(trial / "input" / name, materials / name)
    for name in TRACK_DIRS:
        (round_dir / "materials" / "tracks" / name).mkdir()
        shutil.copy2(base / "workspace" / name / f"{name.split('_')[0]}_tracks_2d.npz",
                     round_dir / "materials" / "tracks" / name)
    for path in ("input", "review_materials", "materials"):
        make_readonly(round_dir / path)
    return round_dir


def review_phase(trial: Path, round_dir: Path, job: dict, config: dict) -> dict:
    workspace = round_dir / "workspace"
    video = round_dir / "input" / "video.mp4"
    materials = round_dir / "review_materials"
    tracks = round_dir / "materials" / "tracks"
    arguments = ["--workspace", str(workspace), "--video", str(video), "--base", str(tracks), "--phase", "review"]
    checker = shlex.join([str(CHECK_REVIEW), *arguments])
    context = {
        "video": video_info(video),
        "feedback_note": "",
        "paths": {"video": video, "requirements": materials / "requirements.md",
                  "generated": materials / "generated.mp4", "overlay": materials / "target_overlay.mp4",
                  "tools": round_dir / "task" / "tools", "workspace": workspace, "base": tracks,
                  "track_format": round_dir / "task" / "track-format.md", "checker": checker},
    }
    template = (PROMPTS / "REVIEW.md").read_text(encoding="utf-8")
    if (materials / "context.mp4").is_file():
        context_video_fields(materials / "context.mp4", context)
        template = template.rstrip("\n") + "\n" + (PROMPTS / "CONTEXT_REVIEW.md").read_text(encoding="utf-8")
    (round_dir / "task" / "TASK.md").write_text(render(template, context), encoding="utf-8")
    session_id = str(uuid.uuid4()) if job["agent"] == "claude" else None
    record = {**job, "run_dir": str(round_dir), "session_id": session_id}
    log(f"round {round_dir.name}: a fresh {job['agent']} session reviews the generated video")
    record |= run_agent(round_dir, job, config, toolset(config), (str(materials), str(tracks)), session_id=session_id)
    passed = run_check(round_dir, config, arguments, "_review")
    review = read_json(workspace / "review.json")
    record.update(review_passed=passed, verdict=review.get("verdict") if passed else None,
                  summary=review.get("summary"), issues=review.get("issues", []))
    if passed:
        (round_dir / "review").mkdir()
        locked = round_dir / "review" / "review.json"
        shutil.move(str(workspace / "review.json"), locked)
        locked.chmod(0o444)
    return record


def fix_phase(trial: Path, round_dir: Path, job: dict, config: dict, record: dict) -> dict:
    workspace = round_dir / "workspace"
    video = round_dir / "input" / "video.mp4"
    tracks = round_dir / "materials" / "tracks"
    for name in TRACK_DIRS:
        shutil.copytree(tracks / name, workspace / name)
        for path in (workspace / name).iterdir():
            path.chmod(0o644)
    hints = round_dir / "input" / "hints.json"
    arguments = ["--workspace", str(workspace), "--video", str(video), "--base", str(tracks), "--phase", "fix"]
    if hints.is_file():
        arguments += ["--hints", str(hints)]
    checker = shlex.join([str(CHECK_REVIEW), *arguments])
    (round_dir / "task_fix").mkdir()
    context = {"paths": {"review": round_dir / "review" / "review.json", "base": tracks, "workspace": workspace,
                         "original_task": trial / "task" / "TASK.md",
                         "track_format": round_dir / "task" / "track-format.md",
                         "requirements": round_dir / "review_materials" / "requirements.md",
                         "tools": round_dir / "task" / "tools", "checker": checker}}
    template = (PROMPTS / "FIX.md").read_text(encoding="utf-8")
    if (round_dir / "review_materials" / "context.mp4").is_file():
        context_video_fields(round_dir / "review_materials" / "context.mp4", context)
        template = template.rstrip("\n") + "\n" + (PROMPTS / "CONTEXT_FIX.md").read_text(encoding="utf-8")
    fix_task = round_dir / "task_fix" / "FIX.md"
    fix_task.write_text(render(template, context), encoding="utf-8")
    log(f"round {round_dir.name}: the same session fixes the tracks")
    ro_extra = (str(round_dir / "review_materials"), str(round_dir / "review"), str(tracks),
                str(round_dir / "task_fix"), str(trial / "task"), str(trial / "input"))
    fix = run_agent(round_dir, job, config, toolset(config), ro_extra, session_id=record.get("session_id"),
                    resume=fix_task, tag="_fix")
    record["fix"] = {key: value for key, value in fix.items() if key != "agent_command"}
    record["check_passed"] = run_check(round_dir, config, arguments, "_fix")
    if record["check_passed"]:
        record["previews"] = render_track_previews(round_dir)
    return record


def review_round(trial: Path, base: Path, generated: Path, overlay: Path, index: int, job: dict, config: dict) -> dict:
    round_dir = prepare_round(trial, base, generated, overlay, index)
    record = review_phase(trial, round_dir, job, config) | {"round": index, "base": str(base)}
    if record["verdict"] == "revise":
        record = fix_phase(trial, round_dir, job, config, record)
    else:
        record["check_passed"] = False
    write_json(round_dir / "run.json", record)
    if record.get("verdict"):
        log(f"round {round_dir.name}: verdict {record['verdict']}: {record.get('summary') or ''}")
    return record


def summary_markdown(record: dict) -> str:
    lines = [f"**Round {record.get('round')}: {record.get('verdict') or 'failed'}**", "", record.get("summary") or ""]
    for issue in record.get("issues") or []:
        lines.append(f"- frames {issue.get('frames')}: {issue.get('description')}")
    return "\n".join(lines)
