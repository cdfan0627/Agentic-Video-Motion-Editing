from __future__ import annotations

import datetime
import os
import re
import shlex
from pathlib import Path

from .agents import get_agent
from .common import log, read_json, write_json
from .generate import generate
from .media import prepare_video
from .motion import prepare_run, run_tracks, toolset
from .physics import physics_toolset, prepare_stage, run_physics
from .review import review_round
from .session import agent_command, sandboxed

MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]*$")
EFFORT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def run_name(prompt: str) -> str:
    words = re.findall(r"[a-z0-9]+", prompt.lower())[:6]
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ("_" + "_".join(words) if words else "")


class Status:
    def __init__(self, root: Path) -> None:
        self.path = root / "status.json"
        self.data = {"state": "running", "stage": "preparing", "started": now(), "pid": os.getpid()}
        self.update()

    def update(self, **values: object) -> None:
        self.data.update(values, updated=now())
        write_json(self.path, self.data)


def validate(job: dict, prompt: str, physics: bool, hints: dict | None, context_video: Path | None,
             review_rounds: int) -> None:
    get_agent(job["agent"])
    if not EFFORT.match(job["effort"]):
        raise ValueError(f"unexpected reasoning effort {job['effort']!r}")
    if not MODEL_NAME.match(job["model"]):
        raise ValueError(f"unexpected model name {job['model']!r}")
    if not prompt.strip():
        raise ValueError("the edit prompt is empty")
    if physics and (hints or context_video):
        raise ValueError("physics mode takes neither hints nor a context video")
    if review_rounds < 0:
        raise ValueError("review rounds cannot be negative")


def outputs(run_dir: Path) -> dict:
    generation = run_dir / "generation"
    found = {name: generation / f"{name}.mp4" for name in ("generated", "comparison", "target_overlay")}
    return {"run_dir": str(run_dir), **{key: str(path) if path.is_file() else None for key, path in found.items()}}


def tracks_mode(root: Path, config: dict, job: dict, video: Path, prompt: str, hints: dict | None,
                context_video: Path | None, context_note: str | None, review_rounds: int, seed: int,
                generate_video: bool, status: Status, result: dict) -> None:
    status.update(stage="tracks", message="the agent writes the source and target tracks")
    record = run_tracks(root, job, config, video, prompt, hints, context_video, context_note)
    result["tracks"] = {key: record.get(key) for key in ("check_passed", "agent_exit", "agent_seconds", "previews")}
    if not record["check_passed"]:
        result["error"] = f"the tracks did not pass the checker; see {root / 'logs'}"
        return
    if not generate_video:
        result["final"] = {"run_dir": str(root)}
        result["passed"] = True
        return
    status.update(stage="generating", message="the video-to-video model renders the edited video")
    generation = generate(root, config, seed)
    result["generation"] = generation
    if not generation.get("generated"):
        result["error"] = f"generation failed; see {root / 'generation' / 'generation.log'}"
        return
    current = root
    for index in range(1, review_rounds + 1):
        status.update(stage=f"review r{index}", message="a fresh agent session reviews the generated video")
        record = review_round(root, current, current / "generation" / "generated.mp4",
                              current / "generation" / "target_overlay.mp4", index, job, config)
        entry = {key: record.get(key) for key in ("round", "verdict", "summary", "issues", "review_passed",
                                                  "check_passed")}
        entry["run_dir"] = str(root / "rounds" / f"r{index}")
        result["rounds"].append(entry)
        if not record.get("review_passed"):
            result["warning"] = (f"the review in round {index} gave no verdict, so the final video was not reviewed; "
                                 f"see {root / 'rounds' / f'r{index}' / 'logs'}")
            break
        if record.get("verdict") != "revise" or not record.get("check_passed"):
            break
        round_dir = root / "rounds" / f"r{index}"
        status.update(stage=f"generating r{index}", message="the video-to-video model renders the revised tracks")
        generation = generate(round_dir, config, seed)
        entry["generation"] = generation
        if not generation.get("generated"):
            break
        current = round_dir
    result["final"] = outputs(current)
    result["passed"] = True


def physics_mode(root: Path, config: dict, job: dict, video: Path, prompt: str, seed: int, generate_video: bool,
                 status: Status, result: dict) -> None:
    status.update(stage="physics", message="reconstruct the video in 3D, then simulate the edit")
    stages = run_physics(root, job, config, video, prompt)
    result["physics"] = {name: None if record is None else
                         {key: record.get(key) for key in ("check_passed", "agent_exit", "agent_seconds",
                                                           "physics_passed", "tracks_passed", "comparison")}
                         for name, record in stages.items()}
    edit = stages.get("edit")
    if not edit or not edit.get("check_passed"):
        failed = "edit" if edit else "reconstruct"
        result["error"] = f"the {failed} stage did not pass its checks; see {root / failed / 'logs'}"
        return
    if not generate_video:
        result["final"] = {"run_dir": str(root / "edit")}
        result["passed"] = True
        return
    status.update(stage="generating", message="the video-to-video model renders the edited video")
    generation = generate(root / "edit", config, seed)
    result["generation"] = generation
    if not generation.get("generated"):
        result["error"] = f"generation failed; see {root / 'edit' / 'generation' / 'generation.log'}"
        return
    result["final"] = outputs(root / "edit")
    result["passed"] = True


def run_pipeline(root: Path, config: dict, job: dict, video: Path, prompt: str, start: float = 0.0,
                 hints: dict | None = None, context_video: Path | None = None, context_note: str | None = None,
                 physics: bool = False, review_rounds: int = 1, seed: int = 0, generate_video: bool = True) -> dict:
    validate(job, prompt, physics, hints, context_video, review_rounds)
    if (root / "request.json").exists():
        raise FileExistsError(f"{root} already holds a run")
    root.mkdir(parents=True, exist_ok=True)
    request = {"prompt": prompt.strip(), "mode": "physics" if physics else "tracks", **job,
               "review_rounds": review_rounds, "seed": seed, "start": start, "video": str(video),
               "hints": hints, "context_video": str(context_video) if context_video else None,
               "context_note": context_note, "generate": generate_video}
    write_json(root / "request.json", request)
    status = Status(root)
    result: dict = {"request": request, "rounds": [], "passed": False, "final": None}
    try:
        log(f"preparing the input video ({video})")
        source = root / "source.mp4"
        prepare_video(Path(video), source, start)
        context = None
        if context_video:
            context = root / "context_source.mp4"
            prepare_video(Path(context_video), context, 0.0, frames=None)
        if physics:
            physics_mode(root, config, job, source, prompt, seed, generate_video, status, result)
        else:
            tracks_mode(root, config, job, source, prompt, hints, context, context_note, review_rounds, seed,
                        generate_video, status, result)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        write_json(root / "result.json", result)
        status.update(state="failed", stage="failed", message=result["error"])
        raise
    write_json(root / "result.json", result)
    final = (result.get("final") or {}).get("generated")
    if result["passed"]:
        status.update(state="done", stage="done", message=f"finished: {final or result['final']['run_dir']}",
                      final_video=final)
        log(f"done: {final or result['final']['run_dir']}")
        if result.get("warning"):
            log(f"warning: {result['warning']}")
    else:
        status.update(state="failed", stage="failed", message=result.get("error", "failed"))
        log(f"failed: {result.get('error')}")
    return result


def dry_run(root: Path, config: dict, job: dict, video: Path, prompt: str, start: float = 0.0,
            hints: dict | None = None, context_video: Path | None = None, context_note: str | None = None,
            physics: bool = False) -> str:
    validate(job, prompt, physics, hints, context_video, 0)
    root.mkdir(parents=True, exist_ok=True)
    source = root / "source.mp4"
    prepare_video(Path(video), source, start)
    if physics:
        run_dir = root / "reconstruct"
        prepare_stage(run_dir, config, source, prompt, "reconstruct", {})
        tools = physics_toolset(config, run_dir, "reconstruct")
    else:
        run_dir = root
        context = None
        if context_video:
            context = root / "context_source.mp4"
            prepare_video(Path(context_video), context, 0.0, frames=None)
        prepare_run(run_dir, config, source, prompt, hints, context, context_note)
        tools = toolset(config)
    policy_path, inner = agent_command(run_dir, job, config, tools)
    return shlex.join(sandboxed(policy_path, inner))


def load_result(root: Path) -> dict:
    return {"request": read_json(root / "request.json"), "status": read_json(root / "status.json"),
            "result": read_json(root / "result.json")}
