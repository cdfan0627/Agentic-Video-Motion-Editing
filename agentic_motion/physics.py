from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from .common import log, make_readonly, read_json, render, run_process, video_info, write_json
from .config import CHECKER, PHYSICS_CHECKER, PROMPTS, existing, python_prefixes, resolve
from .media import render_track_previews, side_by_side
from .session import run_agent, sandbox_policy, sandboxed

PHYSICS_PROMPTS = PROMPTS / "physics"
STAGES = ("reconstruct", "edit")


def physics_env(run_dir: Path, stage: str) -> dict:
    session = run_dir / "session"
    cache = session / ".cache"
    return {
        "PYTHONPATH": str(run_dir / "task" / "pylib"),
        "AME_WORKSPACE": str(run_dir / "workspace"),
        "AME_VIDEO": str(run_dir / "input" / "video.mp4"),
        "AME_PROMPT": str(run_dir / "input" / "prompt.txt"),
        "AME_REQUIRE_EDITED": "1" if stage == "edit" else "0",
        "PYTHONPYCACHEPREFIX": str(cache / "pycache"),
        "BLENDER_USER_CONFIG": str(session / ".config" / "blender"),
        "OPTIX_CACHE_PATH": str(cache / "optix"),
        "CUDA_CACHE_PATH": str(cache / "cuda"),
        "TORCH_EXTENSIONS_DIR": str(cache / "torch_extensions"),
        "WARP_CACHE_PATH": str(cache / "warp"),
        "TI_CACHE_HOME": str(cache / "taichi"),
        "HF_HOME": str(cache / "huggingface"),
    }


def physics_toolset(config: dict, run_dir: Path, stage: str) -> dict:
    physics = config["physics"]
    python = str(resolve(physics["python"]))
    blender = resolve(physics["blender"])
    read_only = [*python_prefixes(python), blender, resolve(physics["blender_docs"]),
                 *[resolve(path) for path in physics.get("read_only", [])]]
    return {"python": python, "path": [str(Path(python).parent), str(blender)], "ro": existing(read_only),
            "env": {**physics_env(run_dir, stage), **{key: str(value) for key, value in physics.get("env", {}).items()}}}


def host_env(run_dir: Path, stage: str) -> dict:
    return dict(os.environ, **physics_env(run_dir, stage), PYTHONDONTWRITEBYTECODE="1")


def host_run(command: list[str], run_dir: Path, log_name: str, timeout: int, environment: dict | None = None) -> bool:
    try:
        result = subprocess.run(command, capture_output=True, text=True, env=environment, cwd=str(run_dir),
                                timeout=timeout)
        output, ok = result.stdout + result.stderr, result.returncode == 0
    except subprocess.TimeoutExpired:
        output, ok = f"timed out after {timeout} s\n", False
    (run_dir / "logs" / log_name).write_text(output)
    return ok


def tree_digest(root: Path) -> str | None:
    if not root.is_dir():
        return None
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def copy_tree(source: Path, destination: Path) -> None:
    shutil.copytree(source, destination, symlinks=True)
    for path in [destination, *destination.rglob("*")]:
        if not path.is_symlink():
            path.chmod(path.stat().st_mode | 0o200)


def prepare_stage(run_dir: Path, config: dict, video: Path, prompt: str, stage: str, extra_paths: dict) -> dict:
    for name in ("input", "task", "workspace/tmp", "session", "logs", "results"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(video, run_dir / "input" / "video.mp4")
    (run_dir / "input" / "prompt.txt").write_text(prompt.strip() + "\n", encoding="utf-8")
    make_readonly(run_dir / "input")
    (run_dir / "task" / "STAGE").write_text(stage + "\n")
    workspace = run_dir / "workspace"
    physics = config["physics"]
    context = {
        "video": video_info(run_dir / "input" / "video.mp4"),
        "tools": {"python": str(resolve(physics["python"]))},
        "feedback_note": "",
        "paths": {
            "task": run_dir / "task",
            "video": run_dir / "input" / "video.mp4",
            "prompt": run_dir / "input" / "prompt.txt",
            "workspace": workspace,
            "world": workspace / "world",
            "edited": workspace / "edited_world",
            "solution": workspace / "solution",
            "source": workspace / "source_track",
            "target": workspace / "target_track",
            "tmp": workspace / "tmp",
            "blender_docs": resolve(physics["blender_docs"]),
            **extra_paths,
        },
    }
    template = (PHYSICS_PROMPTS / ("RECONSTRUCT.md" if stage == "reconstruct" else "EDIT.md")).read_text(encoding="utf-8")
    notes = (PHYSICS_PROMPTS / "SANDBOX.md").read_text(encoding="utf-8")
    task = run_dir / "task"
    (task / "TASK.md").write_text(render(template.rstrip() + "\n" + notes, context), encoding="utf-8")
    for name in ("world-format.md", "render-settings.md"):
        shutil.copy2(PHYSICS_PROMPTS / name, task / name)
    shutil.copy2(PROMPTS / "track-format.md", task / "track-format.md")
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(PHYSICS_CHECKER / "checker", task / "pylib" / "checker", ignore=ignore)
    shutil.copy2(CHECKER / "check_tracks.py", task / "pylib" / "checker" / "check_tracks.py")
    shutil.copytree(PHYSICS_CHECKER / "config", task / "pylib" / "config", ignore=ignore)
    return context


def check_delivery(run_dir: Path, config: dict, stage: str) -> dict:
    workspace = run_dir / "workspace"
    worlds = ("world",) if stage == "reconstruct" else ("world", "edited_world")
    entry = "build.sh" if stage == "reconstruct" else "build_edit.sh"
    delivered = all((workspace / name).is_dir() for name in worlds) and (workspace / "solution" / entry).is_file()
    python = str(resolve(config["physics"]["python"]))
    passed = host_run([python, "-m", "checker"], run_dir, "check.log", 3600, host_env(run_dir, stage))
    output = (run_dir / "logs" / "check.log").read_text()
    violations = [line for line in output.splitlines() if line.strip()]
    if stage == "reconstruct":
        for name in ("world/objects.json", "RECONSTRUCTION.md"):
            if not (workspace / name).is_file():
                violations.append(f"{name}: path is required")
        try:
            objects = json.loads((workspace / "world" / "objects.json").read_text())["objects"]
            if not isinstance(objects, list) or not objects:
                violations.append("world/objects.json: objects must be a non-empty list")
        except (OSError, ValueError, KeyError, TypeError):
            violations.append("world/objects.json: not a JSON object with an `objects` list")
    elif not (workspace / "solution" / entry).is_file():
        violations.append(f"solution/{entry}: path is required")
    result = {"stage": stage, "delivered": delivered, "violations": violations,
              "passed": passed and delivered and not [v for v in violations if v not in output],
              "input": video_info(run_dir / "input" / "video.mp4")}
    for name in worlds:
        render_path = workspace / name / "render.mp4"
        if render_path.is_file():
            try:
                result[f"{name}_render"] = video_info(render_path)
            except (subprocess.CalledProcessError, KeyError, ValueError, IndexError) as error:
                result[f"{name}_render"] = {"error": str(error)[:300]}
    result["render_matches_input"] = all(result.get(f"{name}_render") == result["input"] for name in worlds)
    write_json(run_dir / "results" / "check.json", result)
    return result


def check_physics(run_dir: Path, config: dict, job: dict, ro_extra: tuple[str, ...]) -> dict:
    policy = sandbox_policy(run_dir, config, job["agent"], physics_toolset(config, run_dir, "edit"), ro_extra,
                            network=False)
    policy_path = run_dir / "sandbox_physics.json"
    policy_path.write_text(json.dumps(policy, indent=2) + "\n")
    report_path = run_dir / "workspace" / "tmp" / "physics_report.json"
    report_path.unlink(missing_ok=True)
    timeout = int(config["physics"].get("physics_timeout_sec", 3600))
    command = ["python", "-m", "checker.physics", "--timeout", str(timeout), "--json", str(report_path)]
    code = run_process(sandboxed(policy_path, command), run_dir / "logs" / "physics.log", 2 * timeout + 600)
    report = read_json(report_path) or {"passed": False, "violations": [
        f"checker.physics exited {code} without a report; see logs/physics.log"]}
    write_json(run_dir / "results" / "physics.json", report)
    return report


def export_tracks(run_dir: Path, config: dict, source_world: Path) -> dict:
    python = str(resolve(config["physics"]["python"]))
    environment = host_env(run_dir, "edit")
    workspace = run_dir / "workspace"
    for name in ("source_track/source_tracks_2d.npz", "target_track/target_tracks_2d.npz"):
        (workspace / name).unlink(missing_ok=True)
    result = {"exported": host_run([python, "-m", "checker.export_tracks", "--world", str(source_world)],
                                   run_dir, "export_tracks.log", 3600, environment), "passed": False}
    if result["exported"]:
        result["passed"] = host_run([python, "-m", "checker.check_tracks", "--json",
                                     str(run_dir / "results" / "check_tracks.json")],
                                    run_dir, "check_tracks.log", 600, environment)
        result["report"] = read_json(workspace / "target_track" / "export_report.json")
    if result["passed"]:
        result["previews"] = render_track_previews(run_dir)
    return result


def finish(run_dir: Path, record: dict, config: dict, stage: str) -> dict:
    check = check_delivery(run_dir, config, stage)
    record.update(delivered=check["delivered"], format_passed=check["passed"],
                  render_matches_input=check["render_matches_input"])
    passed = check["passed"]
    if stage == "edit":
        passed = passed and check["delivered"]
        if check["delivered"]:
            source_world = Path(record["reconstruction"]) / "workspace" / "world"
            record["world_unchanged"] = tree_digest(run_dir / "workspace" / "world") == tree_digest(source_world)
            physics = check_physics(run_dir, config, record, tuple(record.get("ro_extra", ())))
            record.update(physics_passed=bool(physics.get("passed")),
                          physics_violations=physics.get("violations"),
                          edit_start_frame=read_json(run_dir / "workspace" / "edited_world" / "physics.json")
                          .get("edit_start_frame"))
            tracks = export_tracks(run_dir, config, source_world)
            report = tracks.get("report") or {}
            record.update(tracks_passed=tracks["passed"], previews=tracks.get("previews"),
                          tracks={key: report.get(key) for key in ("tracks", "added_for_edit", "background",
                                                                   "source_visible_fraction",
                                                                   "target_visible_fraction", "edited_fraction")})
            passed = passed and record["physics_passed"] and record["tracks_passed"]
    record["check_passed"] = bool(passed)
    worlds = ["world"] if stage == "reconstruct" else ["world", "edited_world"]
    comparison = side_by_side([run_dir / "input" / "video.mp4",
                               *[run_dir / "workspace" / name / "render.mp4" for name in worlds]],
                              run_dir / "results" / "comparison.mp4")
    record["comparison"] = str(comparison) if comparison else None
    write_json(run_dir / "run.json", record)
    return record


def run_physics(trial: Path, job: dict, config: dict, video: Path, prompt: str) -> dict:
    reconstruct, edit = trial / "reconstruct", trial / "edit"
    context = prepare_stage(reconstruct, config, video, prompt, "reconstruct", {})
    record = {**job, "stage": "reconstruct", "run_dir": str(reconstruct), "video": context["video"]}
    log(f"reconstruct: agent {job['agent']} ({job['model']}, effort {job['effort']}) rebuilds the video in 3D "
        f"in {reconstruct / 'workspace'}")
    record |= run_agent(reconstruct, job, config, physics_toolset(config, reconstruct, "reconstruct"))
    record = finish(reconstruct, record, config, "reconstruct")
    log(f"reconstruct: {'passed' if record['check_passed'] else 'failed'} its checks")
    if not record["check_passed"]:
        return {"reconstruct": record, "edit": None}
    ro_extra = (str(reconstruct / "workspace"), str(reconstruct / "results"))
    extra = {"reconstruction": reconstruct / "workspace",
             "reconstruction_comparison": reconstruct / "results" / "comparison.mp4"}
    context = prepare_stage(edit, config, video, prompt, "edit", extra)
    for name in ("world", "solution"):
        copy_tree(reconstruct / "workspace" / name, edit / "workspace" / name)
    edit_record = {**job, "stage": "edit", "run_dir": str(edit), "video": context["video"],
                   "reconstruction": str(reconstruct), "ro_extra": list(ro_extra)}
    log(f"edit: a new session simulates the edit and exports the tracks in {edit / 'workspace'}")
    edit_record |= run_agent(edit, job, config, physics_toolset(config, edit, "edit"), ro_extra)
    edit_record = finish(edit, edit_record, config, "edit")
    log(f"edit: {'passed' if edit_record['check_passed'] else 'failed'} its checks")
    return {"reconstruct": record, "edit": edit_record}
