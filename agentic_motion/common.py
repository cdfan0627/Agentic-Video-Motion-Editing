from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

PLACEHOLDER = re.compile(r"{{([a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)*)}}")
ACTIVE: set[subprocess.Popen] = set()
LOCK = threading.Lock()


def log(*parts: object) -> None:
    print(time.strftime("[%H:%M:%S]"), *parts, flush=True)


def read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_json(path: Path, value: object) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def render(template: str, context: dict) -> str:
    def replace(match: re.Match) -> str:
        value: object = context
        for key in match.group(1).split("."):
            value = value[key]
        return str(value)

    rendered = PLACEHOLDER.sub(replace, template)
    if "{{" in rendered or "}}" in rendered:
        raise ValueError("template contains an unknown placeholder")
    return rendered


def video_info(path: Path) -> dict:
    output = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
         "stream=width,height,r_frame_rate,nb_read_frames", "-of", "json", str(path)], text=True)
    stream = json.loads(output)["streams"][0]
    numerator, denominator = (int(value) for value in stream["r_frame_rate"].split("/"))
    fps = numerator / denominator
    return dict(width=int(stream["width"]), height=int(stream["height"]),
                fps=int(fps) if fps == int(fps) else round(fps, 6), frames=int(stream["nb_read_frames"]))


def run_process(command: list[str], log_path: Path, timeout_sec: float | None = None, env: dict | None = None,
                cwd: str | Path | None = None) -> int:
    with Path(log_path).open("a", encoding="utf-8") as handle:
        process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, text=True, env=env,
                                   cwd=None if cwd is None else str(cwd), start_new_session=True)
        with LOCK:
            ACTIVE.add(process)
        try:
            return process.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            handle.write(f"\nkilled after {timeout_sec}s\n")
            return 124
        finally:
            with LOCK:
                ACTIVE.discard(process)
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def stop_all(*_: object) -> None:
    with LOCK:
        processes = list(ACTIVE)
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    sys.exit(130)


def make_readonly(root: Path) -> None:
    for path in [root, *Path(root).rglob("*")] if Path(root).is_dir() else [Path(root)]:
        if path.is_file():
            path.chmod(0o444)
