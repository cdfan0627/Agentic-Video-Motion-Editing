from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

from .agents import get_agent
from .common import log, run_process
from .config import SANDBOX, agent_install, existing, home_files

TRANSIENT = re.compile(r"Attention Required|Cloudflare|API Error: (403|408|409|429|5\d\d)|overloaded_error|rate_limit|"
                       r"Connection error|ECONNRESET|ETIMEDOUT|socket hang up|fetch failed|stream disconnected|"
                       r"Failed to authenticate|Reconnecting", re.IGNORECASE)
RESUME_WAIT_SEC = (60, 300, 900)
CONTINUE_MESSAGE = ("Your session was interrupted by an API or connection error, which has now been resolved. "
                    "Continue the task from where you left off. Your earlier work in the workspace is intact, but a "
                    "command that was running when the session stopped may not have finished: check its outputs "
                    "before relying on them. For reference, this is the message you were working on:\n\n---\n\n")


def link_home_files(run_dir: Path, config: dict, name: str) -> list[str]:
    files = []
    for relative, source in home_files(config, name):
        link = run_dir / "session" / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        link.unlink(missing_ok=True)
        link.symlink_to(source)
        files.append(str(source))
    return files


def unlink_home_files(run_dir: Path, config: dict, name: str) -> None:
    for relative, _ in home_files(config, name):
        (run_dir / "session" / relative).unlink(missing_ok=True)


def sandbox_policy(run_dir: Path, config: dict, name: str, toolset: dict, ro_extra: tuple[str, ...] = (),
                   network: bool = True) -> dict:
    sandbox = config["sandbox"]
    install = agent_install(config, name)
    session = run_dir / "session"
    workspace = run_dir / "workspace"
    tmp = workspace / "tmp"
    cache = session / ".cache"
    path = [*toolset.get("path", []), *install["bin"], "/usr/local/bin", "/usr/bin", "/bin"]
    environment = {
        "PATH": ":".join(dict.fromkeys(str(entry) for entry in path)),
        "HOME": str(session),
        "USER": os.environ.get("USER", "agent"),
        "SHELL": "/bin/bash",
        "LANG": "C.UTF-8",
        "TERM": "xterm-256color",
        "TMPDIR": str(tmp), "TEMP": str(tmp), "TMP": str(tmp),
        "XDG_CACHE_HOME": str(cache),
        "XDG_CONFIG_HOME": str(session / ".config"),
        "XDG_DATA_HOME": str(session / ".local/share"),
        "TORCH_HOME": str(cache / "torch"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "MPLCONFIGDIR": str(cache / "matplotlib"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PIP_NO_INDEX": "1",
        "PYTHONNOUSERSITE": "1",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        **{key: str(value) for key, value in toolset.get("env", {}).items()},
        **{key: str(value) for key, value in config["agents"][name].get("env", {}).items()},
    }
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        environment["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    credentials = [str(source) for _, source in home_files(config, name)] if network else []
    return {
        "enabled": bool(sandbox.get("enabled", True)),
        "ro": existing([*sandbox["system_ro"], *toolset.get("ro", []), *install["ro"],
                        run_dir / "input", run_dir / "task", *ro_extra]),
        "rw": existing([*sandbox["system_rw"], workspace, session]),
        "ro_files": credentials,
        "env_passthrough": list(config["agents"][name].get("passthrough_env", [])) if network else [],
        "connect_ports": list(sandbox["connect_ports"]) if network else [],
        "env": environment,
        "cwd": str(workspace),
    }


def sandboxed(policy_path: Path, command: list[str]) -> list[str]:
    return [sys.executable, str(SANDBOX), "--policy", str(policy_path), "--", *command]


def last_session(log_path: Path) -> str | None:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    for line in reversed(text.splitlines()):
        if line.startswith("{"):
            try:
                value = json.loads(line)
            except ValueError:
                continue
            return value.get("session_id") or value.get("thread_id")
    return None


def transient(log_path: Path) -> bool:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    return bool(TRANSIENT.search(text[-4000:]))


def agent_command(run_dir: Path, job: dict, config: dict, toolset: dict, ro_extra: tuple[str, ...] = (),
                  session_id: str | None = None, resume: Path | None = None, tag: str = "") -> tuple[Path, list[str]]:
    name, model, effort = job["agent"], job["model"], job["effort"]
    cli = get_agent(name)
    install = agent_install(config, name)
    policy = sandbox_policy(run_dir, config, name, toolset, ro_extra)
    policy_path = run_dir / f"sandbox{tag}.json"
    policy_path.write_text(json.dumps(policy, indent=2) + "\n")
    workspace = str(run_dir / "workspace")
    message = resume if resume is not None else run_dir / "task" / "TASK.md"
    if resume is not None:
        inner = cli.resume_command(install["executable"], str(message), workspace, model, effort, session_id)
    else:
        inner = cli.command(install["executable"], str(message), workspace, model, effort, session_id)
    return policy_path, inner


def run_agent(run_dir: Path, job: dict, config: dict, toolset: dict, ro_extra: tuple[str, ...] = (),
              session_id: str | None = None, resume: Path | None = None, tag: str = "") -> dict:
    name, model, effort = job["agent"], job["model"], job["effort"]
    cli = get_agent(name)
    executable = agent_install(config, name)["executable"]
    link_home_files(run_dir, config, name)
    policy_path, inner = agent_command(run_dir, job, config, toolset, ro_extra, session_id, resume, tag)
    timeout = int(config["timeout_sec"])
    workspace = str(run_dir / "workspace")
    message = resume if resume is not None else run_dir / "task" / "TASK.md"
    logs = [run_dir / "logs" / f"agent{tag}.log"]
    record: dict = {"agent_command": inner}
    started = time.time()
    record["agent_exit"] = run_process(sandboxed(policy_path, inner), logs[0], timeout)
    retries = []
    while record["agent_exit"] not in (0, 124) and len(retries) < len(RESUME_WAIT_SEC) and transient(logs[-1]):
        session = session_id or last_session(logs[-1])
        if name == "claude" and not session:
            break
        wait = RESUME_WAIT_SEC[len(retries)]
        log(f"the agent stopped on an API error; resuming its session in {wait} s")
        time.sleep(wait)
        retry_message = run_dir / "task" / f"continue{tag}.md"
        retry_message.write_text(CONTINUE_MESSAGE + Path(message).read_text(encoding="utf-8"), encoding="utf-8")
        logs.append(run_dir / "logs" / f"agent{tag}_retry{len(retries) + 1}.log")
        command = cli.resume_command(executable, str(retry_message), workspace, model, effort, session)
        record["agent_exit"] = run_process(sandboxed(policy_path, command), logs[-1], timeout)
        retries.append({"log": logs[-1].name, "exit": record["agent_exit"]})
    if retries:
        record["agent_retries"] = retries
    record["agent_seconds"] = round(time.time() - started, 1)
    unlink_home_files(run_dir, config, name)
    return record
