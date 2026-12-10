from __future__ import annotations

import shlex
from dataclasses import dataclass

CODEX_DISABLED = ("plugins", "remote_plugin", "apps", "browser_use", "browser_use_external",
                  "in_app_browser", "computer_use", "image_generation")


@dataclass(frozen=True)
class Agent:
    name: str
    efforts: tuple[str, ...]
    session_dir: str

    def command(self, executable: str, task_path: str, workspace: str, model: str, effort: str,
                session_id: str | None = None) -> list[str]:
        raise NotImplementedError

    def resume_command(self, executable: str, task_path: str, workspace: str, model: str, effort: str,
                       session_id: str | None) -> list[str]:
        raise NotImplementedError


@dataclass(frozen=True)
class ClaudeCode(Agent):
    FLAGS = ('--tools "Bash,Edit,Write,Read,Glob,Grep" --permission-mode dontAsk '
             "--allowedTools Bash Edit Write Read Glob Grep --strict-mcp-config --output-format json")

    def command(self, executable: str, task_path: str, workspace: str, model: str, effort: str,
                session_id: str | None = None) -> list[str]:
        session = f"--session-id {shlex.quote(session_id)} " if session_id else ""
        return ["bash", "-c", f'{shlex.quote(executable)} -p "$(cat {shlex.quote(task_path)})" '
                              f"--model {shlex.quote(model)} --effort {shlex.quote(effort)} {session}{self.FLAGS}"]

    def resume_command(self, executable: str, task_path: str, workspace: str, model: str, effort: str,
                       session_id: str | None) -> list[str]:
        return ["bash", "-c", f'{shlex.quote(executable)} -p "$(cat {shlex.quote(task_path)})" '
                              f"--resume {shlex.quote(str(session_id))} --model {shlex.quote(model)} "
                              f"--effort {shlex.quote(effort)} {self.FLAGS}"]


@dataclass(frozen=True)
class Codex(Agent):
    def flags(self, model: str, effort: str) -> str:
        disabled = " ".join(f"--disable {feature}" for feature in CODEX_DISABLED)
        reasoning = shlex.quote(f'model_reasoning_effort="{effort}"')
        return (f"--model {shlex.quote(model)} -c {reasoning} -c web_search=\"disabled\" {disabled} "
                f"--dangerously-bypass-approvals-and-sandbox --skip-git-repo-check")

    def command(self, executable: str, task_path: str, workspace: str, model: str, effort: str,
                session_id: str | None = None) -> list[str]:
        return ["bash", "-c", f'{shlex.quote(executable)} exec "$(cat {shlex.quote(task_path)})" '
                              f"{self.flags(model, effort)} -C {shlex.quote(workspace)} --json"]

    def resume_command(self, executable: str, task_path: str, workspace: str, model: str, effort: str,
                       session_id: str | None) -> list[str]:
        return ["bash", "-c", f'{shlex.quote(executable)} exec resume --last "$(cat {shlex.quote(task_path)})" '
                              f"{self.flags(model, effort)} --json"]


AGENTS: dict[str, Agent] = {
    "codex": Codex(name="codex", efforts=("low", "medium", "high", "xhigh", "max", "ultra"),
                   session_dir=".codex/sessions"),
    "claude": ClaudeCode(name="claude", efforts=("low", "medium", "high", "xhigh", "max"),
                         session_dir=".claude/projects"),
}


def get_agent(name: str) -> Agent:
    if name not in AGENTS:
        raise KeyError(f"unknown agent {name!r}; known: {sorted(AGENTS)}")
    return AGENTS[name]
