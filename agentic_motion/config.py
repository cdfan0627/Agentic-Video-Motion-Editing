from __future__ import annotations

import copy
import functools
import os
import shutil
import subprocess
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO / "configs" / "default.toml"
PROMPTS = REPO / "prompts"
TOOLS = REPO / "tools"
CHECKER = REPO / "agentic_motion" / "checker"
PHYSICS_CHECKER = REPO / "physics_checker"
SANDBOX = REPO / "agentic_motion" / "sandbox.py"
V2V = REPO / "v2v"


def merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load(path: str | Path | None = None) -> dict:
    config = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    chosen = path or os.environ.get("AME_CONFIG")
    if chosen:
        config = merge(config, tomllib.loads(Path(chosen).expanduser().read_text(encoding="utf-8")))
    return config


def resolve(value: str | Path) -> Path:
    candidate = Path(os.path.expandvars(str(value))).expanduser()
    return candidate if candidate.is_absolute() else REPO / candidate


@functools.lru_cache(maxsize=None)
def python_prefixes(python: str) -> tuple[str, ...]:
    output = subprocess.check_output(
        [python, "-c", "import sys; print(sys.prefix); print(sys.base_prefix)"], text=True)
    return tuple(dict.fromkeys(line.strip() for line in output.splitlines() if line.strip()))


def node_modules_root(path: Path) -> Path | None:
    for parent in path.parents:
        if parent.name == "node_modules":
            return parent
    return None


def agent_install(config: dict, name: str) -> dict:
    settings = config["agents"][name]
    found = shutil.which(os.path.expanduser(settings.get("executable", name)))
    if not found:
        raise SystemExit(f"cannot find the {name} CLI ({settings.get('executable', name)}); install it or set "
                         f"[agents.{name}] executable in the config")
    executable = Path(found).absolute()
    real = executable.resolve()
    read_only = [executable.parent, real.parent]
    modules = node_modules_root(real)
    if modules is not None:
        read_only.append(modules)
    bins = [executable.parent]
    node = shutil.which("node")
    if node and modules is not None:
        node_real = Path(node).resolve()
        if not str(node_real).startswith("/usr/"):
            read_only.append(node_real.parent.parent)
        bins.append(Path(node).absolute().parent)
    read_only += [resolve(path) for path in settings.get("read_only", [])]
    return {"executable": str(executable), "bin": [str(path) for path in dict.fromkeys(bins)],
            "ro": [str(path) for path in dict.fromkeys(read_only)]}


def home_files(config: dict, name: str) -> list[tuple[str, Path]]:
    files = []
    for relative, source in config["agents"][name].get("home_files", []):
        path = resolve(source)
        if path.is_file():
            files.append((relative, path.resolve()))
    return files


def existing(paths) -> list[str]:
    return [str(path) for path in dict.fromkeys(str(resolve(p)) for p in paths) if os.path.exists(path)]
