from __future__ import annotations

import argparse
import ctypes
import json
import os

SYS_CREATE_RULESET, SYS_ADD_RULE, SYS_RESTRICT_SELF = 444, 445, 446
PR_SET_NO_NEW_PRIVS = 38
RULE_PATH_BENEATH, RULE_NET_PORT = 1, 2

FS = {name: 1 << bit for bit, name in enumerate((
    "EXECUTE", "WRITE_FILE", "READ_FILE", "READ_DIR", "REMOVE_DIR", "REMOVE_FILE",
    "MAKE_CHAR", "MAKE_DIR", "MAKE_REG", "MAKE_SOCK", "MAKE_FIFO", "MAKE_BLOCK",
    "MAKE_SYM", "REFER", "TRUNCATE",
))}
FS_ALL = sum(FS.values())
FS_RO = FS["EXECUTE"] | FS["READ_FILE"] | FS["READ_DIR"]
FS_RW = FS_ALL
FS_FILE_RO = FS["EXECUTE"] | FS["READ_FILE"]
NET_BIND, NET_CONNECT = 1 << 0, 1 << 1


class RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]


class PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class NetPortAttr(ctypes.Structure):
    _fields_ = [("allowed_access", ctypes.c_uint64), ("port", ctypes.c_uint64)]


libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long


def check(result: int, what: str) -> int:
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, f"{what}: {os.strerror(error)}")
    return result


def abi_version() -> int:
    return libc.syscall(SYS_CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(1))


def add_path(ruleset: int, path: str, access: int) -> None:
    fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
    try:
        attr = PathBeneathAttr(access, fd)
        check(libc.syscall(SYS_ADD_RULE, ruleset, RULE_PATH_BENEATH, ctypes.byref(attr), 0), f"rule {path}")
    finally:
        os.close(fd)


def restrict(policy: dict) -> None:
    abi = abi_version()
    if abi < 4:
        raise SystemExit(f"Landlock ABI {abi} < 4 (Linux 6.7+ with landlock in the LSM list is required); "
                         f"set [sandbox] enabled = false in the config to run the agent without a sandbox")
    attr = RulesetAttr(FS_ALL, NET_BIND | NET_CONNECT)
    ruleset = check(libc.syscall(SYS_CREATE_RULESET, ctypes.byref(attr), ctypes.sizeof(attr), 0), "create ruleset")
    try:
        for key, access in (("ro", FS_RO), ("rw", FS_RW), ("ro_files", FS_FILE_RO)):
            for path in policy.get(key, []):
                if not os.path.exists(path):
                    raise SystemExit(f"sandbox: {key} path does not exist: {path}")
                add_path(ruleset, path, access)
        for port in policy.get("connect_ports", []):
            rule = NetPortAttr(NET_CONNECT, int(port))
            check(libc.syscall(SYS_ADD_RULE, ruleset, RULE_NET_PORT, ctypes.byref(rule), 0), f"port {port}")
        check(libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "no_new_privs")
        check(libc.syscall(SYS_RESTRICT_SELF, ruleset, 0), "restrict self")
    finally:
        os.close(ruleset)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a command under a Landlock policy.")
    parser.add_argument("--policy", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("no command given")
    with open(args.policy, encoding="utf-8") as handle:
        policy = json.load(handle)
    environment = {str(key): str(value) for key, value in policy.get("env", {}).items()}
    for key in policy.get("env_passthrough", []):
        if os.environ.get(key):
            environment[key] = os.environ[key]
    for key, path in policy.get("env_from_files", {}).items():
        with open(path, encoding="utf-8") as handle:
            environment[str(key)] = handle.read().strip()
    if policy.get("cwd"):
        os.chdir(policy["cwd"])
    if policy.get("enabled", True):
        restrict(policy)
    os.execvpe(command[0], command, environment)


if __name__ == "__main__":
    main()
