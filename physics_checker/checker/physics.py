from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .paths import EDITED_DIR, SOLUTION_DIR, WORKSPACE_DIR, WORLD_DIR

PHYSICS_FILE = "physics.json"
NOT_SIMULATED = ("kinematic", "static")
GRAVITY_SCALE, VELOCITY_SCALE, FRICTION_SCALE, RESTITUTION_SCALE = 1.3, 0.7, 0.5, 0.6
TOLERANCE_M, TOLERANCE_FRACTION = 0.01, 0.05


USAGE = """Physics checks of the edit: is the edited motion produced by a simulation?

    python -m checker.physics              # files, pre-edit equality, replay and perturbation (two simulations)
    python -m checker.physics --skip-sim   # only edited_world/physics.json and the pre-edit equality
    python -m checker.physics --json report.json --timeout 3600

The reconstruction (world/) may be animation; the edit must be physics from `edit_start_frame` on.

1. `edited_world/physics.json` follows the schema (with `edit_start_frame`), and every object in
   `edited_world/dynamics/` belongs to a body.
2. Before `edit_start_frame`, every archive of `edited_world/dynamics/` equals the same archive of
   `world/dynamics/` (the edit begins from the reconstruction).
3. Replay: `bash solution/build_edit.sh --simulate-only --physics <unchanged physics.json> --out D`
   reproduces the simulated objects of `edited_world/dynamics/`.
4. Perturbation: the same with gravity, initial velocities, friction and restitution changed; the
   simulated objects must move differently. Animated (keyframed) motion would not.

Neither check judges whether the edit matches the prompt.
"""


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _vector(value: object, size: int = 3) -> bool:
    return isinstance(value, list) and len(value) == size and all(_number(item) for item in value)


def check_manifest(world: Path) -> tuple[dict | None, list[str]]:
    path = world / PHYSICS_FILE
    name = f"{world.name}/{PHYSICS_FILE}"
    if not path.is_file():
        return None, [f"{name}: path is required"]
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, [f"{name}: {exc}"]
    if not isinstance(manifest, dict):
        return None, [f"{name}: must be a JSON object"]
    violations = []
    if not isinstance(manifest.get("engine"), str) or not manifest["engine"].strip():
        violations.append(f"{name}: engine must be a non-empty string")
    if not _vector(manifest.get("gravity")):
        violations.append(f"{name}: gravity must be [gx, gy, gz] in m/s^2")
    if not _number(manifest.get("timestep")) or manifest["timestep"] <= 0:
        violations.append(f"{name}: timestep must be a positive number of seconds")
    if not isinstance(manifest.get("fit"), str) or not manifest["fit"].strip():
        violations.append(f"{name}: fit must describe how the parameters were estimated from the video")
    bodies = manifest.get("bodies")
    if not isinstance(bodies, list) or not bodies:
        return None, violations + [f"{name}: bodies must be a non-empty list"]
    seen: dict[int, str] = {}
    for index, body in enumerate(bodies):
        where = f"{name}: bodies[{index}]"
        if not isinstance(body, dict):
            violations.append(f"{where} must be an object")
            continue
        label = body.get("name")
        if not isinstance(label, str) or not label:
            violations.append(f"{where}.name must be a non-empty string")
        ids = body.get("ids")
        if not isinstance(ids, list) or not ids or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
            violations.append(f"{where}.ids must be a non-empty list of meshes/ ids")
            ids = []
        for oid in ids:
            if oid in seen:
                violations.append(f"{where}.ids: id {oid} also belongs to {seen[oid]!r}")
            seen[oid] = str(label)
        kind = body.get("type")
        if not isinstance(kind, str) or not kind:
            violations.append(f"{where}.type must be a string such as dynamic, kinematic, static, cloth, soft_body, fluid, mpm")
            continue
        if kind == "kinematic" and not (isinstance(body.get("driven_by"), str) and body["driven_by"].strip()):
            violations.append(f"{where}: a kinematic body needs driven_by, saying what drives it and why it is not simulated")
        if kind == "dynamic":
            for key in ("mass", "friction", "restitution"):
                if not _number(body.get(key)) or body[key] < 0 or (key == "mass" and body[key] == 0):
                    violations.append(f"{where}.{key} must be a {'positive' if key == 'mass' else 'non-negative'} number")
            initial = body.get("initial")
            if not isinstance(initial, dict):
                violations.append(f"{where}.initial is required for a dynamic body")
            else:
                for key in ("position", "linear_velocity", "angular_velocity"):
                    if not _vector(initial.get(key)):
                        violations.append(f"{where}.initial.{key} must be [x, y, z]")
                if not _vector(initial.get("orientation"), 4):
                    violations.append(f"{where}.initial.orientation must be a quaternion [w, x, y, z]")
                if not isinstance(initial.get("frame"), int):
                    violations.append(f"{where}.initial.frame must be the video frame of this state")
    if not any(isinstance(body, dict) and body.get("type") not in NOT_SIMULATED for body in bodies):
        violations.append(f"{name}: no simulated body (every body is kinematic or static)")
    return manifest, violations


def simulated_ids(manifest: dict) -> dict[int, str]:
    return {oid: body["name"] for body in manifest["bodies"] if isinstance(body, dict)
            and body.get("type") not in NOT_SIMULATED for oid in body.get("ids", [])}


def dynamics_archives(world: Path) -> dict[str, set[int]]:
    archives = {}
    for path in sorted((world / "dynamics").glob("*.npz")):
        try:
            with np.load(path) as data:
                archives[path.name] = {int(value) for value in data["ids"]}
        except Exception:
            continue
    return archives


def check_consistency(world: Path, manifest: dict) -> tuple[list[str], list[str]]:
    archives = dynamics_archives(world)
    declared = {oid for body in manifest["bodies"] if isinstance(body, dict) for oid in body.get("ids", [])}
    simulated = simulated_ids(manifest)
    listed = set().union(*archives.values()) if archives else set()
    violations = [f"dynamics/{archive}: id {oid} belongs to no body of {PHYSICS_FILE}"
                  for archive, ids in archives.items() for oid in sorted(ids - declared)]
    violations += [f"{PHYSICS_FILE}: simulated body {simulated[oid]!r} (id {oid}) has no dynamics/ archive"
                   for oid in sorted(set(simulated) - listed)]
    return violations, [archive for archive, ids in archives.items() if ids & set(simulated)]


def perturb(manifest: dict) -> tuple[dict, list[str]]:
    changed = copy.deepcopy(manifest)
    notes = []
    if _vector(changed.get("gravity")):
        changed["gravity"] = [value * GRAVITY_SCALE for value in changed["gravity"]]
        notes.append(f"gravity x{GRAVITY_SCALE}")
    for body in changed["bodies"]:
        if not isinstance(body, dict) or body.get("type") in NOT_SIMULATED:
            continue
        initial = body.get("initial") if isinstance(body.get("initial"), dict) else {}
        for key in ("linear_velocity", "angular_velocity"):
            if _vector(initial.get(key)):
                initial[key] = [value * VELOCITY_SCALE for value in initial[key]]
        for key, scale in (("friction", FRICTION_SCALE), ("restitution", RESTITUTION_SCALE)):
            if _number(body.get(key)):
                body[key] = body[key] * scale
    notes.append(f"simulated bodies: initial velocities x{VELOCITY_SCALE}, friction x{FRICTION_SCALE}, "
                 f"restitution x{RESTITUTION_SCALE}")
    return changed, notes


SIM_ENTRY = "build_edit.sh"


def simulate(physics: Path, out: Path, log: Path, timeout: int) -> tuple[bool, str]:
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    command = ["bash", str(SOLUTION_DIR / SIM_ENTRY), "--simulate-only", "--physics", str(physics), "--out", str(out)]
    try:
        with log.open("w", encoding="utf-8") as handle:
            result = subprocess.run(command, cwd=str(SOLUTION_DIR), stdout=handle, stderr=subprocess.STDOUT,
                                    timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout} s ({log})"
    if result.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-5:]
        return False, f"exit {result.returncode} ({log}): " + " | ".join(tail)
    return True, ""


def compare(reference: Path, other: Path, archive: str) -> dict:
    path = other / "dynamics" / archive
    if not path.is_file():
        return {"error": f"{archive} was not written"}
    with np.load(reference / "dynamics" / archive) as data:
        a = np.asarray(data["pos"], dtype=np.float64)
    with np.load(path) as data:
        b = np.asarray(data["pos"], dtype=np.float64)
    if a.shape != b.shape:
        return {"error": f"shape {b.shape} != {a.shape}"}
    valid_a, valid_b = np.isfinite(a).all(-1), np.isfinite(b).all(-1)
    both = valid_a & valid_b
    distance = np.linalg.norm(a - b, axis=-1)[both]
    with np.errstate(all="ignore"):
        extent = float(np.nanmax(np.linalg.norm(np.nanmax(a, 0) - np.nanmin(a, 0), axis=-1)))
    extent = extent if math.isfinite(extent) else 0.0
    return {"rms_m": float(np.sqrt(np.mean(distance ** 2))) if distance.size else 0.0,
            "max_m": float(distance.max()) if distance.size else 0.0,
            "lifetime_mismatch": int((valid_a != valid_b).sum()),
            "motion_extent_m": extent,
            "tolerance_m": max(TOLERANCE_M, TOLERANCE_FRACTION * extent)}


def differs(entry: dict) -> bool:
    return "error" in entry or entry["rms_m"] > entry["tolerance_m"] or entry["lifetime_mismatch"] > 0


def pre_edit_equal(start: int) -> tuple[list[str], dict]:
    violations, report = [], {}
    for path in sorted((EDITED_DIR / "dynamics").glob("*.npz")):
        source = WORLD_DIR / "dynamics" / path.name
        if not source.is_file():
            continue
        try:
            with np.load(path) as data:
                edited = np.asarray(data["pos"], dtype=np.float64)
            with np.load(source) as data:
                original = np.asarray(data["pos"], dtype=np.float64)
        except Exception:
            continue
        if edited.shape[1] < original.shape[1] or edited.shape[0] != original.shape[0]:
            violations.append(f"{EDITED_DIR.name}/dynamics/{path.name}: shape {edited.shape} cannot hold the "
                              f"reconstruction's {original.shape} (same frames, column j = the same point)")
            continue
        a, b = original[:start], edited[:start, :original.shape[1]]
        same_nan = np.array_equal(np.isnan(a), np.isnan(b))
        gap = float(np.nanmax(np.abs(a - b))) if start and np.isfinite(a - b).any() else 0.0
        report[path.name] = {"max_gap_m": gap, "same_lifetimes": same_nan}
        if not same_nan or gap > 1e-4:
            violations.append(f"{EDITED_DIR.name}/dynamics/{path.name}: frames 0..{start - 1} differ from "
                              f"{WORLD_DIR.name}/dynamics/{path.name} (max {gap:.4f} m); before edit_start_frame "
                              f"the edited world equals the reconstruction")
    return violations, report


def run(skip_sim: bool, timeout: int) -> dict:
    report: dict = {"violations": []}
    manifest, violations = check_manifest(EDITED_DIR)
    report["violations"] += violations
    if manifest is None:
        return report | {"passed": False}
    frames = None
    try:
        with np.load(sorted((EDITED_DIR / "dynamics").glob("*.npz"))[0]) as data:
            frames = data["pos"].shape[0]
    except Exception:
        pass
    start = manifest.get("edit_start_frame")
    if not isinstance(start, int) or isinstance(start, bool) or start < 0 or (frames and start >= frames):
        report["violations"].append(f"{EDITED_DIR.name}/{PHYSICS_FILE}: edit_start_frame must be the first video frame "
                                    f"of the edit, an integer in [0, {frames or 'F'})")
        start = None
    consistency, archives = check_consistency(EDITED_DIR, manifest)
    report["violations"] += [f"{EDITED_DIR.name}: {violation}" for violation in consistency]
    report["simulated_archives"] = archives
    if not archives and not report["violations"]:
        report["violations"].append(f"no {EDITED_DIR.name}/dynamics/ archive holds a simulated body")
    if start is not None:
        violations, report["pre_edit"] = pre_edit_equal(start)
        report["violations"] += violations
    if skip_sim or report["violations"]:
        return report | {"passed": not report["violations"], "simulation_checked": False}

    work = WORKSPACE_DIR / "tmp" / "physics_check"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    changed, notes = perturb(manifest)
    (work / "replay.json").write_text(json.dumps(manifest, indent=2))
    (work / "perturbed.json").write_text(json.dumps(changed, indent=2))
    report["perturbation"] = notes
    for label in ("replay", "perturbed"):
        ok, error = simulate(work / f"{label}.json", work / label, work / f"{label}.log", timeout)
        if not ok:
            report["violations"].append(f"{label}: {SIM_ENTRY} --simulate-only failed: {error}")
            return report | {"passed": False, "simulation_checked": True}
        report[label] = {archive: compare(EDITED_DIR, work / label, archive) for archive in archives}
    for archive, entry in report["replay"].items():
        if differs(entry):
            detail = entry["error"] if "error" in entry else \
                "rms {:.4f} m > {:.4f} m".format(entry["rms_m"], entry["tolerance_m"])
            report["violations"].append(f"replay: {EDITED_DIR.name}/dynamics/{archive} is not reproduced from "
                                        f"{EDITED_DIR.name}/{PHYSICS_FILE} ({detail})")
    if not any(differs(entry) for entry in report["perturbed"].values()):
        report["violations"].append(
            "perturbation: no simulated object moved differently after changing gravity, initial velocities, "
            "friction and restitution; the edited motion does not come from the simulation")
    report["responding_archives"] = [archive for archive, entry in report["perturbed"].items() if differs(entry)]
    return report | {"passed": not report["violations"], "simulation_checked": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-sim", action="store_true", help="check physics.json only, without simulating")
    parser.add_argument("--timeout", type=int, default=3600, help="seconds allowed for each simulation run")
    parser.add_argument("--json", type=Path, help="also write the report here")
    args = parser.parse_args()
    report = run(args.skip_sim, args.timeout)
    for violation in report["violations"]:
        print(violation)
    for label in ("replay", "perturbed"):
        for archive, entry in report.get(label, {}).items():
            print(f"{label:13} {archive}: " + (entry["error"] if "error" in entry else
                  f"rms {entry['rms_m']:.4f} m, max {entry['max_m']:.4f} m, motion {entry['motion_extent_m']:.3f} m, "
                  f"tolerance {entry['tolerance_m']:.4f} m"))
    print("physics check " + ("passed" if report["passed"] else "FAILED"))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
