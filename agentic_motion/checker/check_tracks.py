from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

SOURCE = ("source_track", "source_tracks_2d.npz")
TARGET = ("target_track", "target_tracks_2d.npz")
COMMON_KEYS = ("tracks_xy", "valid", "visible", "track_ids", "object_ids", "object_labels", "joint_names",
               "is_background", "added_for_edit", "fps", "width", "height", "frame_indices", "timestamps_seconds")
SOURCE_KEYS = COMMON_KEYS + ("queries_txy", "llm_placed")
TARGET_KEYS = COMMON_KEYS + ("edited",)
IDENTITY_KEYS = ("track_ids", "object_ids", "object_labels", "joint_names", "is_background", "added_for_edit")
JUMP_WARN_PX = 60.0
SAME_PX = 0.1
HINT_PX = 3.0


def video_info(path: Path) -> dict:
    try:
        output = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
             "stream=width,height,r_frame_rate,nb_read_frames", "-of", "json", str(path)], text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"cannot open video {path}: {exc}")
    stream = json.loads(output)["streams"][0]
    numerator, denominator = (int(value) for value in stream["r_frame_rate"].split("/"))
    return dict(frames=int(stream["nb_read_frames"]), fps=numerator / denominator,
                width=int(stream["width"]), height=int(stream["height"]))


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)


def load(path: Path, report: Report, label: str) -> dict | None:
    if not path.is_file():
        report.error(f"{label}: missing {path}")
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}
    except Exception as exc:
        report.error(f"{label}: cannot load {path.name} without pickle: {exc}")
        return None


def check_one(data: dict, keys: tuple[str, ...], video: dict, report: Report, label: str) -> bool:
    missing = [key for key in keys if key not in data]
    if missing:
        report.error(f"{label}: missing keys {missing}")
        return False
    xy, valid, visible = data["tracks_xy"], data["valid"], data["visible"]
    if xy.ndim != 3 or xy.shape[2] != 2:
        report.error(f"{label}: tracks_xy must be [F, N, 2], got {xy.shape}")
        return False
    frames, count = xy.shape[:2]
    ok = True

    def expect(condition: bool, message: str) -> None:
        nonlocal ok
        if not condition:
            report.error(f"{label}: {message}")
            ok = False

    expect(xy.dtype == np.float32, f"tracks_xy dtype must be float32, got {xy.dtype}")
    expect(count >= 1, "no tracks")
    masks = [("valid", valid), ("visible", visible)] + [(name, data[name]) for name in ("edited", "llm_placed") if name in keys]
    for name, mask in masks:
        expect(mask.dtype == np.bool_, f"{name} dtype must be bool, got {mask.dtype}")
        expect(mask.shape == (frames, count), f"{name} shape must be {(frames, count)}, got {mask.shape}")
    for name in IDENTITY_KEYS:
        expect(data[name].shape == (count,), f"{name} shape must be {(count,)}, got {data[name].shape}")
    expect(data["track_ids"].dtype.kind == "U", "track_ids must be strings")
    expect(data["object_labels"].dtype.kind == "U", "object_labels must be strings")
    expect(data["joint_names"].dtype.kind == "U", "joint_names must be strings")
    expect(data["object_ids"].dtype.kind in "iu", "object_ids must be integers")
    for name in ("is_background", "added_for_edit"):
        expect(data[name].dtype == np.bool_, f"{name} dtype must be bool, got {data[name].dtype}")
    if not ok:
        return False

    ids = data["track_ids"].tolist()
    expect(len(set(ids)) == len(ids), "track_ids must be unique")
    expect(frames == video["frames"], f"F = {frames} but the video has {video['frames']} frames")
    for key in ("width", "height", "fps"):
        value = np.asarray(data[key])
        expect(value.shape == (), f"{key} must be a scalar")
        if value.shape == ():
            expect(np.isclose(float(value), video[key], atol=1e-4), f"{key} = {value} but the video has {video[key]}")
    expect(np.array_equal(data["frame_indices"], np.arange(frames)), "frame_indices must be arange(F)")
    expect(np.allclose(data["timestamps_seconds"], np.arange(frames) / video["fps"], atol=1e-6),
           "timestamps_seconds must be frame_indices / fps")
    for object_id in np.unique(data["object_ids"]):
        labels = set(data["object_labels"][data["object_ids"] == object_id].tolist())
        expect(len(labels) == 1, f"object {object_id} has several labels {sorted(labels)}")
    background = data["is_background"]
    if background.any():
        objects = np.unique(data["object_ids"][background])
        expect(len(objects) == 1, f"background points belong to several objects {objects.tolist()}")
        expect(set(data["object_labels"][background].tolist()) == {"background"},
               "background points must have object label 'background'")
        expect(not np.isin(data["object_ids"][~background], objects).any(),
               "the background object also holds non-background points")
    expect((data["object_labels"][~background] != "background").all(),
           "only background points may have object label 'background'")
    if not background.any():
        report.warn(f"{label}: no background points")

    valid, visible = valid.astype(bool), visible.astype(bool)
    finite = np.isfinite(xy).all(-1)
    inside = finite & (xy[..., 0] >= 0) & (xy[..., 0] < video["width"]) & (xy[..., 1] >= 0) & (xy[..., 1] < video["height"])
    bad = valid & ~inside
    expect(not bad.any(), f"{int(bad.sum())} valid points are non-finite or outside the image, e.g. (frame, track) "
                          f"{np.argwhere(bad)[:3].tolist()}")
    stray = ~valid & ~np.isnan(xy).all(-1)
    expect(not stray.any(), f"{int(stray.sum())} invalid points are not NaN, e.g. {np.argwhere(stray)[:3].tolist()}")
    unlocalized = visible & ~valid
    expect(not unlocalized.any(), f"{int(unlocalized.sum())} points are visible but not valid")
    if "llm_placed" in keys:
        expect(not (data["llm_placed"] & ~valid).any(), "llm_placed is set at invalid points")
    added = data["added_for_edit"]
    expect(not (added & background).any(), "a background point cannot be added_for_edit")
    if label == "source":
        expect(not valid[:, added].any(), "added_for_edit tracks must be invalid (NaN) in every source frame")
    else:
        never = added & ~valid.any(axis=0)
        expect(not never.any(), f"added_for_edit tracks never valid in the target: {np.array(ids)[never].tolist()}")

    for j, track in enumerate(ids):
        if not valid[:, j].any() and not (label == "source" and added[j]):
            report.warn(f"{label}: track {track} is never valid")
        step = np.linalg.norm(np.diff(xy[:, j], axis=0), axis=-1)
        both = valid[1:, j] & valid[:-1, j]
        if both.any() and np.nanmax(np.where(both, step, np.nan)) > JUMP_WARN_PX:
            frame = int(np.nanargmax(np.where(both, step, np.nan)))
            report.warn(f"{label}: track {track} jumps {step[frame]:.0f}px between frames {frame} and {frame + 1}")
    return ok


def check_queries(data: dict, report: Report) -> None:
    queries = data["queries_txy"]
    xy, valid = data["tracks_xy"], data["valid"].astype(bool)
    if queries.shape != (xy.shape[1], 3):
        report.error(f"source: queries_txy shape must be {(xy.shape[1], 3)}, got {queries.shape}")
        return
    for j, (frame, x, y) in enumerate(queries):
        track = data["track_ids"][j]
        if data["added_for_edit"][j]:
            if not np.isnan(queries[j]).all():
                report.error(f"source: added_for_edit track {track} must have a NaN query row")
            continue
        if not np.isfinite([frame, x, y]).all() or frame != int(frame) or not 0 <= frame < xy.shape[0]:
            report.error(f"source: track {track} has an invalid query {queries[j].tolist()}")
            continue
        frame = int(frame)
        if not valid[frame, j]:
            report.error(f"source: track {track} is not valid at its query frame {frame}")
        elif np.linalg.norm(xy[frame, j] - [x, y]) > 1.0:
            report.error(f"source: track {track} does not pass through its query at frame {frame}")


def check_pair(source: dict, target: dict, report: Report) -> None:
    for key in IDENTITY_KEYS:
        if not np.array_equal(source[key], target[key]):
            report.error(f"target: {key} differs from the source (same values, same order required)")
            return
    if source["tracks_xy"].shape != target["tracks_xy"].shape:
        report.error("target: tracks_xy shape differs from the source")
        return
    sx, tx = source["tracks_xy"], target["tracks_xy"]
    edited = target["edited"].astype(bool)
    both = source["valid"].astype(bool) & target["valid"].astype(bool)
    moved = both & (np.linalg.norm(tx - sx, axis=-1) > SAME_PX)
    unflagged = moved & ~edited
    if unflagged.any():
        report.error(f"target: {int(unflagged.sum())} points differ from the source but are not marked edited, "
                     f"e.g. {np.argwhere(unflagged)[:3].tolist()}")
    dropped = source["valid"].astype(bool) & ~target["valid"].astype(bool) & ~edited
    if dropped.any():
        report.error(f"target: {int(dropped.sum())} source-valid points are invalid in the target but not marked edited")
    background = source["is_background"].astype(bool)
    if background.any():
        same_valid = np.array_equal(source["valid"][:, background], target["valid"][:, background])
        same_xy = np.allclose(sx[:, background], tx[:, background], atol=SAME_PX, equal_nan=True)
        if not (same_valid and same_xy):
            report.error("target: background points must keep the source tracks_xy and valid exactly")
        if edited[:, background].any():
            report.error("target: background points must not be marked edited")
    added = source["added_for_edit"].astype(bool)
    if (target["valid"][:, added] & ~edited[:, added]).any():
        report.error("target: added_for_edit tracks must be marked edited wherever they are valid")
    if not edited.any():
        report.warn("target: no point is marked edited")


def check_hints(target: dict, hints_path: Path, report: Report) -> None:
    hints = json.loads(hints_path.read_text(encoding="utf-8"))["hints"]
    xy, valid = target["tracks_xy"], target["valid"]
    names = [str(name) for name in target["track_ids"]]
    for hint in hints:
        frames = np.array([t["frame"] for t in hint["targets"]])
        wanted = np.array([[t["x"], t["y"]] for t in hint["targets"]], dtype=np.float64)
        if frames.max() >= xy.shape[0]:
            report.error(f"hint {hint['id']}: frame {int(frames.max())} is beyond the {xy.shape[0]} target frames")
            continue
        distance = np.linalg.norm(xy[frames].astype(np.float64) - wanted[:, None, :], axis=2)
        distance = np.where(valid[frames], distance, np.inf)
        worst = distance.max(axis=0)
        if not len(worst) or worst.min() > HINT_PX:
            best = int(np.argmin(np.nanmean(np.where(np.isinf(distance), np.nan, distance), axis=0))) \
                if np.isfinite(distance).any() else None
            detail = "" if best is None else (
                f"; closest track {names[best]}: " + ", ".join(
                    f"f{f} {'invalid' if np.isinf(d) else f'{d:.1f} px'}" for f, d in zip(frames, distance[:, best])))
            report.error(f"hint {hint['id']} ({hint.get('label', '')}): no target track is valid and within "
                         f"{HINT_PX:g} px of every hint position (frames {frames.tolist()}){detail}")


def check(workspace: Path, video_path: Path, hints_path: Path | None = None) -> Report:
    report = Report()
    video = video_info(video_path)
    source = load(workspace.joinpath(*SOURCE), report, "source")
    target = load(workspace.joinpath(*TARGET), report, "target")
    source_ok = source is not None and check_one(source, SOURCE_KEYS, video, report, "source")
    target_ok = target is not None and check_one(target, TARGET_KEYS, video, report, "target")
    if source_ok:
        check_queries(source, report)
    if source_ok and target_ok:
        check_pair(source, target, report)
    if hints_path is not None and target_ok:
        check_hints(target, hints_path, report)
    for directory in (SOURCE[0], TARGET[0]):
        if not (workspace / directory / "README.md").is_file():
            report.error(f"{directory}/README.md is missing")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the format of source_track/ and target_track/ in a workspace.")
    parser.add_argument("--workspace", type=Path, default=Path(os.environ.get("AME_WORKSPACE", ".")))
    parser.add_argument("--video", type=Path, default=Path(os.environ["AME_VIDEO"]) if "AME_VIDEO" in os.environ else None)
    parser.add_argument("--hints", type=Path, help="user hints (partial target tracks) the target must meet")
    parser.add_argument("--json", type=Path, help="also write the report as JSON")
    args = parser.parse_args()
    if args.video is None:
        parser.error("--video is required")
    report = check(args.workspace, args.video, args.hints)
    for message in report.errors:
        print("ERROR  ", message)
    for message in report.warnings:
        print("WARNING", message)
    print("PASS" if not report.errors else f"FAIL: {len(report.errors)} error(s)")
    if args.json:
        args.json.write_text(json.dumps(dict(passed=not report.errors, errors=report.errors,
                                             warnings=report.warnings), indent=2) + "\n", encoding="utf-8")
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
