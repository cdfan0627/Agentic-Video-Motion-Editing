from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .common import video_info

WIDTH, HEIGHT, FPS, FRAMES = 832, 480, 16, 49
CONTEXT_MAX_FRAMES = 161
SKELETON = [("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
            ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
            ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
            ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
            ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
            ("right_hip", "right_knee"), ("right_knee", "right_ankle")]
TRAIL = 8
HINT_COLORS = [(239, 68, 68), (59, 130, 246), (34, 197, 94), (245, 158, 11), (168, 85, 247), (6, 182, 212)]


def prepare_video(source: Path, destination: Path, start: float = 0.0, frames: int | None = FRAMES) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    info = video_info(source)
    exact = (info["width"], info["height"], info["fps"]) == (WIDTH, HEIGHT, FPS) and start == 0
    if exact and (frames is None or info["frames"] == frames):
        shutil.copyfile(source, destination)
        return video_info(destination)
    limit = frames or CONTEXT_MAX_FRAMES
    command = ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", str(source), "-an",
               "-vf", f"fps={FPS},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT},setsar=1",
               "-frames:v", str(limit), "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(destination)]
    subprocess.run(command, check=True)
    result = video_info(destination)
    if frames is not None and result["frames"] < frames:
        raise ValueError(f"{source} gives only {result['frames']} frames at {FPS} fps from {start:.2f} s; "
                         f"{frames} frames ({frames / FPS:.2f} s) are needed")
    return result


def frames_of(video: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames


def write_video(path: Path, frames: list[np.ndarray], fps: float) -> None:
    height, width = frames[0].shape[:2]
    process = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(path)],
        stdin=subprocess.PIPE)
    for frame in frames:
        process.stdin.write(np.ascontiguousarray(frame).tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}")


def load_tracks(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def color(object_id: int) -> tuple[int, int, int]:
    hue = (object_id * 47) % 180
    bgr = cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(value) for value in bgr)


def draw(frame: np.ndarray, data: dict, t: int, label: str) -> np.ndarray:
    image = frame.copy()
    xy, valid, visible = data["tracks_xy"], data["valid"], data["visible"]
    names, objects = data["joint_names"].tolist(), data["object_ids"]
    for object_id in np.unique(objects):
        index = {names[j]: j for j in np.flatnonzero(objects == object_id)}
        for a, b in SKELETON:
            if a in index and b in index and valid[t, index[a]] and valid[t, index[b]]:
                cv2.line(image, tuple(np.round(xy[t, index[a]]).astype(int)),
                         tuple(np.round(xy[t, index[b]]).astype(int)), color(int(object_id)), 2, cv2.LINE_AA)
    background = data["is_background"]
    for j in range(xy.shape[1]):
        if background[j]:
            if valid[t, j]:
                x, y = np.round(xy[t, j]).astype(int)
                cv2.rectangle(image, (x - 3, y - 3), (x + 3, y + 3), (200, 200, 200), -1 if visible[t, j] else 1)
            continue
        tone = color(int(objects[j]))
        for s in range(max(0, t - TRAIL), t):
            if valid[s, j] and valid[s + 1, j]:
                cv2.line(image, tuple(np.round(xy[s, j]).astype(int)), tuple(np.round(xy[s + 1, j]).astype(int)),
                         tone, 1, cv2.LINE_AA)
        if valid[t, j]:
            point = tuple(np.round(xy[t, j]).astype(int))
            cv2.circle(image, point, 4, tone, -1 if visible[t, j] else 1, cv2.LINE_AA)
            if "llm_placed" in data and data["llm_placed"][t, j]:
                cv2.circle(image, point, 7, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(image, f"{label}  frame {t}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    return image


def render_track_previews(run_dir: Path) -> dict:
    workspace = run_dir / "workspace"
    source = load_tracks(workspace / "source_track" / "source_tracks_2d.npz")
    target = load_tracks(workspace / "target_track" / "target_tracks_2d.npz")
    frames = frames_of(run_dir / "input" / "video.mp4")
    fps = float(source["fps"])
    count = min(len(frames), source["tracks_xy"].shape[0])
    source_frames = [draw(frames[t], source, t, "source") for t in range(count)]
    target_frames = [draw((frames[t] * 0.45).astype(np.uint8), target, t, "target (over original RGB)")
                     for t in range(count)]
    outputs = {"source_overlay": workspace / "source_track" / "tracks_overlay.mp4",
               "target_overlay": workspace / "target_track" / "tracks_overlay.mp4",
               "source_vs_target": workspace / "target_track" / "source_vs_target.mp4"}
    write_video(outputs["source_overlay"], source_frames, fps)
    write_video(outputs["target_overlay"], target_frames, fps)
    write_video(outputs["source_vs_target"], [np.hstack([a, b]) for a, b in zip(source_frames, target_frames)], fps)
    return {key: str(value) for key, value in outputs.items()}


def render_generation(run_dir: Path, generated: Path, comparison: Path | None, overlay: Path) -> None:
    source = load_tracks(run_dir / "workspace" / "source_track" / "source_tracks_2d.npz")
    target = load_tracks(run_dir / "workspace" / "target_track" / "target_tracks_2d.npz")
    original = frames_of(run_dir / "input" / "video.mp4")
    output = frames_of(generated)
    height, width = original[0].shape[:2]
    output = [cv2.resize(frame, (width, height)) if frame.shape[:2] != (height, width) else frame for frame in output]
    count = min(len(original), len(output), source["tracks_xy"].shape[0])
    fps = float(source["fps"])
    if comparison is not None:
        panels = []
        for t in range(count):
            left = draw(original[t], source, t, "SOURCE")
            middle = draw(np.zeros_like(original[t]), target, t, "TARGET TRACKS")
            right = cv2.addWeighted(output[t], 0.75, draw(output[t], target, t, "GENERATED"), 0.25, 0)
            cv2.putText(right, f"GENERATED  frame {t}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
                        cv2.LINE_AA)
            panels.append(np.hstack([left, middle, right]))
        write_video(comparison, panels, fps)
    write_video(overlay, [draw(output[t], target, t, "GENERATED + TARGET TRACKS") for t in range(count)], fps)


def draw_hints(image: np.ndarray, hints: list[dict], frame: int | None = None, active: str | None = None) -> np.ndarray:
    canvas = image.copy()
    for index, hint in enumerate(hints):
        tone = HINT_COLORS[index % len(HINT_COLORS)]
        points = sorted(hint["targets"], key=lambda target: target["frame"])
        for a, b in zip(points, points[1:]):
            cv2.line(canvas, (int(round(a["x"])), int(round(a["y"]))), (int(round(b["x"])), int(round(b["y"]))),
                     tone, 2 if hint["id"] == active else 1, cv2.LINE_AA)
        for target in points:
            center = (int(round(target["x"])), int(round(target["y"])))
            current = frame is not None and target["frame"] == frame
            cv2.circle(canvas, center, 7 if current else 4, tone, -1, cv2.LINE_AA)
            cv2.circle(canvas, center, 7 if current else 4, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"{hint['id']} f{target['frame']}", (center[0] + 8, center[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, f"{hint['id']} f{target['frame']}", (center[0] + 8, center[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def side_by_side(inputs: list[Path], output: Path) -> Path | None:
    inputs = [path for path in inputs if Path(path).is_file()]
    if not inputs:
        return None
    info = video_info(inputs[0])
    graph = "".join(f"[{k}:v]scale={info['width']}:{info['height']},setsar=1[v{k}];" for k in range(len(inputs)))
    graph += "".join(f"[v{k}]" for k in range(len(inputs))) + f"hstack=inputs={len(inputs)},pad=ceil(iw/2)*2:ceil(ih/2)*2[v]"
    command = ["ffmpeg", "-v", "error", "-y", *[item for path in inputs for item in ("-i", str(path))],
               "-filter_complex", graph, "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
               "-r", str(info["fps"]), str(output)]
    if len(inputs) == 1:
        shutil.copyfile(inputs[0], output)
        return output
    result = subprocess.run(command, capture_output=True, text=True)
    return output if result.returncode == 0 and output.is_file() else None
