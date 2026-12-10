from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from config.camera import at_frame, load_camera

from .paths import EDITED_DIR, SOURCE_TRACK_DIR, TARGET_TRACK_DIR, VIDEO_PATH, WORLD_DIR

NEAR = 1e-3
OCCLUSION_TOL = (0.002, 0.001)
SAME_PX = 0.1
SEED = 0
TRIANGLE_CHUNK = 16384


class World:
    def __init__(self, root: Path, frames: int):
        self.root = root
        self.frames = frames
        self.archives = {path.name: path for path in sorted((root / "dynamics").glob("*.npz"))}
        self.meshes = {int(path.stem): path for path in sorted((root / "meshes").glob("*.npz")) if path.stem.isdigit()}
        self._open = {oid: np.load(path) for oid, path in self.meshes.items()}
        self.moving_ids = set()
        for path in self.archives.values():
            with np.load(path) as data:
                self.moving_ids |= {int(value) for value in data["ids"]}

    def pos(self, archive: str) -> np.ndarray:
        with np.load(self.archives[archive]) as data:
            return np.asarray(data["pos"], dtype=np.float64)

    def ids(self, archive: str) -> set[int]:
        with np.load(self.archives[archive]) as data:
            return {int(value) for value in data["ids"]}

    def mesh(self, oid: int, frame: int) -> tuple[np.ndarray, np.ndarray] | None:
        data = self._open[oid]
        key = f"vertices_{frame:04d}"
        if key not in data.files:
            return None
        return np.asarray(data[key], dtype=np.float64), np.asarray(data[f"faces_{frame:04d}"], dtype=np.int64)

    def triangles(self, frame: int) -> np.ndarray:
        parts = []
        for oid in self.meshes:
            mesh = self.mesh(oid, frame)
            if mesh is not None and len(mesh[1]):
                parts.append(mesh[0][mesh[1]])
        return np.concatenate(parts) if parts else np.zeros((0, 3, 3))


class Camera:
    def __init__(self, path: Path, frames: int):
        self.K, self.E = load_camera(path, frames)

    def project(self, points: np.ndarray, frame: int) -> tuple[np.ndarray, np.ndarray]:
        K, E = at_frame(self.K, frame), at_frame(self.E, frame)
        local = (points - E[:3, 3]) @ E[:3, :3]
        with np.errstate(all="ignore"):
            uv = (local @ K.T)[:, :2] / local[:, 2:3]
        return uv, local[:, 2]

    def centre(self, frame: int) -> np.ndarray:
        return at_frame(self.E, frame)[:3, 3]


USAGE = """Export source / target 2D tracks from world/ and edited_world/.

    python -m checker.export_tracks [--points-per-object 24] [--background-points 48] [--device cuda|cpu]

The tracks are projections of the simulation, not measurements of the video:

* foreground: material points of `dynamics/` (column j of an archive is one point of matter);
  up to `points_per_object` columns per archive, spread by farthest-point sampling. The same
  archive and column in `edited_world/dynamics/` is the same track in the target. An archive that
  only `edited_world/` has is an object the edit adds (`added_for_edit`, NaN in the source);
* background: points sampled on the static meshes (ids no dynamics archive lists), kept where they
  are in view most of the time. They are identical in source and target; only `visible` may differ;
* every point is projected through world/camera.json at each frame (the edited world shares that
  camera). `valid`: in front of the camera and inside the image. `visible`: valid and not occluded,
  by casting a ray from the camera centre to the point against every triangle of that frame's meshes
  (world/ for the source, edited_world/ for the target).

`track_points.json` in the workspace (optional; build.sh replaces world/, so not there) adjusts the selection:

    {"points_per_object": 24, "background_points": 48,
     "objects": {"cue_ball.npz": {"label": "cue ball", "columns": [0, 5, 9], "names": ["top", "left", "right"]},
                 "dust.npz": {"exclude": true}}}

Labels default to the physics.json body owning the archive's ids. Writes
source_track/source_tracks_2d.npz, target_track/target_tracks_2d.npz and target_track/export_report.json;
README.md files already in those directories are kept.
"""


def occluded(points: np.ndarray, centre: np.ndarray, triangles: np.ndarray, device: torch.device) -> np.ndarray:
    result = np.zeros(len(points), dtype=bool)
    if not len(points) or not len(triangles):
        return result
    origin = torch.as_tensor(centre, dtype=torch.float32, device=device)
    target = torch.as_tensor(points, dtype=torch.float32, device=device)
    direction = target - origin
    distance = direction.norm(dim=1)
    limit = 1.0 - torch.clamp(OCCLUSION_TOL[1] * distance, min=OCCLUSION_TOL[0]) / distance.clamp(min=1e-9)
    blocked = torch.zeros(len(points), dtype=torch.bool, device=device)
    tris = torch.as_tensor(triangles, dtype=torch.float32, device=device)
    for start in range(0, len(tris), TRIANGLE_CHUNK):
        chunk = tris[start:start + TRIANGLE_CHUNK]
        v0, e1, e2 = chunk[:, 0], chunk[:, 1] - chunk[:, 0], chunk[:, 2] - chunk[:, 0]
        p = torch.cross(direction[:, None, :].expand(-1, len(chunk), -1), e2[None].expand(len(points), -1, -1), dim=2)
        det = (p * e1[None]).sum(-1)
        valid = det.abs() > 1e-12
        inverse = torch.where(valid, 1.0 / torch.where(valid, det, torch.ones_like(det)), torch.zeros_like(det))
        tvec = origin - v0
        u = (p * tvec[None]).sum(-1) * inverse
        q = torch.cross(tvec, e1, dim=1)
        v = (direction @ q.T) * inverse
        s = (q * e2).sum(-1)[None] * inverse
        hit = valid & (u >= 0) & (v >= 0) & (u + v <= 1) & (s > 1e-6) & (s < limit[:, None])
        blocked |= hit.any(dim=1)
    result[:] = blocked.cpu().numpy()
    return result


def project_all(camera: Camera, positions: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    frames = positions.shape[0]
    uv = np.full(positions.shape[:2] + (2,), np.nan)
    valid = np.zeros(positions.shape[:2], dtype=bool)
    for t in range(frames):
        finite = np.isfinite(positions[t]).all(-1)
        if not finite.any():
            continue
        xy, z = camera.project(positions[t, finite], t)
        ok = np.isfinite(xy).all(-1) & (z > NEAR) & (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
        rows = np.flatnonzero(finite)[ok]
        uv[t, rows], valid[t, rows] = xy[ok], True
    return uv, valid


def visibility(world: World, camera: Camera, positions: np.ndarray, valid: np.ndarray, device: torch.device) -> np.ndarray:
    visible = np.zeros_like(valid)
    for t in range(positions.shape[0]):
        rows = np.flatnonzero(valid[t])
        if len(rows):
            visible[t, rows] = ~occluded(positions[t, rows], camera.centre(t), world.triangles(t), device)
    return visible


def farthest(points: np.ndarray, count: int) -> np.ndarray:
    if len(points) <= count:
        return np.arange(len(points))
    chosen = [int(np.argmin(np.linalg.norm(points - points.mean(0), axis=1)))]
    distance = np.linalg.norm(points - points[chosen[0]], axis=1)
    for _ in range(count - 1):
        chosen.append(int(np.argmax(distance)))
        distance = np.minimum(distance, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return np.array(chosen)


def reference_points(pos: np.ndarray) -> np.ndarray:
    finite = np.isfinite(pos).all(-1)
    best = int(np.argmax(finite.sum(1)))
    points = pos[best].copy()
    for j in np.flatnonzero(~finite[best]):
        frames = np.flatnonzero(finite[:, j])
        points[j] = pos[frames[0], j] if len(frames) else np.nan
    return points


def pick_columns(pos: np.ndarray, in_view: np.ndarray, count: int) -> np.ndarray:
    candidates = np.flatnonzero(in_view.any(0))
    if not len(candidates):
        return candidates
    if len(candidates) > 20000:
        candidates = np.sort(np.random.default_rng(SEED).choice(candidates, 20000, replace=False))
    points = reference_points(pos[:, candidates])
    keep = np.isfinite(points).all(-1)
    return candidates[keep][farthest(points[keep], count)]


def body_labels(root: Path) -> dict[int, str]:
    for name, key in (("physics.json", "bodies"), ("objects.json", "objects")):
        try:
            manifest = json.loads((root / name).read_text(encoding="utf-8"))
            labels = {int(oid): str(item["name"]) for item in manifest.get(key, []) for oid in item.get("ids", [])}
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
        if labels:
            return labels
    return {}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "point"


def background_candidates(world: World, count: int) -> np.ndarray:
    triangles = []
    for oid in world.meshes:
        if oid in world.moving_ids:
            continue
        for t in range(world.frames):
            mesh = world.mesh(oid, t)
            if mesh is not None:
                if len(mesh[1]):
                    triangles.append(mesh[0][mesh[1]])
                break
    if not triangles:
        return np.zeros((0, 3))
    tris = np.concatenate(triangles)
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    if area.sum() <= 0:
        return np.zeros((0, 3))
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(len(tris), size=count, p=area / area.sum())
    a, b = rng.random(count), rng.random(count)
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    t = tris[chosen]
    return t[:, 0] + a[:, None] * (t[:, 1] - t[:, 0]) + b[:, None] * (t[:, 2] - t[:, 0])


def video_meta(path: Path) -> dict:
    import subprocess
    output = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
         "stream=width,height,r_frame_rate,nb_read_frames", "-of", "json", str(path)], text=True)
    stream = json.loads(output)["streams"][0]
    numerator, denominator = (int(value) for value in stream["r_frame_rate"].split("/"))
    return dict(frames=int(stream["nb_read_frames"]), fps=numerator / denominator,
                width=int(stream["width"]), height=int(stream["height"]))


def export(world_dir: Path, edited_dir: Path, video: Path, source_dir: Path, target_dir: Path,
           points_per_object: int | None, background_points: int | None, device: torch.device) -> dict:
    meta = video_meta(video)
    frames, width, height = meta["frames"], meta["width"], meta["height"]
    config = {}
    if (world_dir.parent / "track_points.json").is_file():
        config = json.loads((world_dir.parent / "track_points.json").read_text(encoding="utf-8"))
    per_object = int(points_per_object or config.get("points_per_object", 24))
    n_background = int(background_points if background_points is not None else config.get("background_points", 48))
    overrides = config.get("objects", {})

    source, edited = World(world_dir, frames), World(edited_dir, frames)
    camera = Camera(world_dir / "camera.json", frames)
    labels = body_labels(world_dir) | {oid: name for oid, name in body_labels(edited_dir).items()
                                       if oid not in body_labels(world_dir)}
    report: dict = {"frames": frames, "width": width, "height": height, "objects": [], "dropped": [],
                    "notes": "Projections of the simulated worlds through world/camera.json; visibility by ray casting "
                             "against each frame's meshes."}

    tracks = []
    for added, world, other in ((False, source, edited), (True, edited, source)):
        for archive in world.archives:
            if added and archive in source.archives:
                continue
            option = overrides.get(archive, overrides.get(Path(archive).stem, {}))
            if option.get("exclude"):
                report["dropped"].append({"archive": archive, "reason": "excluded by track_points.json"})
                continue
            pos = world.pos(archive)
            if pos.shape[0] != frames:
                raise SystemExit(f"{world.root.name}/dynamics/{archive}: {pos.shape[0]} frames, the video has {frames}")
            ids = world.ids(archive)
            label = option.get("label") or " + ".join(sorted({labels.get(oid, Path(archive).stem) for oid in ids}))
            if "columns" in option:
                columns = np.asarray(option["columns"], dtype=int)
            else:
                _, in_view = project_all(camera, pos, width, height)
                columns = pick_columns(pos, in_view, per_object)
            names = option.get("names") or [f"{slug(label)}_{k:02d}" for k in range(len(columns))]
            if len(names) != len(columns):
                raise SystemExit(f"track_points.json: {archive} has {len(columns)} columns but {len(names)} names")
            counterpart = other.pos(archive) if archive in other.archives else None
            if counterpart is not None and counterpart.shape[0] != frames:
                raise SystemExit(f"{other.root.name}/dynamics/{archive}: {counterpart.shape[0]} frames, the video has {frames}")
            if counterpart is not None and len(columns) and columns.max() >= counterpart.shape[1]:
                raise SystemExit(f"{archive}: column {int(columns.max())} is missing from {other.root.name}/dynamics/{archive} "
                                 f"({counterpart.shape[1]} columns); column j must be the same material point in both worlds")
            report["objects"].append({"archive": archive, "label": label, "points": int(len(columns)),
                                      "added_for_edit": added, "in_edited_world": counterpart is not None or added})
            for column, name in zip(columns, names):
                mine = pos[:, column]
                theirs = counterpart[:, column] if counterpart is not None else None
                tracks.append(dict(source=None if added else mine, target=mine if added else theirs,
                                   label=label, name=str(name), background=False, added=added, archive=archive))

    if n_background > 0:
        candidates = background_candidates(source, max(2000, 40 * n_background))
        if len(candidates):
            positions = np.repeat(candidates[None], frames, axis=0)
            uv, valid = project_all(camera, positions, width, height)
            steady = valid.mean(0) >= 0.5
            rows = np.flatnonzero(steady)
            if len(rows):
                mean_uv = np.array([np.nanmean(uv[:, j], axis=0) for j in rows])
                rows = rows[farthest(mean_uv, 4 * n_background)]
                seen = visibility(source, camera, positions[:, rows], valid[:, rows], device)
                good = seen.sum(0) >= 0.5 * valid[:, rows].sum(0)
                rows = rows[good]
                if len(rows):
                    mean_uv = np.array([np.nanmean(uv[:, j], axis=0) for j in rows])
                    rows = rows[farthest(mean_uv, n_background)]
            for k, j in enumerate(rows):
                tracks.append(dict(source=positions[:, j], target=positions[:, j], label="background",
                                   name=f"background_{k:02d}", background=True, added=False, archive=None))
            report["background_points"] = int(len(rows))

    count = len(tracks)
    if not count:
        raise SystemExit("no track points: dynamics/ has no columns in view and no static surface is in view")
    nan = np.full((frames, 3), np.nan)
    source_pos = np.stack([t["source"] if t["source"] is not None else nan for t in tracks], axis=1)
    target_pos = np.stack([t["target"] if t["target"] is not None else nan for t in tracks], axis=1)
    s_uv, s_valid = project_all(camera, source_pos, width, height)
    t_uv, t_valid = project_all(camera, target_pos, width, height)
    background = np.array([t["background"] for t in tracks])
    added = np.array([t["added"] for t in tracks])

    keep = (s_valid.any(0) | added) & (s_valid.any(0) | t_valid.any(0))
    for j in np.flatnonzero(~keep):
        report["dropped"].append({"name": tracks[j]["name"], "reason": "never inside the image in the source"
                                  if not added[j] else "never inside the image in the target"})
    tracks = [t for t, k in zip(tracks, keep) if k]
    source_pos, target_pos = source_pos[:, keep], target_pos[:, keep]
    s_uv, s_valid, t_uv, t_valid = s_uv[:, keep], s_valid[:, keep], t_uv[:, keep], t_valid[:, keep]
    background, added = background[keep], added[keep]

    s_visible = visibility(source, camera, source_pos, s_valid, device)
    t_visible = visibility(edited, camera, target_pos, t_valid, device)
    t_uv[:, background], t_valid[:, background] = s_uv[:, background], s_valid[:, background]
    t_visible &= t_valid
    both = s_valid & t_valid
    close = both & (np.linalg.norm(np.nan_to_num(t_uv - s_uv), axis=-1) <= SAME_PX)
    t_uv[close] = s_uv[close]
    edited_mask = (s_valid != t_valid) | (both & ~close)
    edited_mask[:, background] = False
    edited_mask[:, added] = t_valid[:, added]

    label_ids: dict[str, int] = {}
    object_ids = []
    for t in tracks:
        key = "\0background" if t["background"] else t["archive"]
        object_ids.append(label_ids.setdefault(key, len(label_ids)))
    order = sorted(set(object_ids), key=lambda o: (o == label_ids.get("\0background"), o))
    remap = {o: i for i, o in enumerate(order)}
    object_ids = np.array([remap[o] for o in object_ids], dtype=np.int64)

    n = len(tracks)
    queries = np.full((n, 3), np.nan)
    for j in range(n):
        if added[j]:
            continue
        frames_ok = np.flatnonzero(s_visible[:, j]) if s_visible[:, j].any() else np.flatnonzero(s_valid[:, j])
        t0 = int(frames_ok[0])
        queries[j] = (t0, s_uv[t0, j, 0], s_uv[t0, j, 1])
    common = dict(
        track_ids=np.array([f"p{j:03d}" for j in range(n)]),
        object_ids=object_ids,
        object_labels=np.array([t["label"] for t in tracks]),
        joint_names=np.array([t["name"] for t in tracks]),
        is_background=background, added_for_edit=added,
        fps=np.float64(meta["fps"]), width=np.int64(width), height=np.int64(height),
        frame_indices=np.arange(frames, dtype=np.int64),
        timestamps_seconds=np.arange(frames, dtype=np.float64) / meta["fps"],
        source_archive=np.array([t["archive"] or "" for t in tracks]),
    )
    s_xy = np.where(s_valid[..., None], s_uv, np.nan).astype(np.float32)
    t_xy = np.where(t_valid[..., None], t_uv, np.nan).astype(np.float32)
    source_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(source_dir / "source_tracks_2d.npz", tracks_xy=s_xy, valid=s_valid, visible=s_visible & s_valid,
                        queries_txy=queries, llm_placed=np.zeros_like(s_valid),
                        points_3d=source_pos.astype(np.float32), **common)
    np.savez_compressed(target_dir / "target_tracks_2d.npz", tracks_xy=t_xy, valid=t_valid, visible=t_visible,
                        edited=edited_mask, points_3d=target_pos.astype(np.float32), **common)
    report.update(tracks=n, added_for_edit=int(added.sum()), background=int(background.sum()),
                  source_valid_fraction=float(s_valid.mean()), source_visible_fraction=float(s_visible.mean()),
                  target_valid_fraction=float(t_valid.mean()), target_visible_fraction=float(t_visible.mean()),
                  edited_fraction=float(edited_mask.mean()), points_per_object=per_object, device=str(device))
    (target_dir / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--world", type=Path, default=WORLD_DIR)
    parser.add_argument("--edited", type=Path, default=EDITED_DIR)
    parser.add_argument("--video", type=Path, default=VIDEO_PATH)
    parser.add_argument("--source-out", type=Path, default=SOURCE_TRACK_DIR)
    parser.add_argument("--target-out", type=Path, default=TARGET_TRACK_DIR)
    parser.add_argument("--points-per-object", type=int, help="default: <workspace>/track_points.json, else 24")
    parser.add_argument("--background-points", type=int, help="default: track_points.json, else 48")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    report = export(args.world, args.edited, args.video, args.source_out, args.target_out,
                    args.points_per_object, args.background_points, torch.device(args.device))
    print(json.dumps({key: value for key, value in report.items() if key not in ("objects", "dropped", "notes")}, indent=2))
    for entry in report["objects"]:
        print(f"  {entry['archive']}: {entry['label']!r}, {entry['points']} points"
              + (" (added for the edit)" if entry["added_for_edit"] else "")
              + ("" if entry["in_edited_world"] else " (missing from the edited world)"))
    for entry in report["dropped"]:
        print(f"  dropped {entry.get('name') or entry.get('archive')}: {entry['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
