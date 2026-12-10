import numpy as np
import torch
from decord import VideoReader, cpu

HEIGHT = 480
WIDTH = 832
MAX_FRAMES = 49


def load_tracks(path):
    with np.load(path, allow_pickle=False) as data:
        valid = data["valid"].astype(bool)
        visible = data["visible"].astype(bool) & valid
        xy = np.where(valid[..., None], data["tracks_xy"], -1.0).astype(np.float64)
        object_ids = data["object_ids"].astype(int)
        track_ids = data["track_ids"].tolist()
    uv = xy.astype(np.float32)
    assert uv.ndim == 3 and uv.shape[-1] == 2
    assert visible.shape == uv.shape[:2]
    assert object_ids.shape == (uv.shape[1],)
    return uv, visible, object_ids.astype(np.int64), track_ids


def read_video(path, idx, height=HEIGHT, width=WIDTH):
    probe = VideoReader(path, ctx=cpu(0))
    native_h, native_w = probe[0].shape[0], probe[0].shape[1]
    del probe
    reader = VideoReader(path, width=width, height=height, ctx=cpu(0))
    frames = reader.get_batch(idx).asnumpy()
    frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    frames = (frames - 0.5) / 0.5
    assert frames.shape == (len(idx), 3, height, width)
    return frames, native_w, native_h


def frame_count(total_frames, max_frames=MAX_FRAMES):
    n = 4 * int(round(min(max_frames, total_frames) // 4)) + 1
    while n % 4 != 1 or n > total_frames:
        n -= 1
    assert n >= 1
    return n


def identity_rows(uvz, vis):
    rows = (1000 * uvz[..., :2].to(dtype=torch.float64)).to(dtype=torch.long)
    shape = rows.shape
    rows = rows.reshape((-1, 2))
    rows[torch.logical_not(vis.flatten()), :] = 0
    rows = rows.reshape(shape).permute((1, 0, 2))
    return rows.reshape((rows.shape[0], -1))


def empty_sample(source_video, total_frames, height, width):
    num_frames = frame_count(total_frames)
    idx = np.arange(num_frames)
    reference, _, _ = read_video(source_video, idx, height, width)
    return {
        "reference": reference,
        "uvz_video": torch.empty((num_frames, 0, 3), dtype=torch.float32),
        "uvz_reference": torch.empty((num_frames, 0, 3), dtype=torch.float32),
        "uv_video_long": torch.empty((num_frames, 0, 2), dtype=torch.long),
        "uv_reference_long": torch.empty((num_frames, 0, 2), dtype=torch.long),
        "vis_video": torch.empty((num_frames, 0), dtype=torch.bool),
        "vis_reference": torch.empty((num_frames, 0), dtype=torch.bool),
        "instance_id": torch.empty((0, 2 * num_frames), dtype=torch.long),
        "H": height,
        "W": width,
        "num_frames": num_frames,
    }


def build_sample(source_video, source_tracks, target_tracks, seed=0, height=HEIGHT, width=WIDTH):
    source_video = str(source_video)
    source_uv, source_vis, p2o, source_ids = load_tracks(source_tracks)
    target_uv, target_vis, p2o_t, target_ids = load_tracks(target_tracks)
    assert source_ids == target_ids, "source and target tracks must share track_ids in the same order"
    assert source_uv.shape == target_uv.shape, "source/target tracks must be index-aligned"
    assert np.array_equal(p2o, p2o_t)
    total_frames = min(source_uv.shape[0], target_uv.shape[0])
    if source_uv.shape[1] == 0:
        return empty_sample(source_video, total_frames, height, width)

    num_frames = frame_count(total_frames)
    idx = np.arange(num_frames)
    reference, native_w, native_h = read_video(source_video, idx, height, width)

    scale = np.array([width / native_w, height / native_h], dtype=np.float32)
    source_uv = source_uv[idx] * scale
    target_uv = target_uv[idx] * scale
    source_vis = source_vis[idx]
    target_vis = target_vis[idx]

    target_vis = (
        target_vis
        & (target_uv[..., 0] >= 0.5)
        & (target_uv[..., 1] >= 0.5)
        & (target_uv[..., 0] + 0.5 < width)
        & (target_uv[..., 1] + 0.5 < height)
    )
    source_vis = (
        source_vis
        & (source_uv[..., 0] >= 0)
        & (source_uv[..., 1] >= 0)
        & (source_uv[..., 0] < width)
        & (source_uv[..., 1] < height)
    )

    uvz_video = torch.from_numpy(np.concatenate([target_uv, np.zeros_like(target_uv[..., :1])], axis=-1))
    uvz_reference = torch.from_numpy(np.concatenate([source_uv, np.zeros_like(source_uv[..., :1])], axis=-1))
    vis_video = torch.from_numpy(target_vis)
    vis_reference = torch.from_numpy(source_vis)
    uvz_video = torch.nan_to_num(uvz_video, nan=-100, posinf=1000000, neginf=-100)
    uvz_reference = torch.nan_to_num(uvz_reference, nan=-100, posinf=1000000, neginf=-100)

    available = torch.nonzero(vis_video.any(dim=0)).flatten()
    assert available.numel() > 0, "no target track is visible inside the frame"
    generator = torch.Generator().manual_seed(seed)
    available = available[torch.randperm(available.shape[0], generator=generator)]
    uvz_video, vis_video = uvz_video[:, available], vis_video[:, available]
    uvz_reference, vis_reference = uvz_reference[:, available], vis_reference[:, available]

    has_reference = vis_reference.any(dim=0)
    order = torch.cat([torch.nonzero(~has_reference).flatten(), torch.nonzero(has_reference).flatten()], dim=0)
    uvz_video, vis_video = uvz_video[:, order], vis_video[:, order]
    uvz_reference, vis_reference = uvz_reference[:, order], vis_reference[:, order]

    uvz_video[..., 2] = -1.0
    uvz_reference[..., 2] = -1.0

    instance_id = identity_rows(uvz_reference, vis_reference)
    has_source = vis_reference.any(dim=0)
    if not bool(has_source.all()):
        fallback = identity_rows(uvz_video, vis_video)
        instance_id[~has_source] = fallback[~has_source]
    assert (instance_id.abs().sum(dim=1) > 0).all(), "a track hashed to an all-zero code"
    assert instance_id.min() >= 0
    assert instance_id.reshape(-1, 2)[..., 0].max() < 1000 * width
    assert instance_id.reshape(-1, 2)[..., 1].max() < 1000 * height
    assert instance_id.shape == (vis_video.shape[1], uvz_video.shape[0] * 2)

    uv_video_long = torch.round(uvz_video[..., :2]).long()
    vis_video = (
        vis_video
        & (uv_video_long[..., 0] > 0)
        & (uv_video_long[..., 1] > 0)
        & (uv_video_long[..., 0] < width)
        & (uv_video_long[..., 1] < height)
    )
    uv_reference_long = torch.round(uvz_reference[..., :2]).long()
    vis_reference = (
        vis_reference
        & (uv_reference_long[..., 0] > 0)
        & (uv_reference_long[..., 1] > 0)
        & (uv_reference_long[..., 0] < width)
        & (uv_reference_long[..., 1] < height)
    )

    return {
        "reference": reference,
        "uvz_video": uvz_video,
        "uvz_reference": uvz_reference,
        "uv_video_long": uv_video_long,
        "uv_reference_long": uv_reference_long,
        "vis_video": vis_video,
        "vis_reference": vis_reference,
        "instance_id": instance_id,
        "H": height,
        "W": width,
        "num_frames": num_frames,
    }
