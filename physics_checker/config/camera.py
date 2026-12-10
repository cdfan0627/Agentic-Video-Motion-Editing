from __future__ import annotations

import json
import operator
from pathlib import Path

import numpy as np

from .world import CAMERA_EXTRINSIC_KEY, CAMERA_INTRINSICS_KEY

ORTHONORMAL_TOL = 1e-4


def _frame_index(frame: int) -> int:
    if isinstance(frame, (bool, np.bool_)):
        raise ValueError("camera frame must be a non-negative integer")
    try:
        value = operator.index(frame)
    except TypeError as exc:
        raise ValueError("camera frame must be a non-negative integer") from exc
    if value < 0:
        raise ValueError("camera frame must be a non-negative integer")
    return value


def at_frame(matrix: np.ndarray, frame: int) -> np.ndarray:
    frame = _frame_index(frame)
    matrix = np.asarray(matrix)
    if matrix.shape in ((3, 3), (4, 4)):
        return matrix
    if matrix.ndim != 3 or matrix.shape[1:] not in ((3, 3), (4, 4)):
        raise ValueError(f"camera matrix shape {matrix.shape} is not a matrix or sequence")
    if frame >= len(matrix):
        raise ValueError(f"camera frame {frame} is outside sequence of {len(matrix)} frames")
    return matrix[frame]


def load_camera(path: str | Path, frame_count: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    name = path.name
    if frame_count is not None:
        frame_count = _frame_index(frame_count)
        if frame_count == 0:
            raise ValueError(f"{name}: video frame count must be positive")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{name}: cannot read camera JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{name}: JSON must be an object")

    matrices: dict[str, np.ndarray] = {}
    lengths = set()
    for key, size in ((CAMERA_INTRINSICS_KEY, 3), (CAMERA_EXTRINSIC_KEY, 4)):
        if key not in payload:
            raise ValueError(f"{name}: {key} is required")
        try:
            matrix = np.asarray(payload[key], dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name}: {key} is not numeric: {exc}") from exc
        if matrix.shape != (size, size):
            if matrix.ndim != 3 or matrix.shape[1:] != (size, size):
                raise ValueError(f"{name}: {key} shape {matrix.shape} is not ({size},{size}) or (F,{size},{size})")
            if len(matrix) == 0:
                raise ValueError(f"{name}: {key} sequence must not be empty")
            if frame_count is not None and len(matrix) != frame_count:
                raise ValueError(f"{name}: {key} frame count {len(matrix)} != video {frame_count}")
            lengths.add(len(matrix))
        if not np.isfinite(matrix).all():
            raise ValueError(f"{name}: {key} must be finite")
        matrices[key] = matrix
    if len(lengths) > 1:
        raise ValueError(f"{name}: intrinsics and extrinsic sequence frame counts disagree")

    intrinsics = matrices[CAMERA_INTRINSICS_KEY]
    if (not np.allclose(intrinsics[..., 2, :], [0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(intrinsics[..., 1, 0], 0, atol=1e-8, rtol=0)
            or np.any(intrinsics[..., 0, 0] <= 0) or np.any(intrinsics[..., 1, 1] <= 0)):
        raise ValueError(f"{name}: intrinsics must be pinhole K with positive focal lengths, K[1,0]=0 and row [0,0,1]")
    extrinsic = matrices[CAMERA_EXTRINSIC_KEY]
    if not np.allclose(extrinsic[..., 3, :], [0, 0, 0, 1], atol=1e-8, rtol=0):
        raise ValueError(f"{name}: extrinsic homogeneous last row must be [0,0,0,1]")
    rotation = extrinsic[..., :3, :3]
    product = np.swapaxes(rotation, -1, -2) @ rotation
    if (np.max(np.abs(product - np.eye(3))) > ORTHONORMAL_TOL
            or np.any(np.linalg.det(rotation) <= 0)):
        raise ValueError(f"{name}: extrinsic rotation block must be a proper orthonormal matrix at every frame")
    return intrinsics, extrinsic


__all__ = ["at_frame", "load_camera"]
