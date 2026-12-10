import sys
from pathlib import Path

import numpy as np
from vipe.utils.io import read_depth_artifacts, read_instance_artifacts, read_instance_phrases

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
stem = next((raw / "pose").glob("*.npz")).stem
pose = np.load(raw / "pose" / f"{stem}.npz")
intr = np.load(raw / "intrinsics" / f"{stem}.npz")
frames = int(max(pose["inds"].max(), intr["inds"].max())) + 1
depth_frames = dict(read_depth_artifacts(raw / "depth" / f"{stem}.zip"))
height, width = next(iter(depth_frames.values())).shape
depth = np.full((frames, height, width), np.nan, np.float32)
for i, d in depth_frames.items():
    depth[i] = d.numpy()
cam_to_world = np.full((frames, 4, 4), np.nan, np.float32)
cam_to_world[pose["inds"]] = pose["data"]
intrinsics = np.full((frames, 4), np.nan, np.float32)
intrinsics[intr["inds"]] = intr["data"]
arrays = dict(depth=depth, cam_to_world=cam_to_world, intrinsics=intrinsics)
mask_zip = raw / "mask" / f"{stem}.zip"
if mask_zip.is_file():
    mask = np.zeros((frames, height, width), np.uint8)
    for i, m in read_instance_artifacts(mask_zip):
        mask[i] = m.numpy()
    phrases = read_instance_phrases(raw / "mask" / f"{stem}.txt")
    labels = np.array([phrases.get(k, "") for k in range(int(mask.max()) + 1)])
    arrays |= dict(instance_mask=mask, instance_labels=labels)
np.savez_compressed(out, **arrays)
print(f"wrote {out}: " + ", ".join(f"{k} {v.shape}" for k, v in arrays.items()))
