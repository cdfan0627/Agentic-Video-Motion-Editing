import sys
from pathlib import Path

import numpy as np

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
files = sorted(p for p in raw.rglob("*.npz"))
if not files:
    raise SystemExit(f"no npz in {raw}")
data = [np.load(p) for p in files]
depth = np.stack([d["depth"].astype(np.float32) for d in data])
focal = np.array([float(d["focallength_px"]) for d in data], np.float32)
np.savez_compressed(out, depth=depth, focallength_px=focal, files=np.array([str(p.relative_to(raw)) for p in files]))
print(f"wrote {out}: depth {depth.shape}, focallength_px {focal.shape}")
