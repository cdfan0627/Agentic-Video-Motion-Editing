import numpy as np

CAMERA_FILENAME = "camera.json"
MESHES_DIRNAME = "meshes"
DYNAMICS_DIRNAME = "dynamics"
VIDEO_FILENAME = "render.mp4"
NPZ_SUFFIX = ".npz"

CAMERA_INTRINSICS_KEY = "intrinsics"
CAMERA_EXTRINSIC_KEY = "extrinsic"

MESH_VERTICES_KEY = "vertices_{frame:04d}"
MESH_FACES_KEY = "faces_{frame:04d}"

DYNAMICS_POS_KEY = "pos"
DYNAMICS_IDS_KEY = "ids"
DYNAMICS_FACES_KEY = "faces"
DYNAMICS_TETS_KEY = "tets"

TRACER_POINTS = 16384
TRACER_FILENAME = "tracers.npz"

POS_DTYPE = np.float32
FACES_DTYPE = np.int32
INDEX_DTYPE = np.uint16
OBJECT_ID_DTYPE = np.uint16
CAMERA_DTYPE = np.float64
