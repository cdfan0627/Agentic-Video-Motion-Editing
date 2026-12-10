# Tools

These are the only tools available. Their repositories, environments and checkpoints are read-only.
Import them by adding the repository to `sys.path`, or run their scripts with `python`.
Write all outputs to your workspace.

`python` is `{{tools.python}}`. It has PyTorch with CUDA, torchvision, NumPy, OpenCV, Pillow, Matplotlib, einops, timm and tqdm, and the dependencies of SAM 3.1 and AllTracker. ViPE and Depth Pro 2 have their own environment (see below). SciPy, scikit-image and scikit-learn are not installed.
`ffmpeg` and `ffprobe` are installed.

## SAM 3.1: promptable segmentation and video object tracking

- Repository: `{{tools.sam3}}` (package `sam3`)
- Checkpoint: `{{tools.sam3_checkpoint}}`
- BPE vocabulary: `{{tools.sam3}}/sam3/assets/bpe_simple_vocab_16e6.txt.gz`
- Entry point: `sam3.model_builder.build_sam3_multiplex_video_predictor(checkpoint_path=...)`
- Usage: `examples/sam3.1_video_predictor_example.ipynb`, `RELEASE_SAM3p1.md` and `README.md` in the repository.
  The predictor takes text prompts such as `person` or `football`, plus point or box prompts, and propagates per-object masks through the video.
- Environment notes:
  - FlashAttention 3 is not installed. Pass `use_fa3=False` and leave `compile=False`.
  - Pass `checkpoint_path` explicitly. Hugging Face is offline.
  - In this version, the multiplex predictor's `init_state` does not accept `offload_state_to_cpu`, but a caller passes `offload_state_to_cpu=False`.
    If you hit that error, wrap `model.model.init_state` to drop the argument when it is false.

## AllTracker: dense / long-range point tracking

- Repository: `{{tools.alltracker}}` (modules `nets`, `utils`)
- Checkpoint: `{{tools.alltracker_checkpoint}}`
- Usage: `demo.py` in the repository.
  It estimates the flow from a query frame to every other frame, which gives the trajectories of all query-frame pixels, with visibility and confidence.
  Pass the local checkpoint with `--ckpt_init`, or load it the way `demo.py` does when `--ckpt_init` is set.
  Do not use the URL fallback, because downloads are not allowed.
- `demo.py` tracks forward from `--query_frame`. To track backward, reverse the frame order.

## ViPE: camera intrinsics, camera poses and dense metric depth

- Run: `bash {{paths.tools}}/run_vipe.sh <video.mp4> <out_dir>` (about 3 to 8 minutes for a short clip; it uses the GPU).
  It runs ViPE's default pipeline with Depth Pro 2 H+ as the depth model and writes `<out_dir>/vipe.npz`.
  Extra arguments are passed to ViPE as Hydra overrides.
- ViPE has its own environment; `python` cannot import it. Read `vipe.npz` with NumPy:
  - `depth` `[F, H, W]` float32: metric depth in meters along the camera's optical axis, at the video's resolution; NaN where unknown.
  - `intrinsics` `[F, 4]`: `fx, fy, cx, cy` in pixels.
  - `cam_to_world` `[F, 4, 4]`: camera-to-world transforms in the OpenCV convention (x right, y down, z forward). The world frame is the first frame's camera.
  - `instance_mask` `[F, H, W]` uint8 and `instance_labels`: masks of detected dynamic objects (0 is background), with each label's phrase.
- Monocular depth is an estimate.

## Depth Pro 2: per-frame metric depth

- Run: `bash {{paths.tools}}/run_depthpro2.sh <video.mp4 | image | folder> <out_dir>` (under a minute for a short clip).
  It runs Depth Pro 2 H+ and writes `<out_dir>/depthpro2.npz` with `depth` `[F, H, W]` (meters along the optical axis) and `focallength_px` `[F]`, plus a colored depth video in `<out_dir>/raw/`.
  Extra arguments are passed to `depth-pro-2 predict` (for example `--mode unbuffered`, `--window`).
- The focal length is estimated from the video, so its depth scale can differ from ViPE's. It gives no camera poses.
