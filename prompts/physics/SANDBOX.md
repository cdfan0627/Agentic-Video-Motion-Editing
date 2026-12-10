
## This machine

You are not in a container: the paths in this file are the real paths of your run, and everything else on the machine is closed to you.

- Your workspace is `{{paths.workspace}}`. Write all outputs there, and intermediate files in `{{paths.tmp}}`.
- `python` is `{{tools.python}}`. It has NumPy, SciPy, PyTorch with CUDA, Taichi, Warp, Trimesh, Pillow and `bpy`.
  `blender` is Blender 5.2. FFmpeg, FFprobe and ImageMagick are installed. A GPU is available.
- The Blender Python API reference is in `{{paths.blender_docs}}`.
- `python -m checker`, `checker.physics`, `checker.preview`, `checker.export_tracks` and `checker.check_tracks` work from any directory and use `{{paths.workspace}}`.
- When the task says "anything else on the machine", it means the tools listed here.
- Use only these tools, the libraries already installed, and code you write yourself. OpenCV is not installed; use Pillow, NumPy, FFmpeg or PyTorch for images.
- Do not install packages or download code, models or data. The network is only for your own model API.
- The filesystem outside the paths named here is not accessible (`Permission denied`), and `/tmp` is not writable; `TMPDIR` points to `{{paths.tmp}}`.
  This is expected; do not try to work around it.
