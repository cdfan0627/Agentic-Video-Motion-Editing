#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

GRAPHICS="$ENVS/graphics"
conda_env "$GRAPHICS" -c conda-forge --override-channels python=3.13 uv ffmpeg git nodejs=22 imagemagick libgl libegl \
    libxkbcommon xorg-libxrender xorg-libxi xorg-libxxf86vm xorg-libxcursor xorg-libxinerama xorg-libxrandr \
    libvulkan-loader ripgrep curl
"$GRAPHICS/bin/python" -m pip install --upgrade pip
"$GRAPHICS/bin/python" -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
"$GRAPHICS/bin/python" -m pip install bpy==5.2.0 numpy==2.3.1 scipy==1.18.0 trimesh==5.0.0 pillow==11.3.0 \
    taichi==1.7.4 warp-lang==1.17.0

if [ ! -x "$THIRD/blender/blender" ]; then
    fetch https://download.blender.org/release/Blender5.2/blender-5.2.0-linux-x64.tar.xz "$THIRD/blender-5.2.0-linux-x64.tar.xz"
    mkdir -p "$THIRD/blender"
    tar -xJf "$THIRD/blender-5.2.0-linux-x64.tar.xz" -C "$THIRD/blender" --strip-components=1
    rm "$THIRD/blender-5.2.0-linux-x64.tar.xz"
fi

if [ ! -f "$THIRD/blender-docs/index.html" ]; then
    fetch https://docs.blender.org/api/5.2/blender_python_reference_5_2.zip "$THIRD/blender_python_reference_5_2.zip"
    "$GRAPHICS/bin/python" - "$THIRD/blender_python_reference_5_2.zip" "$THIRD/blender-docs" <<'PY'
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

target = Path(sys.argv[2])
target.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(sys.argv[1]) as archive:
    for member in archive.infolist():
        parts = PurePosixPath(member.filename).parts[1:]
        if not parts or ".doctrees" in parts or ".." in parts:
            continue
        path = target.joinpath(*parts)
        if member.is_dir():
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, path.open("wb") as output:
                shutil.copyfileobj(source, output)
PY
    rm "$THIRD/blender_python_reference_5_2.zip"
fi

"$GRAPHICS/bin/python" -c "import bpy, numpy, scipy, torch, trimesh, PIL, taichi, warp; print('graphics ok, Blender', bpy.app.version_string)"
"$THIRD/blender/blender" --background --factory-startup --python-expr "import bpy; print('Blender', bpy.app.version_string)"
echo "physics tools are ready"
