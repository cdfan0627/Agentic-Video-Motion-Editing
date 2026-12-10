import os
from pathlib import Path

WORKSPACE_DIR = Path(os.environ.get("AME_WORKSPACE", "workspace"))
WORLD_DIR = WORKSPACE_DIR / "world"
EDITED_DIR = WORKSPACE_DIR / "edited_world"
SOLUTION_DIR = WORKSPACE_DIR / "solution"
SOURCE_TRACK_DIR = WORKSPACE_DIR / "source_track"
TARGET_TRACK_DIR = WORKSPACE_DIR / "target_track"
VIDEO_PATH = Path(os.environ.get("AME_VIDEO", "input/video.mp4"))
PROMPT_PATH = Path(os.environ.get("AME_PROMPT", "input/prompt.txt"))
REQUIRE_EDITED = os.environ.get("AME_REQUIRE_EDITED", "") == "1"
