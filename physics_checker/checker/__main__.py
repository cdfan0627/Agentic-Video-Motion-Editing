from __future__ import annotations

import sys

import numpy as np

from config.camera import load_camera

from .check import check_world
from .paths import EDITED_DIR, REQUIRE_EDITED, SOLUTION_DIR, WORLD_DIR
from .solution import check_links, check_solution


def same_camera() -> list[str]:
    try:
        source = load_camera(WORLD_DIR / "camera.json")
        edited = load_camera(EDITED_DIR / "camera.json")
    except Exception:
        return []
    for name, a, b in zip(("intrinsics", "extrinsic"), source, edited):
        if np.shape(a) != np.shape(b) or not np.allclose(a, b, atol=1e-6):
            return [f"{EDITED_DIR.name}/camera.json: {name} differs from {WORLD_DIR.name}/camera.json; "
                    f"the edited world must use the same camera"]
    return []


def main() -> int:
    violations = check_links(WORLD_DIR) + check_links(SOLUTION_DIR) + check_world(WORLD_DIR) + check_solution(SOLUTION_DIR)
    if REQUIRE_EDITED or EDITED_DIR.exists():
        violations += [f"{EDITED_DIR.name}/{violation}" for violation in check_links(EDITED_DIR) + check_world(EDITED_DIR)]
        violations += same_camera()
    for violation in violations:
        print(violation)
    return 1 if violations else 0


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("checker takes no arguments")
    raise SystemExit(main())
