from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_tracks import SOURCE, TARGET, Report, check, video_info

VERDICTS = ("accept", "revise")


def same_tracks(workspace: Path, base: Path) -> bool:
    for directory, filename in (SOURCE, TARGET):
        paths = [root / directory / filename for root in (workspace, base)]
        if not all(path.is_file() for path in paths):
            return False
        with np.load(paths[0], allow_pickle=False) as left, np.load(paths[1], allow_pickle=False) as right:
            if set(left.files) != set(right.files):
                return False
            for key in left.files:
                a, b = left[key], right[key]
                if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
                    return False
                if not (np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b)):
                    return False
    return True


def check_fix(workspace: Path, video_path: Path, base: Path, hints_path: Path | None) -> Report:
    report = Report()
    changes = workspace / "changes.md"
    if not changes.is_file() or not changes.read_text(encoding="utf-8").strip():
        report.error(f"{changes} must describe what you changed in the tracks and why")
    tracks = check(workspace, video_path, hints_path)
    report.errors += [f"tracks: {message}" for message in tracks.errors]
    report.warnings += [f"tracks: {message}" for message in tracks.warnings]
    if not tracks.errors and same_tracks(workspace, base):
        report.error(f"the tracks are identical to the reviewed tracks in {base}")
    return report


def check_review(workspace: Path, video_path: Path) -> Report:
    report = Report()
    frames = video_info(video_path)["frames"]
    path = workspace / "review.json"
    try:
        review = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        report.error(f"missing {path}")
        return report
    except ValueError as exc:
        report.error(f"review.json is not valid JSON: {exc}")
        return report
    if not isinstance(review, dict):
        report.error("review.json must be a JSON object")
        return report
    if review.get("verdict") not in VERDICTS:
        report.error(f"verdict must be one of {list(VERDICTS)}, got {review.get('verdict')!r}")
        return report
    if not isinstance(review.get("summary"), str) or not review["summary"].strip():
        report.error("summary must be a non-empty string")
    issues = review.get("issues")
    if not isinstance(issues, list):
        report.error("issues must be a list (empty if there are none)")
        issues = []
    for index, issue in enumerate(issues):
        where = f"issues[{index}]"
        if not isinstance(issue, dict):
            report.error(f"{where} must be an object")
            continue
        span = issue.get("frames")
        if not (isinstance(span, list) and len(span) == 2 and all(isinstance(value, int) for value in span)
                and 0 <= span[0] <= span[1] < frames):
            report.error(f"{where}.frames must be [first, last] with 0 <= first <= last < {frames}")
        if not isinstance(issue.get("description"), str) or not issue["description"].strip():
            report.error(f"{where}.description must be a non-empty string")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Check a review round: review.json, or the fixed tracks.")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="the reviewed tracks (source_track/, target_track/)")
    parser.add_argument("--phase", choices=("review", "fix"), required=True)
    parser.add_argument("--hints", type=Path, help="user hints the fixed target tracks must still meet")
    parser.add_argument("--json", type=Path, help="also write the report as JSON")
    args = parser.parse_args()
    if args.phase == "review":
        report = check_review(args.workspace, args.video)
    else:
        report = check_fix(args.workspace, args.video, args.base, args.hints)
    for message in report.errors:
        print("ERROR  ", message)
    for message in report.warnings:
        print("WARNING", message)
    print("PASS" if not report.errors else f"FAIL: {len(report.errors)} error(s)")
    if args.json:
        args.json.write_text(json.dumps(dict(passed=not report.errors, errors=report.errors,
                                             warnings=report.warnings), indent=2) + "\n", encoding="utf-8")
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
