import argparse
import json
import signal
import sys
from pathlib import Path

from agentic_motion import config as settings
from agentic_motion.agents import AGENTS
from agentic_motion.common import log, read_json, stop_all, write_json
from agentic_motion.pipeline import dry_run, run_name, run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Edit the motion in a video from a text prompt. A coding agent writes source and target point "
                    "tracks with vision tools, our video-to-video model renders the edited video, and a fresh "
                    "agent session reviews it and fixes the tracks.")
    parser.add_argument("--video", type=Path, required=True,
                        help="input video; it is resized and center-cropped to 832x480 and 49 frames at 16 fps")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt", help="the edit prompt")
    prompt.add_argument("--prompt-file", type=Path, help="text file with the edit prompt")
    parser.add_argument("--start", type=float, default=0.0, help="start time in the input video, in seconds")
    parser.add_argument("--hints", type=Path,
                        help="hints.json: positions some points must reach in the edited video "
                             "(pixels of the 832x480 clip)")
    parser.add_argument("--context-video", type=Path, help="a video that shows the motion to imitate")
    parser.add_argument("--context-note", help="what to take from the context video")
    parser.add_argument("--physics", action="store_true",
                        help="reconstruct the scene in Blender and simulate the edit with physics")
    parser.add_argument("--agent", choices=sorted(AGENTS), help="coding agent (default from the config: codex)")
    parser.add_argument("--model", help="any model the agent CLI can run (default from the config)")
    parser.add_argument("--effort", help="any reasoning effort the model supports (default from the config)")
    parser.add_argument("--review-rounds", type=int, help="review and fix rounds after the first generation")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed of the video generator")
    parser.add_argument("--skip-generation", action="store_true", help="stop after the tracks")
    parser.add_argument("--name", help="run name (default: time stamp and the first words of the prompt)")
    parser.add_argument("--runs-dir", type=Path, help="where runs are written (default from the config)")
    parser.add_argument("--config", type=Path, help="TOML file whose values override configs/default.toml")
    parser.add_argument("--dry-run", action="store_true",
                        help="prepare the run directory and print the sandboxed agent command without running it")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = settings.load(args.config)
    agent = args.agent or config["defaults"]["agent"]
    job = {"agent": agent, "model": args.model or config["agents"][agent]["model"],
           "effort": args.effort or config["agents"][agent]["effort"]}
    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
    hints = json.loads(args.hints.read_text(encoding="utf-8")) if args.hints else None
    rounds = config["defaults"]["review_rounds"] if args.review_rounds is None else args.review_rounds
    runs = args.runs_dir.resolve() if args.runs_dir else settings.resolve(config["runs_dir"])
    root = runs / (args.name or run_name(prompt))
    if args.dry_run:
        command = dry_run(root, config, job, args.video, prompt, args.start, hints, args.context_video,
                          args.context_note, args.physics)
        log(f"prepared {root}")
        print(command)
        return 0

    def stop(signum: int, _frame: object) -> None:
        status = read_json(root / "status.json")
        if status:
            status.update(state="stopped", stage="stopped", message=f"stopped by signal {signum}")
            write_json(root / "status.json", status)
        stop_all()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    result = run_pipeline(root, config, job, args.video, prompt, args.start, hints, args.context_video,
                          args.context_note, args.physics, rounds, args.seed, not args.skip_generation)
    print(json.dumps({"run": str(root), "passed": result["passed"], "final": result.get("final"),
                      "warning": result.get("warning"), "error": result.get("error")}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
