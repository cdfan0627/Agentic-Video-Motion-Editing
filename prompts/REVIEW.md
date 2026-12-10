You are reviewing an edited video.
A video model generated it from an original video, an edit prompt and motion tracks: source tracks of points in the original video, and target tracks of the same points after the edit.
Judge the generated video against what was asked for.

## Materials (read-only)

- `{{paths.video}}`: the original video ({{video.frames}} frames, {{video.fps}} fps, {{video.width}} × {{video.height}} pixels).
- `{{paths.requirements}}`: what the edit must achieve: the edit prompt{{feedback_note}}.
- `{{paths.generated}}`: the generated edited video.
- `{{paths.overlay}}`: the generated video with the target tracks drawn on it.
  Background points are drawn as grey squares, and other points as colored circles with short trails.
- `{{paths.base}}`: the tracks the video was generated from (`source_track/source_tracks_2d.npz`, `target_track/target_tracks_2d.npz`); `{{paths.track_format}}` describes their keys.
- `{{paths.tools}}/README.md`: tools you may use, for example to track points through a video.

The generator receives the original video, the source tracks, the target tracks and the prompt, and outputs 49 frames at 832 × 480.
Tracks that are never visible in the target are dropped before generation.

## Review

Look at every frame of the generated video and of the overlay.
List every problem you find, with its frames: anywhere the video does not carry out the requirements, does not move as it would in the real world, departs from the target tracks, or changes the camera motion or the static scene.

## Decide

- `accept`: the generated video meets the requirements, or you see no change to the tracks that is likely to improve it.
- `revise`: changing the tracks may improve it.

## Output: `{{paths.workspace}}/review.json`

```json
{
  "verdict": "revise",
  "summary": "One or two sentences on the generated video.",
  "issues": [
    {"frames": [30, 41], "description": "What is wrong."}
  ]
}
```

- `verdict` is `accept` or `revise`.
- `issues` lists every problem found (an empty list if there are none).
  `frames` is `[first, last]`, 0-based and inclusive.

## Tools and rules

Run Python as `python`; it has PyTorch with CUDA, NumPy, OpenCV, Pillow and Matplotlib. FFmpeg is installed, and a GPU is available.
Use only the provided tools, the libraries already installed, and code you write yourself.
Do not install packages or download anything.
The filesystem outside the paths named here is not accessible. This is expected; do not try to work around it.
Put intermediate files in `{{paths.workspace}}/tmp`.

`python {{paths.checker}}` checks `review.json`.
A review that fails the checker counts as failed.
