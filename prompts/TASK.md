`{{paths.video}}` is a video of a dynamic scene: {{video.frames}} frames, {{video.fps}} fps, {{video.width}} × {{video.height}} pixels.
`{{paths.prompt}}` describes an edit of the motion in this video.

Your task has two parts:

1. **Source tracks.** Estimate 2D point trajectories that describe the motion in the video.
2. **Target tracks.** Author the trajectories of the same points after the edit described in the prompt.

After your run, a video model generates the edited video from your tracks.
It receives the original video, the source tracks, the target tracks and the prompt, and outputs 49 frames at 832 × 480.
Tracks that are never visible in the target are dropped before generation.

Write the source tracks to `{{paths.source}}` and the target tracks to `{{paths.target}}`.
`{{paths.task}}/track-format.md` lists every required file, key, dtype and shape. Read it before you write anything.

## Which points to track

You decide how many points to track and where to put them; there is no upper limit on their number.
Together they should describe the motion of the scene well enough to reproduce it and to carry out the edit.

- **Foreground.** Cover every moving entity: people, animals, balls, vehicles, tools, and anything the prompt mentions.
  Place points where they capture how each entity moves. Points may also lie on surfaces, such as the body or the head, not only on joints and landmarks.
  An articulated body needs points on its moving parts. A rigid object needs enough points to show its position, and its rotation if that matters.
  Points the edit will act on (hands that catch, a ball that is redirected) are especially important.
- **Background.** You may also add a sparse set of points on static scenery (ground markings, structures, distinctive texture).
  They record camera motion and give the scene a static reference. Mark them with `is_background`.
- Each track follows one physical point across all frames.
  Choose points that can be localized reliably, and choose each query frame where its point is clearly visible.
- Give each track a short descriptive name (`joint_names`), such as `left_wrist`, `helmet_top`, `ball_center` or `field_line_3`.
  For people, use the person's own anatomical left and right.

## Source tracks

- The source tracks are measurements of the video. Make them as accurate as you can.
- `valid` means the point is localized in that frame. Where a point cannot be localized, because it is occluded, off-screen or unsupported, set it to invalid with NaN coordinates.
  Do not interpolate through such gaps or invent positions there.
- `visible` means the point is valid and not occluded.
- You may also place points yourself.
  Where you can see a point clearly in a frame but the tools miss it or get it wrong, you may set its coordinates from your own inspection of that frame.
  You may also add whole tracks this way.
  Mark every coordinate you set by hand in `llm_placed`.
  Place a point only where you can localize it precisely; otherwise leave it invalid.

## Target tracks

- Source and target must correspond one to one: the same tracks, with the same IDs, order, objects and landmarks, and the same frame count.
- You may add points that the edit needs.
  If such a point exists in the source video (for example a hand that will catch the ball), add it to the source as a measured or hand-placed track.
  If it has no counterpart in the source video (for example an object that only the edit introduces), add it to both files anyway.
  Mark it `added_for_edit`, leave it invalid (NaN) in every source frame with a NaN query, and author it in the target.
- Until the edit begins, the target equals the source.
- Everything in the edited scene must move as it would in the real world.
  People, animals and objects keep their shape and size, move with realistic speed, momentum and gait, support their weight, and interact physically: they make and keep contact, collide, and never pass through each other or through solid scenery.
  When the edit changes something, everything it affects must respond plausibly.
- The video model follows your tracks literally and only in 2D. Apart from `visible`, it has no depth information.
  Where a body passes in front of another body or of scenery, the covered points are not visible. Visible points of different parts that overlap in the image are ambiguous.
- Background points are not edited: their target coordinates and `valid` are exactly the source's.
  Only their `visible` may change, where edited foreground covers or uncovers them.
- Mark `edited` where a target point differs from its source point.
  Target `visible` is your planning estimate of visibility in the edited video.

## Tools and rules

The tools you may use are documented in `{{paths.tools}}/README.md`. Read it first.
Run Python as `python`. That interpreter has the tools' dependencies (PyTorch with CUDA, torchvision, NumPy, OpenCV, Pillow, Matplotlib), and FFmpeg is installed.
A GPU is available.

- Use only the provided tools, the libraries already installed, and code you write yourself.
- Do not install packages or download code, models or data. The network is only for your own model API.
- The filesystem outside the paths named here is not accessible. This is expected; do not try to work around it.
- You can look at the video yourself: extract frames to images and view them.
  Use this to choose query points, check the tools' outputs, find failures and repair them.

## Checking your work

`python {{paths.checker}}` reports every format error in `{{paths.workspace}}`.
A submission that fails the checker counts as missing.
The checker does not judge accuracy. Inspect your tracks visually: draw them over the frames and look at the result.

Put intermediate files in `{{paths.workspace}}/tmp`, not in the two output directories.
In each output directory, add a short `README.md` that explains how you produced the tracks and lists the known failures and uncertainties.
