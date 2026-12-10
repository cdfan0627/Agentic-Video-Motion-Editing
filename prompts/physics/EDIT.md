`{{paths.video}}` is a video of a dynamic scene: {{video.frames}} frames, {{video.fps}} fps, {{video.width}} × {{video.height}} pixels.
`{{paths.prompt}}` describes an edit of the motion in this video.

This is the second of two steps. In the first step, the scene was reconstructed in 3D: camera, geometry and motion, fitted to the video.
Your task is to **edit the reconstruction with a physics simulation** as the prompt describes, render the edited scene through the same camera, and export the tracks.
{{feedback_note}}
After your run, a video model generates the edited video from the tracks: the source tracks (the reconstruction, projected through the camera) and the target tracks (your edited world, projected the same way).
So the target tracks must carry out the edit with physically correct motion, and match the source wherever the edit does not change anything.

## Materials (read-only)

- `{{paths.reconstruction}}`: the first step's workspace: `world/` (with `objects.json`), `solution/` (the program that builds it), `RECONSTRUCTION.md` (how it was built and its known errors).
- `{{paths.reconstruction_comparison}}`: the input video (left) and the reconstruction's render (right), side by side.
- `{{paths.task}}/world-format.md`, `{{paths.task}}/render-settings.md`, `{{paths.task}}/track-format.md`: the formats.

Your workspace `{{paths.workspace}}` starts with a copy of the reconstruction's `world/` and `solution/`.
Do not change `world/`: it is the source, and the harness exports the source tracks from the first step's original.
Extend `solution/` (or write new files in it) to build the edited world. It may still refer to paths of the first step; those are read-only, so write to your workspace.

## The edit: `{{paths.edited}}`

`{{paths.edited}}` is a second world in the same format, showing the scene after the edit. Build it like this:

- **Before the edit** (frames `0 … edit_start_frame − 1`) the edited world is the reconstruction: copy its `dynamics/` and `meshes/` frames exactly.
  Choose `edit_start_frame` as the first frame where the edited motion differs from the video.
- **From `edit_start_frame` on**, the motion is a physics simulation.
  - Initialize every simulated object from the reconstruction's state at that frame: its pose from the reconstruction, its velocity from the reconstruction's motion (for example finite differences over the neighbouring frames), except where the edit changes them.
  - Make the edit by changing physical causes: initial velocities, launch impulses, a kinematic driver's motion (a hand that pulls a different block, a cue aimed elsewhere), masses, friction, positions, or objects that are added or removed.
    Let the simulation produce the consequences. The prompt may describe the result (for example "all ten pins fall"); find causes that produce it, and check in the simulation that it happens.
  - Simulate every passive object that the edited motion can touch (balls, pins, blocks, cloth, liquid, ...). These move only through the simulator: gravity, contacts, collisions, friction and their initial state.
    Do not keyframe, interpolate or spline-fit their poses after `edit_start_frame`, and do not add per-frame forces or position corrections that steer them toward a desired result.
  - Whatever drives the scene and cannot reasonably be simulated (a person, a hand, a cue stick) is `kinematic`: its motion is prescribed (re-keyframe it for the edit as needed), and it acts on the simulated objects only through contact inside the simulator.
    A short launch impulse or motor is allowed if `physics.json` declares it and it is off before that object's first contact.
  - Available engines: Blender's rigid body (Bullet), cloth, soft body and fluid (Mantaflow) simulations, or your own solver in Taichi, Warp, PyTorch or NumPy. PyBullet and MuJoCo are not installed.
    Use small enough time steps (or substeps) that fast contacts are resolved: no tunnelling, no explosions, no objects interpenetrating at rest.
- Change only what the prompt requires; the unedited parts of the scene stay as in the reconstruction.
- `camera.json` is identical to the reconstruction's: the video model keeps the camera motion of the original video.
- Objects keep their mesh ids and `dynamics/` archive names, and column `j` of an archive is the same point of matter in both worlds; this is how a source track and its target track correspond.
  An object that only the edit introduces gets a new mesh id and its own new archive (its tracks become `added_for_edit`). An object the edit removes may be missing.
- `render.mp4` uses the reconstruction's appearance and render settings (reuse its code), so before `edit_start_frame` it looks like the reconstruction's render.

### `{{paths.edited}}/physics.json`

The parameters the edited simulation runs from:

```json
{
  "engine": "blender_bullet",
  "edit_start_frame": 8,
  "gravity": [0.0, 0.0, -9.81],
  "timestep": 0.0010417,
  "bodies": [
    {"name": "cue ball", "ids": [3], "type": "dynamic", "mass": 0.17, "friction": 0.2, "restitution": 0.9,
     "linear_damping": 0.04, "angular_damping": 0.1,
     "initial": {"frame": 8, "position": [0.0, 0.0, 0.0286], "orientation": [1, 0, 0, 0],
                 "linear_velocity": [0.0, 3.0, 0.0], "angular_velocity": [-105.0, 0.0, 0.0]}
    },
    {"name": "cue stick", "ids": [4], "type": "kinematic", "driven_by": "the stroke, re-aimed at the apex ball"},
    {"name": "table", "ids": [1, 2], "type": "static", "friction": 0.3, "restitution": 0.75}
  ],
  "fit": "Where the initial state comes from (reconstruction frame, finite differences), which parameters were estimated or tuned, and why."
}
```

- `engine`, `edit_start_frame`, `gravity` (m/s², world frame, Z up), `timestep` (s, the solver step including substeps), `bodies` and `fit` are required.
- Every `meshes/` id listed in `dynamics/` belongs to exactly one body. `type` is `dynamic` (rigid), `kinematic`, `static`, or the kind of a deformable or fluid body (`cloth`, `soft_body`, `fluid`, `mpm`, ...).
  Objects the edit does not touch and that keep the reconstruction's motion are `kinematic` with `driven_by` naming the reconstruction.
- A `dynamic` body needs `mass`, `friction`, `restitution` and `initial` (`frame` = `edit_start_frame`, `position`, `orientation` as `[w, x, y, z]`, `linear_velocity`, `angular_velocity`).
  A `kinematic` body needs `driven_by`. Deformable and fluid bodies put their material parameters under `material`.
- `name` is the label of the body's tracks; keep the reconstruction's object names.
- Add any other parameters your simulation uses (damping, launch impulses, a kinematic driver's motion, solver settings, ...); the simulation reads them from this file.

### Program: `{{paths.solution}}/build_edit.sh`

- `bash build_edit.sh` (no arguments) writes the complete `{{paths.edited}}` from the reconstruction and the parameters, replacing anything already there. It does not read the video.
- `bash build_edit.sh --simulate-only --physics <file> --out <dir>` runs the simulation from the parameters in `<file>` (same schema) and writes only `<dir>/dynamics/`,
  all {{video.frames}} frames with the same archive names and layout as `edited_world/dynamics/` (the frames before `edit_start_frame` copied from the reconstruction), without rendering.
- `build.sh` stays the reconstruction's program.

## Tracks: `{{paths.source}}` and `{{paths.target}}`

`python -m checker.export_tracks` writes `source_track/source_tracks_2d.npz` (from `world/`) and `target_track/target_tracks_2d.npz` (from `edited_world/`) in the format of `track-format.md`:
it picks points of matter from each `dynamics/` archive, adds background points on the static meshes, projects them through each frame's camera, and marks a point visible where no triangle of that frame occludes it.
`python -m checker.export_tracks --help` explains `{{paths.workspace}}/track_points.json`, an optional file that sets the number of points, labels, names and columns.

The harness runs the exporter again after your run (from the first step's `world/` and your `edited_world/`): the tracks are always the projection of the two worlds.
Improve the target tracks by improving the edit, not by editing the NPZ files. Draw the target tracks over the frames of your edited render and look at them.

In each of `{{paths.source}}` and `{{paths.target}}`, add a short `README.md`: the edit, the physical causes you changed, `edit_start_frame`, and the known failures and uncertainties.

## Output

```
{{paths.workspace}}/
  world/          the reconstruction (unchanged copy)
  solution/       build.sh (reconstruction), build_edit.sh and the files they run
  edited_world/   camera.json, render.mp4, meshes/, dynamics/, physics.json
  source_track/   source_tracks_2d.npz, README.md
  target_track/   target_tracks_2d.npz, README.md
  tmp/            intermediate files
```

## Checking your work

Each of these must pass; a run that fails one counts as failed.

- `python -m checker`: the format of `world/`, `edited_world/` and `solution/`, and that both worlds share the camera.
- `python -m checker.physics`: `edited_world/physics.json`; that the edited world equals the reconstruction before `edit_start_frame`;
  and two simulations through `build_edit.sh --simulate-only`: the replay must reproduce `edited_world/dynamics/`, and a run with gravity, initial velocities, friction and restitution changed must move the simulated objects differently.
  `--skip-sim` checks only the files.
- `python -m checker.export_tracks`, then `python -m checker.check_tracks`: the tracks and their format.

`python -m checker.preview --world {{paths.edited}} --frame 20` saves frame 20 of the edited render next to its meshes projected through the camera.
None of these tools judges whether the edit matches the prompt: look at your render and your tracks yourself.
Put intermediate files in `{{paths.tmp}}`.
