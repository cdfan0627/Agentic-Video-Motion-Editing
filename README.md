<div align="center">


<h1>Agentic Video Motion Editing with Point Tracks</h1>

[Cheng-De Fan](https://cdfan0627.github.io/)<sup>1</sup>, [Mian-Heng Shan](https://samynhn.github.io/)<sup>1</sup>, [Ming-Lun Lee](https://scholar.google.com/citations?user=Y9YNXmsAAAAJ)<sup>2</sup>, [Kun-Ru Wu](https://scholar.google.com/citations?user=6aY6QBgAAAAJ)<sup>1</sup><br>
[Yu-Chee Tseng](https://sites.google.com/view/yctseng)<sup>1</sup>, [Yao-Chih Lee](https://yaochih.github.io/)<sup>3</sup>, [Jia-Bin Huang](https://jbhuang0604.github.io/)<sup>4</sup>, [Yu-Lun Liu](https://yulunalexliu.github.io/)<sup>1</sup>

<sup>1</sup>National Yang Ming Chiao Tung University &nbsp; <sup>2</sup>University of Waterloo<br>
<sup>3</sup>Adobe Research &nbsp; <sup>4</sup>University of Maryland, College Park

[Project Page](https://agentic-video-motion-editing.github.io/) | [Paper](https://arxiv.org/abs/2612.17336)

<img src="assets/teaser.webp" width="100%" alt="Motion edits, user hints, physics and in-context motion examples">

</div>

A coding agent writes point tracks for a motion edit, and a track-conditioned video-to-video model carries them out.
The agent measures the motion in the video as **source tracks** and writes code that turns them into **target tracks** for the edit. Our video-to-video model then renders the edited video from the input video and both sets of tracks. A fresh agent session reviews the result and has the tracks fixed when needed.
Besides the prompt, an edit can take **user hints**, an **in-context motion example**, or a **physics simulation** for complex physical interactions.

## Installation

1. Clone the repository.

   ```bash
   git clone https://github.com/cdfan0627/Agentic-Video-Motion-Editing.git && cd Agentic-Video-Motion-Editing
   ```

2. Install the launcher and the web UI (Python >= 3.11).

   ```bash
   pip install -r requirements.txt
   ```

3. Log in to Hugging Face. The SAM 3.1 checkpoint is gated: request access at [facebook/sam3.1](https://huggingface.co/facebook/sam3.1) first.

   ```bash
   hf auth login
   ```

4. Install the vision tools and the video generator at the commits and package versions we used. The scripts put repositories and environments in `third_party/` and weights in `checkpoints/`.
   - `setup_tools.sh` builds ViPE's CUDA extension with the CUDA 12.8 toolkit in `/usr/local/cuda-12.8`. If yours is elsewhere, pass it as `CUDA_HOME` and set the same path as `cuda_home` under `[tools]` in [configs/default.toml](configs/default.toml).
   - `setup_generator.sh` downloads the Go-with-the-Track weights (about 200 GB, including Wan2.2-T2V-A14B) and our LoRA.
   - `setup_physics.sh` is needed only for physics mode. It installs Blender 5.2, Taichi, Warp and the Blender Python API reference.

   ```bash
   bash scripts/setup_tools.sh
   bash scripts/setup_generator.sh
   bash scripts/setup_physics.sh
   ```

   `setup_tools.sh` ends with a ViPE run that fills ViPE's offline model cache. It needs about 21 GB of free GPU memory. Pass a clip to use your own: `bash scripts/setup_tools.sh my_clip.mp4`.

5. Sign in to an agent CLI. The default is the Codex CLI, version 0.167 or later:

   ```bash
   npm install -g @openai/codex
   codex login
   ```

   For Claude Code, install `@anthropic-ai/claude-code` and run `claude` once to sign in.

## Model

Our video-to-video LoRA: [fansam39/agentic-motion-editing](https://huggingface.co/fansam39/agentic-motion-editing)

```bash
hf download fansam39/agentic-motion-editing --local-dir checkpoints/lora
```

`setup_generator.sh` downloads it for you, along with the [Go-with-the-Track](https://huggingface.co/Eyeline-Labs/Go-with-the-Track) weights that the LoRA runs on.

We only support 832×480 videos with 49 frames (16 fps, 3.06 s), the format our video model works at.
- Other videos are converted to 16 fps, resized and center-cropped to 832×480, and cut to 49 frames from the start time (`--start`).
- A video that gives fewer than 49 frames at 16 fps after the start time (a little over 3 s) is rejected.

## Agent

You choose the agent CLI, the model and the reasoning effort. Set them with `--agent`, `--model` and `--effort`, or under **Agent and generation** in the web UI.

| Setting | Option | Default | Choices |
|---|---|---|---|
| Agent CLI | `--agent` | `codex` | [`codex`](https://github.com/openai/codex) (Codex CLI) or [`claude`](https://github.com/anthropics/claude-code) (Claude Code) |
| Model | `--model` | `gpt-6.2-astra` | any model the CLI can run |
| Reasoning effort | `--effort` | `ultra` | any effort level the model supports |

The defaults are set under `[agents]` in [configs/default.toml](configs/default.toml).

The agent measures the motion with SAM 3.1, AllTracker, ViPE and Depth Pro 2. The tools are described in [tools/README.md](tools/README.md).

## Usage

Each example in [`examples/`](examples) uses one mode.

- **Clip:** the edit covers 49 frames at 832×480 and 16 fps, starting at `--start` (default 0 s).
- **Output:** a run writes to `runs/<name>/`, and `result.json` names the final video.
- **GPUs:** set `CUDA_VISIBLE_DEVICES` to choose them.

### Text prompt

```bash
python run.py --video examples/draw_letter/video.mp4 --prompt-file examples/draw_letter/prompt.txt
```

The agent writes the tracks and the generator renders the edit. A new agent session then reviews the video. If the review asks for a revision, the same session fixes the tracks and the video is rendered again. `--review-rounds` sets how many times this can happen (default 1).

### User hints

```bash
python run.py --video examples/swing_hints/video.mp4 --prompt-file examples/swing_hints/prompt.txt \
    --hints examples/swing_hints/hints.json
```

A hint pins one physical point to positions at a few frames, as sparse target tracks. The agent fills in the rest of the motion. You can place hints in the web UI's hint editor. The file format is under Details.

### In-context motion example

```bash
python run.py --video examples/dance_context/video.mp4 --prompt-file examples/dance_context/prompt.txt \
    --context-video examples/dance_context/context.mp4
```

The context video shows the kind of motion you want. It is resized the same way, but it can be longer than 49 frames. `--context-note` can say what to take from it.

### Complex physical interactions

```bash
python run.py --video examples/block_tower_physics/video.mp4 --prompt-file examples/block_tower_physics/prompt.txt \
    --physics
```

The agent rebuilds the scene in Blender and simulates the edit with physics. The tracks are exported from the simulation. This mode takes neither hints nor a context video.

### Rendering tracks without the agent

`v2v/sample.py` runs only the video-to-video model. Its inputs are:
- an 832×480 source video with 49 frames at 16 fps;
- two track files in the format of [prompts/track-format.md](prompts/track-format.md);
- the edit prompt.

```bash
third_party/envs/generator/bin/python v2v/sample.py \
    --source-video clip.mp4 --source-tracks source_tracks_2d.npz --target-tracks target_tracks_2d.npz \
    --prompt-file prompt.txt --output edited.mp4
```

It loads the weights from where `setup_generator.sh` put them. If yours are elsewhere, pass `--checkpoints` and `--lora-dir`.

## Interactive demo

```bash
python app.py
```

Open http://127.0.0.1:7860.

1. Upload a video and write the prompt.
   - The page cuts the 832×480, 49-frame clip that it will edit.
   - To start later in the video, set the start time and click **Cut clip from start time**.
2. Optionally pick a mode:
   - **User hints:** click where a point must be at a chosen frame.
   - **In-context motion example:** upload a context video.
   - **Complex physical interaction:** tick the box.
3. Optionally change the agent, the model and the reasoning effort under **Agent and generation**.
4. Click **Run**.

The page follows the run. It shows the edited video, a comparison of the source tracks, the target tracks and the generated video, the review verdicts and the log. **Runs** lists earlier runs, and **Stop** ends the current one. The UI starts one run at a time.

The UI has no authentication. On a remote machine, forward the port with `ssh -L 7860:127.0.0.1:7860 <host>` rather than starting it with `--host 0.0.0.0`.

## Details

<details>
<summary><b>Notes</b>: requirements, GPU memory, speed</summary>

- **System:**
  - Linux on x86-64 with NVIDIA GPUs.
  - `conda`, `git`, `curl`, `ffmpeg` and `ffprobe`.
  - The CUDA 12.8 toolkit (`nvcc`) to build ViPE's CUDA extension.
  - Linux 6.7 or later for the agent's [Landlock](https://docs.kernel.org/userspace-api/landlock.html) sandbox (see Sandbox below).
- **GPU memory:**
  - The vision tools need a CUDA GPU. We used 48 GB cards.
  - The generator needs 48 GB of GPU memory with CPU offload, or about 80 GB to keep the models on the GPU, plus about 128 GB of CPU RAM.
  - With `offload = "auto"` (the default in `[generator]`), it offloads when less than 80 GiB of GPU memory is free.
- **Disk:** about 250 GB in all: about 200 GB of Go-with-the-Track weights, and the rest for the environments and the tools' weights.
- **Speed:** rendering one video takes about 25 minutes on a 48 GB L40S with CPU offload.
- **Configuration:**
  - All paths and settings are in [configs/default.toml](configs/default.toml).
  - To change some, write a TOML file with only those keys. Pass it as `--config my.toml` to `run.py` or `app.py`, or set `AME_CONFIG=my.toml`.
  - Relative paths are resolved from the repository root.

</details>

<details>
<summary><b>Options</b>: run.py</summary>

| Option | Default | Meaning |
| --- | --- | --- |
| `--video` | | input video |
| `--prompt` / `--prompt-file` | | the edit prompt |
| `--start` | `0` | start time in the input video, in seconds |
| `--hints` | | hints file (user hints mode) |
| `--context-video`, `--context-note` | | context video and what to take from it (in-context mode) |
| `--physics` | | physics mode |
| `--agent`, `--model`, `--effort` | `codex`, `gpt-6.2-astra`, `ultra` | agent CLI (`codex` or `claude`), any model it can run and any effort level the model supports |
| `--review-rounds` | `1` | review and fix rounds after the first video; `0` turns the review off; not used in physics mode |
| `--seed` | `0` | sampling seed of the video generator |
| `--skip-generation` | | stop after the tracks |
| `--name`, `--runs-dir` | time stamp and prompt; `runs/` | where the run is written |
| `--config` | | TOML file with settings that override [configs/default.toml](configs/default.toml) |
| `--dry-run` | | prepare the run folder and print the sandboxed agent command, without calling a model |

</details>

<details>
<summary><b>Hints format</b></summary>

```json
{
  "hints": [
    {"id": "h1", "label": "seated person", "targets": [
      {"frame": 0, "x": 271.6, "y": 228.0},
      {"frame": 26, "x": 530.0, "y": 184.3},
      {"frame": 48, "x": 755.0, "y": 413.0}
    ]}
  ]
}
```

- Each hint is one physical point. Its targets give where that point must be at some frames of the edited video.
- Frames are indices from 0 to 48 in the 49-frame clip.
- `x` and `y` are pixels of the 832×480 clip after resizing and cropping, with (0, 0) at the top-left corner of the top-left pixel.
- The agent fills in the motion between and around the hint positions.
- The checker requires one target track within 3 px of every hint position.
- `label` is optional. It tells the agent what the point is.

</details>

<details>
<summary><b>Outputs</b>: the run folder</summary>

```
runs/<name>/
  request.json  status.json  result.json  pipeline.log  source.mp4 (the 49-frame clip)
  input/        video.mp4, prompt.txt (+ hints.json, hints.png, context.mp4)
  task/         TASK.md given to the agent, tools/, track-format.md
  workspace/    source_track/ and target_track/ (tracks, README.md, previews)
  generation/   generated.mp4, comparison.mp4, target_overlay.mp4, generation.json
  rounds/r1/    review/review.json, the fixed tracks and generation/ for the revised video
```

- `result.json` names the final video in `final.generated`. When a review revises the tracks, the final video is the one in `rounds/r<N>/generation/`.
- If a review gives no verdict, `result.json` has a `warning`, which the CLI and the UI also show.
- Physics runs have a `reconstruct/` and an `edit/` folder instead. The tracks and the video are in `edit/`.
- In physics runs, `edit/results/comparison.mp4` puts the input next to the Blender renders of the reconstruction and of the edit.
- The track files follow [prompts/track-format.md](prompts/track-format.md).

</details>

<details>
<summary><b>How it works</b>: tracks, review and physics</summary>

**Tracks.**
- The agent reads `task/TASK.md`, the edit prompt and [prompts/track-format.md](prompts/track-format.md).
- It writes the source and target tracks with the tools described in [tools/README.md](tools/README.md).
- [agentic_motion/checker/check_tracks.py](agentic_motion/checker/check_tracks.py) validates the tracks. With hints, it also verifies the hint positions.

**Review.**
- A new agent session gets the generated video, the target tracks drawn over it and the requirements.
- It writes `review.json` with a verdict, `accept` or `revise`, and the issues it found, with their frame ranges.
- On `revise`, the same session is resumed with [prompts/FIX.md](prompts/FIX.md). It edits the tracks and records the changes in `changes.md`, and the video is generated again.

**Physics.** The agent works in two sessions:
- In the first session it rebuilds the video in Blender: camera, geometry and motion.
- In the second session it starts from copies of that world and simulates the edit from a chosen frame on.

The harness then:
- checks both worlds;
- re-runs the simulation offline in the sandbox, to confirm that the edited motion comes from physics;
- exports the source tracks from the reconstruction and the target tracks from the edited world.

The prompts are in [prompts/physics/](prompts/physics/), and the checks are in [physics_checker/](physics_checker/).

</details>

<details>
<summary><b>Sandbox</b>: what the agent can access</summary>

Each agent session runs inside a Landlock sandbox ([agentic_motion/sandbox.py](agentic_motion/sandbox.py)). Inside it, the agent:

- can read system folders, the tool repositories, environments and checkpoints, and the run's `input/` and `task/` folders;
- can write only to `workspace/` and to its own home folder, `session/`;
- can open outgoing TCP connections only on port 443, for the model API.

The agent's login file is linked read-only into the session's home folder: `~/.codex/auth.json` for Codex, `~/.claude/.credentials.json` for Claude Code. These environment variables are passed through when they are set:
- `OPENAI_API_KEY` and `CODEX_API_KEY`
- `ANTHROPIC_API_KEY` and `CLAUDE_CODE_OAUTH_TOKEN`

If your kernel has no Landlock, set the following in your config. The agent then runs as your user, with your permissions.

```toml
[sandbox]
enabled = false
```

</details>

<details>
<summary><b>License</b>: code and LoRA under Apache-2.0, except the files from 4DCodeBench</summary>

- The code and our LoRA weights are released under the [Apache License 2.0](LICENSE), except the files adapted from 4DCodeBench below.
- Parts of physics mode are adapted from [4DCodeBench](https://github.com/4DCodeBench/4DCodeBench). The files taken from it, in `prompts/physics/` and `physics_checker/`, belong to its authors and are not covered by our Apache-2.0 license.
- The LoRA builds on [Go-with-the-Track](https://github.com/Eyeline-Labs/Go-with-the-Track) and [Wan2.2](https://github.com/Wan-Video/Wan2.2), both under Apache-2.0.
- [v2v/pipeline_v2v.py](v2v/pipeline_v2v.py) adapts three of Go-with-the-Track's pipeline units for video-to-video generation.
- [NOTICE](NOTICE) repeats these attributions.
- The setup scripts download the following from their official sources, and each keeps its own license: [SAM 3](https://github.com/facebookresearch/sam3), [AllTracker](https://github.com/aharley/alltracker), [ViPE](https://github.com/nv-tlabs/vipe), [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) and [Blender](https://www.blender.org).

</details>

## Citation

```bibtex
@article{fan2026agentic,
  title   = {Agentic Video Motion Editing with Point Tracks},
  author  = {Fan, Cheng-De and Shan, Mian-Heng and Lee, Ming-Lun and Wu, Kun-Ru and Tseng, Yu-Chee and Lee, Yao-Chih and Huang, Jia-Bin and Liu, Yu-Lun},
  journal = {arXiv preprint arXiv:2612.17336},
  year    = {2026}
}
```
