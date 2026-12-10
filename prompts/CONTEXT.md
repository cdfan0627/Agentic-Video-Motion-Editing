
## Context video

`{{paths.context_video}}` is a context video: {{context_video.frames}} frames, {{context_video.fps}} fps, {{context_video.width}} × {{context_video.height}} pixels.
It is a different video, with other subjects, another scene and another camera, that shows real motion of the kind the edit asks for.
The prompt says what the edit is. The context video shows how such motion looks, including what words cannot describe precisely.{{context_video_note}}

- Use it as the reference for the motion in the target tracks: poses, timing and rhythm, gait, how bodies make contact and react, and the paths and speeds of the moving parts.
- You may run the tools on it as on the original video, for example to track points on its subjects, and transfer the measured motion to the corresponding entities of the original video.
- Adapt what you transfer to those entities: their size, proportions, position and orientation in the frame, their pose where the edit begins, the scene and the camera of the original video.
  Its length need not match the original video's: choose the part to follow so that the edit fits the original video's frames, and keep the motion's speed realistic.
- Only its motion carries over. Its subjects, scene and camera motion do not appear in the edited video, and background points stay exactly as in the original video.
- Where the prompt and the context video disagree, follow the prompt.
- In the target tracks' `README.md`, also say what you took from the context video and how you adapted it.
