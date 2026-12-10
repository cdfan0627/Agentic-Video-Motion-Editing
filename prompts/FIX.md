Your review is recorded in `{{paths.review}}` and can no longer be changed.
Your verdict was `revise`, so now change the tracks yourself to fix or reduce the problems you found.
You may add, remove or change any tracks.

## What you now have

- Your workspace `{{paths.workspace}}` holds a copy of the reviewed tracks in `source_track/` and `target_track/`. Edit them there.
  As in the original task, added tracks are points measured or placed by you in the source video (marked in `llm_placed`), or points that only the edit needs (`added_for_edit`). A removed track is removed from both files.
  There is no upper limit on the number of tracks, and points may lie on surfaces, such as the body or the head, not only on joints and landmarks.
- `{{paths.original_task}}`: the task the tracks were made for. Its rules for points and tracks apply to your changes.
  Where it says "the prompt", read the requirements in `{{paths.requirements}}`.
  Its paths refer to the first round. Your outputs go to your workspace instead, and its checker command checks the first round's tracks, not yours; use the checker named below.
- `{{paths.tools}}/README.md`: the tools, if you need to measure anything in the original video.
- Everything from your review: the original video, the requirements, the generated video, the overlay, the reviewed tracks in `{{paths.base}}` and the track format in `{{paths.track_format}}`.

## Output

- The revised tracks in `{{paths.workspace}}/source_track/` and `{{paths.workspace}}/target_track/`.
- A `README.md` in each of the two directories that describes the tracks as they are now and what you changed in this round.
- `{{paths.workspace}}/changes.md`: what you changed in the tracks and why, problem by problem.

`python {{paths.checker}}` checks the tracks and `changes.md`.
A round that fails the checker counts as failed.
