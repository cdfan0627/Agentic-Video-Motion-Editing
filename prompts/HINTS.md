
## User hints

The user has also sketched part of the target: `{{paths.hints}}` gives, for one or more points, where each point must be in the edited video at a few frames.
`{{paths.hints_image}}` draws these positions over frame 0, labelled with their frame numbers.

```json
{"hints": [{"id": "h1", "label": "...", "targets": [{"frame": 0, "x": 337.8, "y": 90.4}, {"frame": 14, "x": 288.0, "y": 205.6}]}]}
```

- Coordinates are in original video pixels, like the tracks; frames are indices `0 … {{video.frames_minus_one}}`.
- A hint does not say which point of the scene it is. Work it out from its positions and the prompt.
  A hint position on a frame before the edit begins lies on the point itself in the source video.
- `label` and `note`, when present, are the user's own words for the point; an automatic label such as `hint_1` carries no meaning.

Requirements:

- For each hint, your target tracks must include one track that is valid at every hint frame and lies within {{hints.tolerance_px}} px of the hint position there.
  This can be a track you would place anyway; add one if needed.
- The hints are sparse: between, before and after the hint frames, author the motion yourself.
  It does not have to follow straight lines between hint positions; it must stay smooth and physically plausible.
  Other points of the same entity, and every entity the edit affects, must move consistently with the hinted points.
- The hints and the prompt describe the same edit. Where they seem to disagree, meet the hint positions and follow the prompt for everything else.
- In `target_track/README.md`, name the track that carries each hint.

The checker verifies the hint positions; a submission that misses one fails.
