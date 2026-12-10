# Track format

`F` is the frame count of the video and `N` the number of tracks.
Coordinates are in original video pixels: `x` points right, `y` points down, and `(0, 0)` is the top-left corner of the top-left pixel.
Every frame of the video is kept, with `frame_indices = arange(F)` and `timestamps_seconds = frame_indices / fps`.

## `source_track/`

```
source_track/
  source_tracks_2d.npz
  README.md
```

`source_tracks_2d.npz` (written with `np.savez` or `np.savez_compressed`, with no pickled objects):

| key | dtype | shape | meaning |
|---|---|---|---|
| `tracks_xy` | float32 | `[F, N, 2]` | pixel `(x, y)`; **NaN wherever `valid` is false** |
| `valid` | bool | `[F, N]` | the point is localized in this frame (finite and inside the image) |
| `visible` | bool | `[F, N]` | the point is visible (not occluded); must imply `valid` |
| `track_ids` | str | `[N]` | unique IDs such as `p00`, `p01`, … |
| `object_ids` | int64 | `[N]` | the entity each track belongs to, `0 … K-1` |
| `object_labels` | str | `[N]` | a short description of that entity, such as `white jersey #88`, `football` or `background` |
| `joint_names` | str | `[N]` | a short name of the tracked point, such as `left_wrist`, `ball_center` or `field_line_3` |
| `is_background` | bool | `[N]` | the point lies on static scenery |
| `added_for_edit` | bool | `[N]` | the track exists only for the edit and has no counterpart in the source video; it is invalid in every source frame |
| `llm_placed` | bool | `[F, N]` | the coordinate was set by you from inspecting the frame, not computed by a tool; only where `valid` |
| `queries_txy` | float64 | `[N, 3]` | `(frame, x, y)` of each track's query; the track must be valid there and pass through it; all NaN for `added_for_edit` tracks |
| `fps` | float64 | `[]` | frame rate of the video |
| `width`, `height` | int64 | `[]` | video size in pixels |
| `frame_indices` | int64 | `[F]` | `0 … F-1` |
| `timestamps_seconds` | float64 | `[F]` | `frame_indices / fps` |

All tracks of one object share one label. Background points all belong to one object, labelled `background`, and nothing else belongs to it.

You may add extra keys, such as raw tracker outputs or confidences, if they are plain arrays.

## `target_track/`

```
target_track/
  target_tracks_2d.npz
  README.md
```

`target_tracks_2d.npz` has the same keys as the source, except `queries_txy` and `llm_placed`, plus:

| key | dtype | shape | meaning |
|---|---|---|---|
| `edited` | bool | `[F, N]` | the target differs from the source at this point and frame |

- `track_ids`, `object_ids`, `object_labels`, `joint_names`, `is_background` and `added_for_edit` are identical to the source and in the same order. Every source track is a target track and vice versa.
- `added_for_edit` tracks are valid in at least one target frame and marked `edited` wherever they are valid.
- `F`, `fps`, `width` and `height` are identical to the source.
- Where `edited` is false and the source is valid, the target equals the source (within 0.1 px).
- Background points (`is_background`) are never edited: their `tracks_xy` and `valid` equal the source's and `edited` is false. Only `visible` may differ.
- The target may be valid where the source is not, for example when an edit brings a point into view.
  All target coordinates must still be inside the image wherever `valid` is true.

## What the harness adds afterwards

You do not need to write these. After your run, the harness generates `track.npy`, `track_valid.npy`, `track_visible.npy`, `tracks.csv`, `track_metadata.json`, `paired_tracks.npz` (`paired_tracks_v1`) and preview videos from the two NPZ files.
