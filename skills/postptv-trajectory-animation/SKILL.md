---
name: postptv-trajectory-animation
description: >-
  Turn a 3D-PTV / PIV result into an interactive 3D animation and a video. The input is a postptv or
  openptv2 zarr of tracked-object trajectories (e.g. tracked bubbles in a chamber). Use this whenever
  the user wants to visualize, animate, render, or "make a video" of trajectories / tracked points /
  PIV / PTV tracking output — "make an animation of these trajectories", "visualize my postptv zarr",
  "render the bubble tracks", "plot the 3D trajectories", "turn this openptv result into a video",
  "animate the merged tracks" — even if they don't name a tool. Produces a self-contained Plotly HTML
  (play button + frame slider, colour by speed / vertical velocity / rig) and an off-screen PyVista MP4,
  both built by a marimo notebook so the look can be tuned interactively.
---

# 3D trajectory animation from a postptv / openptv2 zarr

Make an interactive 3D animation and a video of the trajectories in a 3D-PTV/PIV result. The input is
a **zarr group** written by the post-processing stage of the openptv2 pipeline (`build_postptv_clean.py`
then `merge_dual_rig.py`, or a single-rig run). The reusable renderer is the marimo notebook in
`scripts/trajectory_animation.py`; it reads the zarr, auto-discovers the rest, and emits two files.

## When to use this skill

The result of a PTV/PIV tracking run — a 3D zarr of object positions over frames — and the user wants to
**see it move**. This covers: "animate/visualize/render these trajectories", "make a video of the
tracks", "plot the bubble tracks", "turn this openptv/postptv result into a 3D view", and asking for a
colour-by-speed or colour-by-velocity view of a zarr of points.

## The workflow

1. **Find the zarr.** It is the postptv output: a `*_clean.zarr` or `*_merged.zarr` group (look in a run's
   `res/` folder, or next to the openptv2 YAMLs). If the user points at a folder, find the zarr group
   (`zarr.json` with a `trajectories/` subgroup).
2. **Copy the template** `scripts/trajectory_animation.py` next to (or in a working dir for) the zarr, and
   **edit its `CONFIG` cell**: set `zarr` (path), `up` (the vertical axis), and `chamber` if the scene is a
   known cylinder. Leave the rest as defaults unless the user asks for a specific look.
3. **Run it.** `uv run trajectory_animation.py` writes the HTML and, by default, the MP4 (a few minutes).
   For a fast HTML-only run, set `render_mp4=False`. Or `uvx marimo edit --sandbox trajectory_animation.py`
   to tune the sliders live, tick **also render MP4**, then **Write files**.
4. **Verify** (below), then show the user the HTML (double-click) and the MP4.

## The CONFIG cell (the only thing you normally edit)

| key | meaning | default |
|---|---|---|
| `zarr` | path to the postptv zarr (relative = next to the notebook) | `trajectories_merged.zarr` |
| `up` | vertical axis `"x"`/`"y"`/`"z"` (or 0/1/2); the view and "vertical velocity" use it | `"y"` |
| `display` | display units `"mm"`/`"m"`; `None` auto-detects from the zarr's `units` attr | `None` |
| `chamber` | `dict(r=, h=, center=(,))` in display units for a cylindrical outline, or `None` to auto-derive the view from the data | `None` |
| `color` | `"speed"` · `"vertical velocity"` · or a `track_info` field name (e.g. `"rig"`) | `"vertical velocity"` |
| `min_len`, `tail_mp4`, `tail_html`, `fps`, `n_preview`, `step`, `frame_range`, `out_stem` | the look/render controls | see the template |
| `render_mp4` | also render the MP4 (every track, slower). `False` → write the HTML only | `True` |

Everything else — display units, frame range, the view box, and which `track_info` fields are available as
colour modes — is read from the zarr, so the same template works on any postptv result.

## The zarr input

A zarr v3 **group** with a `trajectories/` subgroup (one row per tracked point): `trajid` (int),
`time` (int frame), `pos` (float, N×3), and usually `vel` (N×3) and `accel` (N×3). An optional
`track_info/` subgroup (one row per trajectory) carries `trajid` plus categorical fields such as `rig`
(which rig the track came from), `partner` (the matching track in the other rig), `duplicate`, `shared_points`.
Group attributes often carry `units` (e.g. `"m, ... +Y up"`), the chamber, and the cross-rig alignment.
The renderer needs only `trajid`, `time`, `pos`; `vel`/`track_info`/attributes are optional and used when
present. See `references/zarr-schema.md` for the full schema and conventions.

## Best practices (and the gotchas behind them)

These were learned the hard way; keep them when you tune or extend the template.

- **Detect the stored unit from the *data*, and assume metres when the `units` attr is missing.** The
  postptv/openptv2 zarr stores positions in metres, but many writes carry **no `units` attribute at all**
  (it can be `None` / absent). A naive "no `mm` in the string → treat as metres to *display*" guess then
  leaves positions in metres while a chamber given in mm (e.g. r=3575) is a thousand times larger — every
  object collapses to a centre dot and the velocity colourbar (≈±0.2) rounds to all `0` ticks. The fix:
  when the attr is missing/empty, assume *stored* = metres and *display* = mm (scale ×1000); only skip the
  scale when the data really is already in the display unit. A single centre dot or all-`0` ticks means
  the scale is wrong, not the data.
- **Decouple the two tails.** The HTML embeds every frame's tail points, so a long tail blows it up to
  hundreds of MB; the MP4 renders every track every frame and is fine with a long tail. Use a short
  `tail_html` (≈8) and a long `tail_mp4` (≈40). A single shared tail is the classic mistake.
- **Put the colour-bar title above the bar, not beside it.** In the MP4 the per-frame scalar bar redraws
  over the bottom strip and covers a title drawn beside it; draw the title just above the bar's top so it
  stays visible.
- **Colour signed velocity blue→neutral→red** (down/cold → up/hot) with a light-neutral middle so near-zero
  heads stay visible on the white background.
- **Off-screen MP4 needs `pv.Plotter(off_screen=True)`.** It works on macOS but first import of pyvista/VTK
  is heavy; `uv run` installs it once and caches it.
- **Auto-derive the view box from data percentiles** when there's no chamber, and draw the chamber/bounding
  box *before* `reset_camera()` so the camera fits it.
- **Run as a script writes both files** (`uv run ...py` sets marimo's mode to "script"); the button path is
  for the live notebook.

## Outputs

- `<stem>.html` — always written. Self-contained Plotly 3D (double-click, offline): a random sample of
  tracks, play/pause and a frame slider, colour by the chosen mode, a chamber or bounding-box outline.
- `<stem>.mp4` — optional (when `render_mp4` is on, the default). Every track, every frame, longer tail,
  off-screen PyVista render at `fps`. This is the slow part; set `render_mp4=False` (or untick the box)
  for a fast HTML-only run.

## Verifying after a render

- Always check the HTML: open it (double-click) and confirm the tracks play and the colour reads. Confirm
  its size is sane (a few MB to ~50 MB); a jump to hundreds of MB means the HTML tail is too long.
- If you rendered the MP4, verify it too:
  - `ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames,r_frame_rate,duration <stem>.mp4`
    confirms the video is the full frame range.
  - Extract a frame and look at it: `ffmpeg -y -loglevel error -i <stem>.mp4 -vf "select=eq(n\,120)"
    -vframes 1 /tmp/f.png` — check the colour map reads (blue down / red up), the title isn't clipped, and
    the objects fill the scene. A single centre dot or all-`0` colour-bar ticks means the unit scale is
    wrong (see the gotcha above), not the data.
