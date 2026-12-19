# postptv / openptv2 trajectory zarr — schema & conventions

The input to `trajectory_animation.py` is the output of the post-processing stage of the openptv2 pipeline
(`build_postptv_clean.py`, then `merge_dual_rig.py` for the two-rig setup, or a single-rig run). It is a
**zarr v3 group** (chunked, usually zstd). The renderer only *needs* three arrays; everything else is
optional and used when present.

## Layout

```
<name>.zarr/                 # zarr_format 3
├── zarr.json                # group attrs: units, up-axis, chamber, cross-rig alignment (see "Attributes")
├── trajectories/            # one ROW PER TRACKED POINT  (REQUIRED)
│   ├── trajid  int64       #   which trajectory the point belongs to
│   ├── time    int64       #   frame index (e.g. 1901..2400); monotonic per track
│   ├── pos     float64[N×3]#   position, in the stored unit (metres for postptv)
│   ├── vel     float64[N×3]#   velocity, same unit / frame (optional; derived from pos if absent)
│   └── accel   float64[N×3]#   acceleration (optional; unused by the renderer)
└── track_info/            # one ROW PER TRAJECTORY (optional; categorical colour fields)
    ├── trajid        int64   #   matches trajectories/trajid
    ├── rig           int64   #   which rig the track came from (0 = rig 1–4, 1 = rig 5–8, …)
    ├── partner       int64   #   the matching track id in the other rig (-1 if none)
    ├── duplicate     bool    #   flagged as a duplicate after cross-rig merge
    └── shared_points int64   #   number of points shared with its partner
```

- `trajectories` is **sorted by track then frame** in the verified example, but the renderer re-sorts with
  `np.lexsort((frame, trajid))`, so it does not require the input to be pre-sorted.
- `pos`, `vel`, `accel` are 3-vectors. `vel`/`accel` use the **same unit as `pos`** and are per-frame
  (1 s = 1 frame at 10 Hz here, but the renderer never assumes that — it only uses `vel` for colouring and
  the `time` array for spacing, so any frame rate works).

## Attributes (group `zarr.json`)

These are *hints*, not requirements — the renderer falls back sensibly when they are absent:

- `units` — e.g. `"m, barrel frame (origin on axis mid-height, +Y up)"`. **Often missing or `None`.**
  The renderer parses it for `mm` vs `m`; when it cannot, it assumes **metres** (the postptv/openptv2
  convention) and displays in **mm**.
- The up-axis — read from `units` text ("+Y up") or set via the `up` CONFIG key (default `"y"`).
- Cross-rig alignment (merged zarr only): `rig58_to_rig14` = `{matrix, offset_mm, n_pairs, spread_mm}`,
  `barrel_from_rig14_mm = [0, -1175, 0]`, `n_rig14`, `duplicates_kept`, `dup_mm`. Purely informative for
  the renderer (it does not re-merge rigs).

## Conventions the renderer applies

- **Unit / display.** `pos`/`vel` are multiplied by a single `scale` to reach the display unit:
  `×1000` when stored in metres and displayed in mm, `×0.001` the reverse, `×1` when they match. The chamber
  (if given) is always interpreted in **display** units.
- **Display axis order.** The view is reordered to `[x, up, z]` so the chosen `up` axis is vertical
  (middle), with the two remaining axes as x and z; axis titles are relabelled accordingly.
- **Colour modes.** `speed` = ‖vel‖ (one blue ramp); `vertical velocity` = the up-axis component,
  diverging blue(negative/down)→neutral→red(positive/up); any `track_info` field = categorical hues.
  Diverging uses a light-neutral middle so near-zero heads stay visible on white.
- **Track filtering.** A point is shown only if its track has ≥ `min_len` frames and its frame is inside the
  `frame_range`; short/jittery tracks are dropped to keep the scene readable.

## What "single-rig" vs "merged" changes

A single-rig zarr has the same `trajectories/` group and may have `track_info/` **without** `rig`/`partner`
(there is only one rig). The renderer auto-discovers which `track_info` fields exist and only offers them as
colour modes, so the same template runs on either without editing.
