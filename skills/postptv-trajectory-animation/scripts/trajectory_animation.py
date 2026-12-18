# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.17", "numpy>=2", "zarr>=3", "plotly>=6", "pyvista>=0.44",
#     "matplotlib>=3.8", "imageio[ffmpeg]>=2.34",
# ]
# ///
"""3D trajectory animation from a postptv / openptv2 zarr result (marimo).

Reads a zarr group (output of the openptv2 -> postptv chain: build_postptv_clean.py +
merge_dual_rig.py, or a single-rig run) and makes an interactive animation, plus an optional video:
  * <stem>.html : interactive 3D (Plotly), play + frame slider, a random sample of tracks, short
    tail, self-contained (double-click, offline). Always written.
  * <stem>.mp4  : every track, every frame, longer tail, rendered off screen with PyVista. The slow
    part -- written only when `render_mp4` is True (default) or the "also render MP4" box is ticked.

Edit the CONFIG cell per run (zarr path, up-axis, optional chamber, slider defaults); units, frame
range, view box and categorical colour fields are read from the zarr.

Interactive:          uvx marimo edit --sandbox trajectory_animation.py
HTML only (fast):     render_mp4=False, then  uv run trajectory_animation.py
Both files:           uv run trajectory_animation.py   (render_mp4 defaults to True)
"""

import marimo

__generated_with = "0.17.0"
app = marimo.App(width="full")


@app.cell
def _():
    import pathlib

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import zarr

    return go, mo, np, pathlib, zarr


@app.cell
def _(mo):
    mo.md("""
    # 3D trajectory animation (postptv zarr)

    Every point is a tracked object; the line behind it is its path over the last `tail` frames.
    Edit the **CONFIG** cell for your zarr, then **Write files** (or run as a script). Units,
    frame range, view box and colour-by fields are read from the zarr automatically.
    """)
    return


@app.cell
def _(mo):
    # ============================================================
    # EDIT PER RUN.  `zarr` resolves relative to this notebook if not absolute.
    # ============================================================
    CONFIG = dict(
        zarr="trajectories_merged.zarr",        # postptv zarr (merged or single-rig)
        up="y",                                  # "x" | "y" | "z" (or 0/1/2): the vertical axis
        display=None,                            # "mm" | "m"; None -> auto from the zarr's units attr
        chamber=None,                            # dict(r=3575., h=3580., center=(0,0,0)) in display units, or None
        color="vertical velocity",               # "speed" | "vertical velocity" | <track_info field>
        min_len=50,                              # shortest track shown [frames]
        tail_mp4=40,                             # MP4 tail [frames]
        tail_html=8,                             # HTML tail [frames] -- shorter keeps the HTML small
        fps=10,                                  # MP4 frames per second
        render_mp4=True,                         # also render the MP4 (every track, slower). False -> HTML only
        n_preview=1500,                          # tracks in the interactive 3D view
        step=2,                                  # 3D view: every n-th frame
        frame_range=None,                        # [first, last] to render, or None for the whole range
        out_stem="trajectories_animation",
    )
    return CONFIG


@app.cell
def _(CONFIG, mo, np, pathlib, zarr):
    HERE = mo.notebook_dir()
    zp = pathlib.Path(CONFIG["zarr"])
    zp = zp if zp.is_absolute() else HERE / zp
    g = zarr.open_group(str(zp), mode="r")
    attrs = getattr(g, "attributes", {}) or {}

    def _up_index(v):
        return {"x": 0, "y": 1, "z": 2, "0": 0, "1": 1, "2": 2}[str(v).lower()]

    def _display_perm(up):
        ax = [a for a in (0, 1, 2) if a != up]          # put the up-axis in the middle
        return [ax[0], up, ax[1]]

    def _resolve_units(a, requested):
        # -> (scale, display). The postptv/openptv2 zarr stores positions in metres; many carry no
        # `units` attr at all, so a missing/empty attr means "metres", NOT "display as metres".
        u = str(a.get("units", "") or "").lower()
        stored = "mm" if "mm" in u else ("m" if "m" in u else "m")  # assume metres when unknown
        if requested in ("mm", "m"):
            disp = requested
        else:
            disp = "mm" if stored != "m" else "mm"   # metres -> show mm (postptv convention)
        if stored == disp:
            return 1.0, disp
        return 1000.0 if stored == "m" else 1.0 / 1000.0, disp

    def _view_box(pos, chamber):
        if chamber:
            r, h = chamber["r"], chamber["h"]
            c = np.asarray(chamber.get("center", (0.0, 0.0, 0.0)), float)
            return np.array([c[0] - r, c[1] - h / 2, c[2] - r]), np.array([c[0] + r, c[1] + h / 2, c[2] + r])
        return np.percentile(pos, 0.5, axis=0), np.percentile(pos, 99.5, axis=0)

    def _vel_from_pos(tid, frame, pos):
        # fallback when the zarr has no velocity: per-frame central difference (display units / frame)
        vel = np.zeros_like(pos)
        for i in range(1, len(pos) - 1):
            df = (frame[i + 1] - frame[i - 1]) or 1
            vel[i] = (pos[i + 1] - pos[i - 1]) / df
        return vel

    # ---- load required trajectory arrays, then permute columns to display order [x, up, z] ----
    t = g["trajectories"]
    tid_all, frame, pos = t["trajid"][...], t["time"][...], t["pos"][...]
    scale, disp = _resolve_units(attrs, CONFIG["display"])
    up = _up_index(CONFIG["up"])
    perm = _display_perm(up)
    pos = (pos * scale)[:, perm]

    if "vel" in t:
        vel = (t["vel"][...] * scale)[:, perm]
    else:
        vel = _vel_from_pos(tid_all, frame, pos)

    order = np.lexsort((frame, tid_all))
    tid, frame, pos, vel = tid_all[order], frame[order], pos[order], vel[order]
    _ids, _cnt = np.unique(tid, return_counts=True)
    track_len = np.repeat(_cnt, _cnt)

    groups = {}
    if "track_info" in g:
        info = g["track_info"]
        itid = info["trajid"][...]
        o = np.argsort(itid)
        for fld in ("rig", "partner", "shared_points", "duplicate"):
            if fld in info:
                groups[fld] = info[fld][...][o][np.searchsorted(itid[o], tid)]

    FIRST, LAST = int(frame.min()), int(frame.max())
    lo, hi = _view_box(pos, CONFIG["chamber"])
    axis_names = [["x", "y", "z"][perm[0]], ["x", "y", "z"][up], ["x", "y", "z"][perm[2]]]
    n_trajs = len(_ids)
    mo.md(f"**{n_trajs:,} trajectories, {len(tid):,} points, frames {FIRST}-{LAST}** "
          f"(display {disp}; up={axis_names[1]}; "
          + (f"chamber r={CONFIG['chamber']['r']} h={CONFIG['chamber']['h']}" if CONFIG["chamber"] else "auto view box")
          + (f"; colour fields: {', '.join(groups)}" if groups else "") + ".")
    return (attrs, axis_names, CONFIG, FIRST, HERE, LAST, disp, frame, groups, hi, lo, n_trajs, pos,
            tid, track_len, vel)


@app.cell
def _(CONFIG, FIRST, LAST, groups, mo, n_trajs):
    color_opts = ["speed", "vertical velocity"] + list(groups.keys())
    default_color = CONFIG["color"] if CONFIG["color"] in color_opts else "vertical velocity"
    min_len = mo.ui.slider(10, 300, value=CONFIG["min_len"], step=10, label="shortest track shown [frames]")
    color_by = mo.ui.dropdown(color_opts, value=default_color, label="colour by")
    tail = mo.ui.slider(0, 120, value=CONFIG["tail_mp4"], label="MP4 tail [frames]")
    tail_html = mo.ui.slider(0, 60, value=CONFIG["tail_html"], label="HTML tail [frames] (shorter = smaller file)")
    _fr = CONFIG.get("frame_range")
    frames = mo.ui.range_slider(FIRST, LAST, value=(_fr if _fr else [FIRST, LAST]), label="frames", full_width=True)
    n_preview = mo.ui.slider(100, 8000, value=min(CONFIG["n_preview"], n_trajs),
                             step=max(1, CONFIG["n_preview"] // 10), label="tracks in the 3D view")
    step = mo.ui.dropdown({"1": 1, "2": 2, "5": 5}, value=str(CONFIG["step"]), label="3D view: every n-th frame")
    fps = mo.ui.slider(5, 30, value=CONFIG["fps"], label="MP4 frames per second")
    make_mp4 = mo.ui.checkbox(label="also render MP4 (every track, slower)", value=CONFIG["render_mp4"])
    write = mo.ui.run_button(label="Write files")
    mo.vstack([mo.hstack([min_len, color_by, tail, tail_html]),
               mo.hstack([n_preview, step, fps, make_mp4]),
               mo.hstack([write, mo.md("_HTML is written every time; the MP4 only if the box above is ticked._")]),
               frames])
    return color_by, fps, frames, make_mp4, min_len, n_preview, step, tail, tail_html, write


@app.cell
def _(axis_names, color_by, disp, frame, frames, groups, min_len, np, pos, tid, track_len, vel):
    # Points shown: tracks of min_len frames or more, inside the frame range.
    _keep = (track_len >= min_len.value) & (frame >= frames.value[0]) & (frame <= frames.value[1])
    sel = dict(tid=tid[_keep], frame=frame[_keep], pos=pos[_keep].astype(np.float32))

    # One colour job per mode.
    if color_by.value == "speed":
        _v = np.linalg.norm(vel[_keep], axis=1)
        COLOR = dict(title=f"speed · colour = |velocity| [{disp}/s]", cmin=0.0, cmax=float(np.percentile(_v, 99)),
                     stops=["#9dc8f7", "#519ced", "#2370cd", "#0f4a96", "#0e3d7e"])
    elif color_by.value == "vertical velocity":
        _v = vel[_keep, 1]                                     # column 1 is the up-axis (after permute)
        _m = float(np.percentile(np.abs(_v), 99))
        COLOR = dict(title=f"vertical ({axis_names[1]}) velocity · red up, blue down [{disp}/s]",
                     cmin=-_m, cmax=_m,
                     stops=["#0f4a96", "#519ced", "#e8e8e8", "#f07a7b", "#b52a2b"])
    else:                                                      # a categorical track_info field
        _v = groups[color_by.value][_keep].astype(float)
        cats = sorted(int(x) for x in np.unique(_v))
        hues = ["#257de0", "#f47230", "#43aa8b", "#9a4f9b", "#f7b538", "#c44e52"]
        COLOR = dict(title=color_by.value, cmin=0.0, cmax=float(len(cats) - 1 or 1),
                     stops=[hues[i % len(hues)] for i in range(len(cats))],
                     categories=[str(c) for c in cats])
    sel["value"] = _v.astype(np.float32)
    return COLOR, sel


@app.cell
def _(np):
    def window(sel, lo, hi):
        """Rows of sel with lo <= frame <= hi (sel is sorted by track, then frame)."""
        return np.flatnonzero((sel["frame"] >= lo) & (sel["frame"] <= hi))

    def tail_lines(sel, rows):
        """Points of the tails, one NaN row between tracks so each track is its own line."""
        t = sel["tid"][rows]
        brk = np.flatnonzero(t[1:] != t[:-1]) + 1
        return (np.insert(sel["pos"][rows], brk, np.nan, axis=0),
                np.insert(sel["value"][rows], brk, 0.0))

    def bbox_lines(lo, hi):
        """Outline of the data bounding box (used when there is no chamber)."""
        c = [[lo[0], lo[1], lo[2]], [lo[0], lo[1], hi[2]], [lo[0], hi[1], hi[2]], [lo[0], hi[1], lo[2]],
             [hi[0], lo[1], lo[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [hi[0], hi[1], lo[2]]]
        parts = []
        for i, j in ((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)):
            parts += [np.array([c[i], c[j]]), np.full((1, 3), np.nan)]
        return np.vstack(parts)

    def chamber_lines(r, h, center=(0.0, 0.0, 0.0), n=120, verticals=8):
        """Outline of a cylindrical chamber along the (middle) up-axis: two rims, a mid ring, wall lines."""
        a = np.linspace(0, 2 * np.pi, n)
        cx, cy, cz = center
        parts = []
        for yy in (cy - h / 2, cy, cy + h / 2):
            parts += [np.c_[cx + r * np.cos(a), np.full(n, yy), cz + r * np.sin(a)], np.full((1, 3), np.nan)]
        for b in np.linspace(0, 2 * np.pi, verticals, endpoint=False):
            parts += [np.array([[cx + r * np.cos(b), cy - h / 2, cz + r * np.sin(b)],
                                [cx + r * np.cos(b), cy + h / 2, cz + r * np.sin(b)]]),
                      np.full((1, 3), np.nan)]
        return np.vstack(parts)

    return bbox_lines, chamber_lines, tail_lines, window


@app.cell
def _(axis_names, bbox_lines, chamber_lines, COLOR, CONFIG, disp, frames, go, hi, lo, np, n_preview,
      sel, step, tail_html, tail_lines, window):
    # Plotly: a random sample of tracks (seed 0), one animation frame every `step` frames.
    def plotly_animation():
        ids = np.unique(sel["tid"])
        pick = np.random.default_rng(0).choice(ids, size=min(n_preview.value, len(ids)), replace=False)
        m = np.isin(sel["tid"], pick)
        sub = {k: v[m] for k, v in sel.items()}

        s = COLOR["stops"]
        if "categories" in COLOR:
            nv = len(COLOR["categories"])
            scale = [[(i - 0.5) / nv, s[i % len(s)]] for i in range(nv)]
            bar = dict(title=dict(text=COLOR["title"], side="right"), thickness=12, len=0.6, outlinewidth=0,
                       tickfont=dict(color="#666666"),
                       tickvals=[(i + 0.5) / nv for i in range(nv)], ticktext=COLOR["categories"])
        else:
            scale = [[i / (len(s) - 1), c] for i, c in enumerate(s)]
            bar = dict(title=dict(text=COLOR["title"], side="right"), thickness=12, len=0.6, outlinewidth=0,
                       tickfont=dict(color="#666666"))
        cmap = dict(colorscale=scale, cmin=COLOR["cmin"], cmax=COLOR["cmax"])

        def traces(f):
            xyz, val = tail_lines(sub, window(sub, f - tail_html.value, f))
            head = window(sub, f, f)
            p, v = sub["pos"][head], sub["value"][head]
            return [
                go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines", hoverinfo="skip",
                             line=dict(color=val, width=2, **cmap)),
                go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers",
                             marker=dict(color=v, size=2.5, colorbar=bar, **cmap),
                             hovertemplate="x %{x:.0f}<br>y %{y:.0f}<br>z %{z:.0f}<extra></extra>"),
            ]

        # static geometry: the chamber if given, else the data bounding box
        if CONFIG["chamber"]:
            ch = chamber_lines(CONFIG["chamber"]["r"], CONFIG["chamber"]["h"], CONFIG["chamber"].get("center", (0, 0, 0)))
        else:
            ch = bbox_lines(lo, hi)
        geom = [go.Scatter3d(x=ch[:, 0], y=ch[:, 1], z=ch[:, 2], mode="lines", hoverinfo="skip",
                             line=dict(color="#c2c2c2", width=2))]
        shown = list(range(frames.value[0], frames.value[1] + 1, int(step.value)))
        pad = 0.05 * (hi - lo)
        fig = go.Figure(data=geom + traces(shown[0]),
                        frames=[go.Frame(name=str(f), data=traces(f), traces=[1, 2]) for f in shown])
        play = dict(frame=dict(duration=100 * int(step.value), redraw=True), fromcurrent=True, transition=dict(duration=0))
        axis = dict(backgroundcolor="#ffffff", gridcolor="#e7e7e7", zerolinecolor="#c2c2c2",
                    tickfont=dict(color="#666666"), title_font=dict(color="#666666"))
        fig.update_layout(
            title=dict(text=f"{len(pick):,} sample tracks · colour: {COLOR['title']}",
                       font=dict(color="#191919", size=16)),
            showlegend=False, height=820, paper_bgcolor="#ffffff", margin=dict(l=0, r=0, t=50, b=0), uirevision="keep",
            scene=dict(
                aspectmode="data",
                xaxis=dict(title=f"{axis_names[0]} [{disp}]", range=[lo[0] - pad[0], hi[0] + pad[0]], **axis),
                yaxis=dict(title=f"{axis_names[1]}, up [{disp}]", range=[lo[1] - pad[1], hi[1] + pad[1]], **axis),
                zaxis=dict(title=f"{axis_names[2]} [{disp}]", range=[lo[2] - pad[2], hi[2] + pad[2]], **axis),
                camera=dict(up=dict(x=0, y=1, z=0), eye=dict(x=1.0, y=0.55, z=1.0)),
            ),
            updatemenus=[dict(type="buttons", direction="left", x=0.02, y=0.06, xanchor="left", showactive=False,
                              buttons=[dict(label="▶ play", method="animate", args=[None, play]),
                                       dict(label="❚❚ pause", method="animate",
                                            args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])],
            sliders=[dict(x=0.15, len=0.83, y=0.06, currentvalue=dict(prefix="frame "), pad=dict(t=0),
                          steps=[dict(label=str(f), method="animate",
                                      args=[[str(f)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                           transition=dict(duration=0))]) for f in shown])],
        )
        return fig

    fig = plotly_animation()
    fig
    return (fig,)


@app.cell
def _(axis_names, bbox_lines, chamber_lines, COLOR, CONFIG, frames, hi, lo, np, sel, tail, window):
    # PyVista: every track, every frame, rendered off screen into an MP4.
    def render_mp4(path, fps, size=(1600, 960)):  # both divisible by 16 (video codecs)
        import pyvista as pv
        from matplotlib.colors import LinearSegmentedColormap, ListedColormap

        s = COLOR["stops"]
        if "categories" in COLOR:
            cmap = ListedColormap([s[i % len(s)] for i in range(len(COLOR["categories"]))])
            clim = [0.0, len(COLOR["categories"]) - 1]
        else:
            cmap = LinearSegmentedColormap.from_list("c", s)
            clim = [COLOR["cmin"], COLOR["cmax"]]

        pl = pv.Plotter(off_screen=True, window_size=size)
        pl.set_background("white")
        if CONFIG["chamber"]:
            ch = chamber_lines(CONFIG["chamber"]["r"], CONFIG["chamber"]["h"], CONFIG["chamber"].get("center", (0, 0, 0)))
        else:
            ch = bbox_lines(lo, hi)
        for seg in np.split(ch, np.flatnonzero(np.isnan(ch[:, 0]))):
            seg = seg[~np.isnan(seg[:, 0])]
            if len(seg) > 1:
                pl.add_mesh(pv.lines_from_points(seg), color="#c2c2c2", line_width=2)
        pl.view_vector((0.55, 0.42, 0.73), viewup=(0.0, 1.0, 0.0))
        pl.reset_camera()
        pl.camera.zoom(1.4)
        cam = pl.camera
        pan = 0.03 * (hi[1] - lo[1])                       # clear the bottom of the chamber from the bar
        cam.focal_point = tuple(np.add(cam.focal_point, (0.0, -pan, 0.0)))
        cam.position = tuple(np.add(cam.position, (0.0, -pan, 0.0)))
        pl.add_axes(xlabel=axis_names[0], ylabel=f"{axis_names[1]} (up)", zlabel=axis_names[2],
                    color="#666666", line_width=2)

        bar = dict(title="", color="#666666", vertical=False, position_x=0.36, position_y=0.02,
                   width=0.36, height=0.06, fmt="%.0f", n_labels=5, label_font_size=12)
        if "categories" not in COLOR:
            # the bar's own title collides with its labels and the per-frame scalar bar redraws over the
            # bottom strip, so put the title just above the bar where it stays visible.
            _title_y = int((0.02 + 0.06 + 0.015) * size[1])
            pl.add_text(COLOR["title"], position=(int(0.36 * size[0]) - 250, _title_y),
                        font_size=10, color="#666666")
        else:
            pl.add_legend([(c, s[i % len(s)]) for i, c in enumerate(COLOR["categories"])], bcolor="white",
                          face="circle", size=(0.12, 0.08), loc="upper right")

        pl.open_movie(str(path), framerate=fps, quality=6)
        for f in range(frames.value[0], frames.value[1] + 1):
            rows = window(sel, f - tail.value, f)
            t = sel["tid"][rows]
            brk = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1, len(rows)]
            runs = np.c_[brk[:-1], brk[1:]]
            runs = runs[runs[:, 1] - runs[:, 0] > 1]
            if len(runs):
                cells = np.concatenate([np.r_[b - a, np.arange(a, b)] for a, b in runs])
                lines = pv.PolyData(sel["pos"][rows].astype(float), lines=cells)
                lines["v"] = sel["value"][rows]
                pl.add_mesh(lines, scalars="v", cmap=cmap, clim=clim, line_width=2, name="tails", show_scalar_bar=False)
            else:
                pl.remove_actor("tails")
            head = window(sel, f, f)
            pts = pv.PolyData(sel["pos"][head].astype(float))
            pts["v"] = sel["value"][head]
            pl.add_mesh(pts, scalars="v", cmap=cmap, clim=clim, point_size=5, render_points_as_spheres=True,
                        name="heads", show_scalar_bar="categories" not in COLOR, scalar_bar_args=bar)
            pl.add_text(f"frame {f}   ·   {len(head):,} objects", position=(24, size[1] - 44),
                        font_size=11, color="#191919", name="label")
            pl.write_frame()
        pl.close()
        return path

    return (render_mp4,)


@app.cell
def _(CONFIG, fig, fps, HERE, make_mp4, mo, render_mp4, write):
    # Writes the HTML whenever it runs (button, or a script run). The MP4 is the slow part -- every track,
    # every frame -- so it is rendered only when asked.
    if write.value or mo.app_meta().mode == "script":
        html = HERE / f"{CONFIG['out_stem']}.html"
        fig.write_html(html, include_plotlyjs=True, auto_play=False)
        print(f"wrote {html}")
        if make_mp4.value:
            mp4 = render_mp4(HERE / f"{CONFIG['out_stem']}.mp4", fps=fps.value)
            print(f"wrote {mp4}")
            out = mo.vstack([mo.md(f"Wrote `{html.name}` and `{mp4.name}`."),
                             mo.video(src=str(mp4), controls=True, width=960)])
        else:
            out = mo.md(f"Wrote `{html.name}` only (MP4 skipped). Tick **also render MP4** and press "
                        "**Write files** to also make the video (every track; a few minutes).")
    else:
        out = mo.md("Press **Write files** to save the HTML"
                    + (" and the MP4" if make_mp4.value
                       else " (tick *also render MP4* for the video -- every track, a few minutes)."))
    out
    return


if __name__ == "__main__":
    app.run()
