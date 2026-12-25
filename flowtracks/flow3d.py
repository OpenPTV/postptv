# SPDX-License-Identifier: BSD-3-Clause
# SPDX-FileCopyrightText: Alex Liberzon
"""An averaged flow field in a 3D window, step by step (the ``vtk`` extra).

Reads the ``.vti``/``.vtr`` series that
:func:`flowtracks.writers.write_eulerian_series` writes (grid in metres) and
shows streamlines, arrows, or speed and turbulent energy in a plane::

    postptv-flow3d vtk_output/
    postptv-flow3d vtk_output/ --record flow.mp4

In the window, the key ``m`` starts a film of what you do there, and stops it.
``--record`` only names the film. From Python::

    from flowtracks.flow3d import FlowViewer, load_series
    FlowViewer(load_series("vtk_output")).open()
"""

import logging
import queue
import threading
import time
import warnings
from pathlib import Path

import numpy as np

BACKGROUND = "#0f1720"
KEYS = {"l": "lines", "a": "arrows", "x": "section", "t": "turbulence"}
HELP = (
    "l lines   a arrows   x section   t turbulence   n next   b back   "
    "m movie   q close"
)


def _read(path):
    import pyvista as pv

    logging.disable(logging.ERROR)  # VTK complains about each all-NaN field
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pv.read(path)
    finally:
        logging.disable(logging.NOTSET)


def load_series(folder) -> list:
    """The steps (e.g. phases of a cycle) of a series that have data.

    Lengths become mm. A cell has no data when its velocity is NaN or exactly
    zero (what the writer puts there without ``keep_nan``). Raises
    ``ValueError`` when there is nothing to show.
    """
    folder = Path(folder)
    files = sorted([*folder.glob("*.vti"), *folder.glob("*.vtr")])
    if not files:
        raise ValueError(f"no .vti or .vtr files in {folder}")
    steps = []
    for f in files:
        s = _read(f)
        if "velocity" not in s.point_data:
            raise ValueError(f"{f} has no velocity")
        v = np.asarray(s["velocity"], dtype=float)
        ok = np.isfinite(v).all(axis=1) & (v != 0).any(axis=1)
        if not ok.any():
            continue
        data, units = {}, {}
        data["velocity"] = np.where(ok[:, None], v, 0.0)
        data["speed"] = np.linalg.norm(data["velocity"], axis=1)
        data["ok"] = ok.astype(float)
        sources = {"speed": "velocity"}
        for name in ("TKE_pooled", "TKE"):
            if name in s.point_data:
                data["turbulence"] = np.nan_to_num(np.asarray(s[name], dtype=float))
                sources["turbulence"] = name
                break
        for field, name in sources.items():
            if f"units:{name}" in s.field_data:
                units[field] = str(s.field_data[f"units:{name}"][0])
        s.clear_data()
        if hasattr(s, "spacing"):  # uniform grid
            s.origin = 1000 * np.array(s.origin)
            s.spacing = 1000 * np.array(s.spacing)
        else:
            s.x, s.y, s.z = 1000 * s.x, 1000 * s.y, 1000 * s.z
        for name, values in data.items():
            s[name] = values
        s.user_dict = {"name": f.stem.replace("_", " "), "units": units}
        steps.append(s)
    if not steps:
        raise ValueError(f"no grid cell in {folder} has data")
    return steps


def film_path(name=None) -> Path:
    """A free ``.mp4`` path: ``name``, or ``name_2`` ... when it exists already.

    Without a name: the date and time, in the current folder.
    """
    path = Path(name or time.strftime("flow3d_%Y%m%d_%H%M%S.mp4"))
    path = path.expanduser().resolve()
    if path.suffix.lower() != ".mp4":
        raise ValueError(f"the film must be an .mp4 file, not {path.name}")
    if not path.parent.is_dir():
        raise ValueError(f"there is no folder {path.parent}")
    free, n = path, 1
    while free.exists():
        n += 1
        free = path.with_stem(f"{path.stem}_{n}")
    return free


class Recorder:
    """Film a render window into an ``.mp4`` in real time, until :meth:`stop`.

    Each picture the window draws is kept on screen in the film for as long as
    it was in the window. Encoding is done in a thread, so that turning the
    view stays smooth. Needs ``imageio-ffmpeg`` (the ``vtk`` extra).
    """

    FPS = 25

    def __init__(self, window, path=None, width=1280):
        self.path = film_path(path)
        try:
            import imageio.v2 as imageio
            import imageio_ffmpeg  # noqa: F401
        except ImportError:
            raise ValueError(
                "a film needs: pip install imageio imageio-ffmpeg"
            ) from None
        w, h = window.GetSize()
        # the encoder wants even numbers, and the size of a film cannot change
        self.size = (width // 2 * 2, max(round(width * h / w / 2), 1) * 2)
        self.window, self.frames, self.last, self.error = window, 0, None, None
        self.writer = imageio.get_writer(
            self.path, fps=self.FPS, codec="libx264", quality=8, macro_block_size=2
        )
        self.queue = queue.Queue(maxsize=100)
        self.thread = threading.Thread(target=self._encode, daemon=True)
        self.thread.start()
        self.start = time.monotonic()
        self.observer = window.AddObserver("EndEvent", self._drawn)

    def _picture(self):
        from vtkmodules.util.numpy_support import vtk_to_numpy
        from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter

        grab = vtkWindowToImageFilter()
        grab.SetInput(self.window)
        grab.ReadFrontBufferOff()
        grab.ShouldRerenderOff()
        grab.Update()
        image = grab.GetOutput()
        w, h, _ = image.GetDimensions()
        rgb = vtk_to_numpy(image.GetPointData().GetScalars()).reshape(h, w, -1)
        return rgb[::-1, :, :3].copy()

    def _drawn(self, *_):
        self._keep_last()
        self.last = self._picture()

    def _keep_last(self):
        """Hand over the last picture for the time that has passed."""
        due = round((time.monotonic() - self.start) * self.FPS)
        if self.last is not None and due > self.frames:
            self.queue.put((self.last, due - self.frames))
            self.frames = due

    def _encode(self):
        from PIL import Image, ImageOps

        while (item := self.queue.get()) is not None:
            if self.error:
                continue  # keep emptying the queue, the window waits for it
            picture, times = item
            try:
                fitted = ImageOps.pad(
                    Image.fromarray(picture), self.size, color=BACKGROUND
                )
                for _ in range(times):
                    self.writer.append_data(np.asarray(fitted))
            except Exception as e:  # noqa: BLE001 -- reported by stop()
                self.error = e

    def stop(self) -> Path:
        """Finish the film and return its path."""
        self.window.RemoveObserver(self.observer)
        self._keep_last()
        if not self.frames and self.last is not None:
            self.queue.put((self.last, 1))
        self.queue.put(None)
        self.thread.join()
        self.writer.close()
        if self.error:
            raise RuntimeError(f"the film {self.path} failed: {self.error}")
        return self.path


class FlowViewer:
    """The window over the steps returned by :func:`load_series`.

    ``mode`` is one of ``lines``, ``arrows``, ``section`` (speed in the middle
    z plane) or ``turbulence`` (the same plane). ``window`` goes to
    ``pyvista.Plotter``; with ``off_screen=True``, call :meth:`set_mode` or
    :meth:`go` and save with ``viewer.plot.screenshot(path)``.
    """

    def __init__(self, steps: list, **window):
        import pyvista as pv

        self.steps, self.step, self.mode = steps, 0, "lines"
        self.recorder, self.film = None, None
        ok = np.array([s["ok"] > 0 for s in steps])
        inside = steps[0].points[ok.any(axis=0)]
        self.centre = inside.mean(axis=0)
        self.size = float(np.ptp(inside, axis=0).max()) or 1.0
        self.limits = {
            k: max(float(np.percentile(s[k][o], 98)) for s, o in zip(steps, ok)) or 1.0
            for k in ("speed", "turbulence")
            if k in steps[0].point_data
        }
        self.outline = self._outline(ok.mean(axis=0))
        self.plot = pv.Plotter(title="flowtracks: averaged flow", **window)
        self.plot.set_background(BACKGROUND)
        self.plot.camera_position = [
            self.centre + self.size * np.array([1.25, 0.6, 1.7]),
            self.centre,
            (0, 1, 0),
        ]

    def _outline(self, share):
        """Where particles were measured, as a smooth surface: not the real wall."""
        from scipy.ndimage import gaussian_filter

        g = self.steps[0].copy()
        field = share.reshape(g.dimensions[::-1])
        g["share"] = gaussian_filter(field, 1.3).ravel()
        surface = g.contour([0.3 * g["share"].max()], scalars="share")
        return surface.smooth_taubin(n_iter=60) if surface.n_points else None

    def _mesh(self, g):
        import pyvista as pv

        inside = np.flatnonzero(g["ok"] > 0)
        rng = np.random.default_rng(1)  # the same places in every step
        if self.mode in ("section", "turbulence"):
            plane = g.slice(normal="z", origin=self.centre)
            return plane.threshold(0.5, scalars="ok")
        if self.mode == "arrows":
            some = rng.choice(inside, min(2500, len(inside)), replace=False)
            points = pv.PolyData(g.points[some])
            points["velocity"], points["speed"] = g["velocity"][some], g["speed"][some]
            longest = 0.09 * self.size / self.limits["speed"]
            return points.glyph(orient="velocity", scale="speed", factor=longest)
        some = rng.choice(inside, min(900, len(inside)), replace=False)
        lines = g.streamlines_from_source(
            pv.PolyData(g.points[some]),
            vectors="velocity",
            integration_direction="both",
            max_length=0.75 * self.size,
            terminal_speed=0.01 * self.limits["speed"],
            initial_step_length=0.3,
        )
        return lines.tube(radius=0.003 * self.size) if lines.n_points else lines

    def show(self):
        """Draw the current step in the current mode."""
        g = self.steps[self.step]
        field = "turbulence" if self.mode == "turbulence" else "speed"
        unit = g.user_dict["units"].get(field)
        for name in ("flow", "outline"):
            self.plot.remove_actor(name, render=False)
        if self.outline is not None:
            self.plot.add_mesh(
                self.outline,
                color="#b9c6d3",
                opacity=0.14,
                name="outline",
                render=False,
            )
        if self.plot.scalar_bars:
            self.plot.remove_scalar_bar(render=False)
        mesh = self._mesh(g)
        if mesh.n_points:
            self.plot.add_mesh(
                mesh,
                scalars=field,
                cmap="inferno" if field == "turbulence" else "turbo",
                clim=(0, self.limits[field]),
                name="flow",
                render=False,
                scalar_bar_args=dict(
                    title=f"{field} ({unit})" if unit else field, color="white", fmt="%.3g"
                ),
            )
        text = f"{g.user_dict['name']}   ({self.step + 1} of {len(self.steps)})"
        if not self.recorder:  # the keys are not for the audience
            text += f"\n{HELP}"
        self.plot.add_text(text, font_size=10, color="white", name="text", render=False)
        self.plot.render()

    def go(self, step: int):
        self.step = step % len(self.steps)
        self.show()

    def set_mode(self, mode: str):
        if mode != "turbulence" or "turbulence" in self.limits:
            self.mode = mode
            self.show()

    def record(self, path=None):
        """Start filming the window into ``path`` (see :func:`film_path`)."""
        self.recorder = Recorder(self.plot.render_window, path)
        self.plot.render_window.SetWindowName("RECORDING - m stops")
        print(f"recording to {self.recorder.path}")
        self.show()

    def stop_recording(self):
        """Finish the film; returns its path, or None when nothing was filmed."""
        if not self.recorder:
            return None
        recorder, self.recorder = self.recorder, None
        path = recorder.stop()
        print(f"saved {path}")
        return path

    def _movie_key(self):
        if self.recorder:
            self.stop_recording()
            self.plot.render_window.SetWindowName(self.plot.title)
            self.show()
            return
        try:
            self.record(self.film)
        except ValueError as e:
            print(f"cannot record: {e}")

    def open(self, record=None):
        """Open the window with its slider and keys; returns when closed.

        The key ``m`` starts and stops a film; ``record`` is its name.
        """
        film_path(record)  # a wrong name is said now, not at the first ``m``
        self.film = record
        p = self.plot
        slider = None
        if len(self.steps) > 1:
            slider = p.add_slider_widget(
                lambda v: self.go(round(v) - 1),
                (1, len(self.steps)),
                value=1,
                title="step",
                fmt="%.0f",
                color="white",
                pointa=(0.70, 0.90),
                pointb=(0.96, 0.90),
                interaction_event="end",
            )

        def move(by):
            self.go(self.step + by)
            if slider:
                slider.GetRepresentation().SetValue(self.step + 1)
                p.render()

        for key, mode in KEYS.items():
            p.add_key_event(key, lambda mode=mode: self.set_mode(mode))
        p.add_key_event("n", lambda: move(1))
        p.add_key_event("b", lambda: move(-1))
        p.add_key_event("m", self._movie_key)
        self.show()
        try:
            p.show()
        finally:
            self.stop_recording()


def view(folder, record=None):
    """Show the series in ``folder``; ``record`` names the film that ``m`` makes."""
    steps = load_series(folder)
    print(f"{len(steps)} steps with data. Keys: {HELP}")
    FlowViewer(steps, window_size=(1300, 950)).open(record)


def main(argv=None):
    """CLI entry (``postptv-flow3d``)."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="postptv-flow3d",
        description="Show an averaged flow field in a 3D window. Keys: " + HELP,
    )
    parser.add_argument("folder", help="Folder with the .vti or .vtr series.")
    parser.add_argument(
        "--record", metavar="FILE.mp4", help="Name of the film that the key m starts and stops."
    )
    args = parser.parse_args(argv)
    try:
        view(args.folder, record=args.record)
    except ValueError as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
