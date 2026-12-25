"""flow3d: reading a series written by writers.write_eulerian_series, and every view."""

import numpy as np
import pytest
import xarray as xr

pv = pytest.importorskip("pyvista")

from flowtracks import flow3d  # noqa: E402
from flowtracks.writers import write_eulerian_series  # noqa: E402


def write(folder, keep_nan=True, stretch=False, tke="TKE"):
    """A swirl in a cylinder; the middle one of three phases is empty."""
    x, y, z = (0.002 * (np.arange(n) - (n - 1) / 2) for n in (14, 16, 10))
    if stretch:
        z = z * (1 + 20 * abs(z))
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    inside = (np.hypot(X, Y) < 0.011) & (abs(Z) < 0.006)
    keep = np.stack([inside, np.zeros_like(inside), inside])
    dims = ("phase", "x", "y", "z")

    def var(a, units):
        return (dims, np.where(keep, a, np.nan), {"units": units})

    ds = xr.Dataset(
        {
            "u_ins_mean": var(-50 * Y, "m s-1"),
            "v_ins_mean": var(50 * X, "m s-1"),
            "w_ins_mean": var(0.01 + 0 * X, "m s-1"),
            tke: var(np.hypot(X, Y), "J m-3"),
        },
        coords={"phase": range(3), "x": x, "y": y, "z": z},
    )
    write_eulerian_series(ds, folder, keep_nan=keep_nan)
    return int(inside.sum())


@pytest.mark.parametrize("keep_nan", [True, False])
@pytest.mark.parametrize("stretch", [True, False])
def test_load_leaves_out_empty_steps_and_cells(tmp_path, keep_nan, stretch):
    n = write(tmp_path, keep_nan, stretch)
    assert any(tmp_path.glob("*.vtr" if stretch else "*.vti"))
    steps = flow3d.load_series(tmp_path)
    assert [s.user_dict["name"] for s in steps] == ["phase 0000", "phase 0002"]
    assert steps[0]["ok"].sum() == n
    assert np.ptp(steps[0].points[:, 0]) == pytest.approx(26)  # mm
    has = steps[0]["ok"] > 0  # the swirl is where, and turns as, it was written
    px, py, _ = steps[0].points[has].T
    np.testing.assert_allclose(steps[0]["velocity"][has, 0], -0.05 * py, atol=1e-6)
    np.testing.assert_allclose(steps[0]["velocity"][has, 1], 0.05 * px, atol=1e-6)
    assert steps[0].user_dict["units"] == {"speed": "m s-1", "turbulence": "J m-3"}


def test_nothing_to_show_is_said(tmp_path, capsys):
    with pytest.raises(ValueError, match="no .vti"):
        flow3d.load_series(tmp_path)
    with pytest.raises(SystemExit):
        flow3d.main([str(tmp_path)])
    assert "no .vti" in capsys.readouterr().err


@pytest.mark.parametrize("stretch", [True, False])
@pytest.mark.parametrize("tke", ["TKE", "TKE_pooled"])
def test_every_view_is_drawn(tmp_path, monkeypatch, stretch, tke):
    write(tmp_path, stretch=stretch, tke=tke)
    viewer = flow3d.FlowViewer(flow3d.load_series(tmp_path), off_screen=True)
    monkeypatch.setattr(viewer.plot, "render", lambda *a, **k: None)
    for mode in flow3d.KEYS.values():
        viewer.set_mode(mode)
        assert {"flow", "outline", "text"} <= set(viewer.plot.actors), mode
        assert len(viewer.plot.scalar_bars) == 1
    viewer.go(3)  # past the end: back to a step that exists
    assert viewer.step == 1
    viewer.plot.close()


class Window:
    """A render window that only says when it has drawn."""

    def GetSize(self):
        return 301, 200

    def AddObserver(self, event, call):
        self.drawn = call
        return 1

    def RemoveObserver(self, number):
        self.drawn = None


def test_a_film_keeps_each_picture_for_its_time(tmp_path, monkeypatch):
    pytest.importorskip("imageio_ffmpeg")
    import imageio.v2 as imageio

    now = [0.0]
    monkeypatch.setattr(flow3d.time, "monotonic", lambda: now[0])
    window = Window()
    film = flow3d.Recorder(window, tmp_path / "a.mp4", width=320)
    for shade, seconds in ((0, 1.0), (250, 2.0)):
        # the second one after the user made the window taller
        picture = np.full((200 + shade, 301, 3), shade, np.uint8)
        monkeypatch.setattr(film, "_picture", lambda p=picture: p)
        window.drawn()
        now[0] += seconds
    assert film.stop() == tmp_path / "a.mp4"
    frames = [f for f in imageio.get_reader(tmp_path / "a.mp4")]
    assert len(frames) == 3 * film.FPS
    middle = [f[f.shape[0] // 2, f.shape[1] // 2].mean() for f in frames]
    assert max(middle[:25]) < 20 and min(middle[25:]) > 230


def test_a_film_never_replaces_a_file(tmp_path):
    first = tmp_path.resolve() / "a.mp4"
    assert flow3d.film_path(first) == first
    first.write_text("mine")
    assert flow3d.film_path(first).name == "a_2.mp4"
    with pytest.raises(ValueError, match="must be an .mp4"):
        flow3d.film_path(tmp_path / "a.avi")
    with pytest.raises(ValueError, match="no folder"):
        flow3d.film_path(tmp_path / "none" / "a.mp4")


def test_only_the_key_m_starts_and_stops_a_film(tmp_path, monkeypatch):
    class Film:
        def __init__(self, window, path):
            self.path = path
            films.append("start")

        def stop(self):
            films.append("stop")
            return self.path

    films = []
    write(tmp_path)
    viewer = flow3d.FlowViewer(flow3d.load_series(tmp_path), off_screen=True)
    monkeypatch.setattr(flow3d, "Recorder", Film)
    monkeypatch.setattr(viewer.plot, "add_slider_widget", lambda *a, **k: None)
    monkeypatch.setattr(viewer.plot, "render", lambda *a, **k: None)
    keys = {}
    monkeypatch.setattr(viewer.plot, "add_key_event", keys.__setitem__)

    def user():
        assert films == []  # opening the window films nothing
        keys["m"]()
        assert films == ["start"]
        keys["m"]()
        assert films == ["start", "stop"]
        keys["m"]()  # and closes the window while filming

    monkeypatch.setattr(viewer.plot, "show", user)
    viewer.open(record=tmp_path / "a.mp4")
    assert films == ["start", "stop"] * 2
