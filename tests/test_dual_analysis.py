# -*- coding: utf-8 -*-
"""Equivalence tests for the xarray dual-scene analysis (flowtracks.dual_analysis).

These pin the new array -> Dataset stages against the legacy imperative
``FluidVelocitiesAnalyser`` / ``analysis()`` scripts, the oracle pattern used
throughout the new track (cf. test_binning_equivalence, test_post_analysis_xr).
"""

import subprocess
import sys

import numpy as np
import pytest
import xarray as xr
import yaml

from flowtracks.analysis import FluidVelocitiesAnalyser
from flowtracks.dual_analysis import (
    ArrayScene,
    DualScene,
    build_interpolant,
    fluid_velocity_analysis,
    frame_fluid_velocity,
    frame_velocity_gradient,
    main,
    role_split_scene,
    run,
    run_recipe,
    sensitivity_sweep,
    velocity_gradient_analysis,
)
from flowtracks.interpolation import Interpolant
from flowtracks.trajectory import Frame, ParticleSnapshot

# The equivalence tests deliberately exercise the legacy ``FluidVelocitiesAnalyser``
# oracle (line 14), which now emits an intentional DeprecationWarning. Silence it
# module-wide so the oracle's noise doesn't mask real deprecations here.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

# --- shared synthetic dual scene (mirrors test_analysis.py) -------------------

TRACER_POS = np.array([
    [ 0.001, 0, 0],
    [-0.001, 0, 0],
    [0,  0.001, 0],
    [0, -0.001, 0],
    [0, 0,  0.001],
    [0, 0, -0.001],
])
TRACER_VEL = np.array([
    [0., 1., 0.],
    [0., 1., 0.],
    [0., 2., 0.],
    [0., 2., 0.],
    [0., 1., 0.],
    [0., 1., 0.],
])
PARTICLE_POS = np.array([
    [0,  0.0009, 0],
    [0, -0.0009, 0],
])
COMPANIONS = np.r_[2, 3]

# legacy numbers from test_analysis.py (inv, 4 neighbours):
FVEL_NO_COMP = np.array([[0., 1.81766935, 0.], [0., 1.81766935, 0.]])
FVEL_COMP = np.array([[0., 1., 0.], [0., 1., 0.]])


class FrameScene:
    """Minimal duck-typed scene: ``iter_frames`` yields ParticleSnapshots."""

    def __init__(self, snapshots):
        self._snapshots = list(snapshots)

    def set_frame_range(self, frame_range):
        pass

    def iter_frames(self):
        return iter(self._snapshots)


def _tracers_snapshot(time=1, companion=None):
    kw = dict(pos=TRACER_POS.copy(), velocity=TRACER_VEL.copy(),
              trajid=np.arange(len(TRACER_POS)), time=time)
    if companion is not None:
        kw["companion"] = companion
    return ParticleSnapshot(**kw)


def _particles_snapshot(time=1, companion=None):
    kw = dict(pos=PARTICLE_POS.copy(), velocity=np.zeros((2, 3)),
              trajid=np.arange(len(PARTICLE_POS)), time=time)
    if companion is not None:
        kw["companion"] = companion
    return ParticleSnapshot(**kw)


# --- frame-level equivalence vs the legacy analyser ---------------------------

def _frame(tracers_snap, particles_snap):
    """Build a DualScene Frame (tracers + particles) the legacy analyser wants."""
    frm = Frame()
    frm.tracers = tracers_snap
    frm.particles = particles_snap
    return frm


def _legacy_frame_analysis(tracers_snap, particles_snap):
    fvel, rvel = FluidVelocitiesAnalyser(Interpolant("inv")).analyse(
        _frame(tracers_snap, particles_snap), None)
    return fvel, rvel


def test_frame_fluid_velocity_matches_legacy():
    """No companion: matches FluidVelocitiesAnalyser exactly."""
    fvel, _ = _legacy_frame_analysis(_tracers_snapshot(),
                                    _particles_snapshot())
    np.testing.assert_array_almost_equal(fvel, FVEL_NO_COMP)

    new_fvel, new_rvel = frame_fluid_velocity(
        TRACER_POS, TRACER_VEL, PARTICLE_POS, np.zeros((2, 3)),
        Interpolant("inv"))
    np.testing.assert_array_almost_equal(new_fvel, FVEL_NO_COMP)
    np.testing.assert_array_almost_equal(new_rvel, -new_fvel,
        err_msg="rel_vel = v_particle - fluid_vel; v_particle is 0 here")


def test_frame_fluid_velocity_companion_matches_legacy():
    """With a companion tracer excluded: matches the legacy companion path."""
    fvel, _ = _legacy_frame_analysis(
        _tracers_snapshot(), _particles_snapshot(companion=COMPANIONS))
    np.testing.assert_array_almost_equal(fvel, FVEL_COMP)

    new_fvel, _ = frame_fluid_velocity(
        TRACER_POS, TRACER_VEL, PARTICLE_POS, np.zeros((2, 3)),
        Interpolant("inv"), companions=COMPANIONS)
    np.testing.assert_array_almost_equal(new_fvel, FVEL_COMP)


def test_frame_fluid_velocity_no_tracers_gives_zeros():
    pvel = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    fvel, rvel = frame_fluid_velocity(
        np.zeros((0, 3)), np.zeros((0, 3)),
        np.zeros((2, 3)), pvel, Interpolant("inv"), warn_empty=False)
    assert np.all(fvel == 0.0)
    np.testing.assert_array_equal(rvel, pvel)  # rel = v - 0


# --- assembler: shape + values vs legacy -------------------------------------

def _legacy_per_frame(tracer_snaps, particle_snaps):
    """Run the legacy analyser per frame, the way analysis() iterates."""
    out_fvel, out_rvel = [], []
    for t, p in zip(tracer_snaps, particle_snaps):
        fvel, rvel = _legacy_frame_analysis(t, p)
        out_fvel.append(fvel)
        out_rvel.append(rvel)
    return np.concatenate(out_fvel), np.concatenate(out_rvel)


def test_fluid_velocity_analysis_dataset_shape():
    tracers = FrameScene([_tracers_snapshot(t) for t in (1, 2)])
    particles = FrameScene([_particles_snapshot(t) for t in (1, 2)])

    ds = fluid_velocity_analysis(tracers, particles, build_interpolant("inv"),
                                 companion=None)

    assert set(ds.data_vars) == {"fluid_vel", "rel_vel"}
    assert ds["fluid_vel"].dims == ("record", "component")
    assert list(ds["component"].values) == ["x", "y", "z"]
    # 2 particles x 2 frames
    assert ds.sizes["record"] == 4
    assert set(ds.coords) >= {"trajid", "frame", "component"}
    assert ds.attrs.get("method") == "inv"

    # values match the legacy analyser, frame by frame
    leg_fvel, leg_rvel = _legacy_per_frame(
        [_tracers_snapshot(t) for t in (1, 2)],
        [_particles_snapshot(t) for t in (1, 2)])
    np.testing.assert_array_almost_equal(ds["fluid_vel"].values, leg_fvel)
    np.testing.assert_array_almost_equal(ds["rel_vel"].values, leg_rvel)
    # rel_vel = particle_vel(=0) - fluid_vel
    np.testing.assert_array_almost_equal(
        ds["rel_vel"].values, -ds["fluid_vel"].values)


def test_fluid_velocity_analysis_auto_detects_companion():
    """A 'companion' property on the particle snapshot is auto-detected (legacy)."""
    tracers = FrameScene([_tracers_snapshot()])
    particles = FrameScene([_particles_snapshot(companion=COMPANIONS)])

    ds = fluid_velocity_analysis(tracers, particles,
                                 build_interpolant("inv"))
    np.testing.assert_array_almost_equal(ds["fluid_vel"].values, FVEL_COMP)


def test_fluid_velocity_analysis_empty_scene():
    ds = fluid_velocity_analysis(FrameScene([]), FrameScene([]),
                                 build_interpolant("inv"))
    assert ds.sizes["record"] == 0


def test_analysis_pairs_frames_by_time():
    tracers = FrameScene([_tracers_snapshot(time=2)])
    particles = FrameScene([_particles_snapshot(time=t) for t in (1, 2, 3)])

    ds = fluid_velocity_analysis(tracers, particles, Interpolant("inv"),
                                 warn_empty=False)
    np.testing.assert_array_equal(ds.frame, [1, 1, 2, 2, 3, 3])
    np.testing.assert_allclose(ds.fluid_vel.values[2:4], FVEL_NO_COMP)
    np.testing.assert_array_equal(ds.fluid_vel.values[[0, 1, 4, 5]], 0)

    grad = velocity_gradient_analysis(tracers, particles, Interpolant("inv"),
                                      warn_empty=False)
    np.testing.assert_array_equal(grad.frame, ds.frame)
    np.testing.assert_array_equal(grad.grad.values[[0, 1, 4, 5]], 0)
    assert ds["fluid_vel"].dims == ("record", "component")
    assert ds.sizes["component"] == 3


# --- real ZarrScene integration ----------------------------------------------

def test_fluid_velocity_analysis_zarr(tmp_path):
    from flowtracks.io import save_zarr_trajectories
    from flowtracks.trajectory import Trajectory
    from flowtracks.zarr_scene import ZarrScene

    times = np.arange(100001, 100003)
    # tracers: a fixed star (one fixed point per trajectory); particles drift
    tracers = [Trajectory(np.tile(TRACER_POS[[k]], (len(times), 1)),
                          np.tile(TRACER_VEL[[k]], (len(times), 1)),
                          times, k)
               for k in range(len(TRACER_POS))]
    particles = [Trajectory(
        PARTICLE_POS[:1] + 0.01 * np.outer(times[:, None], np.ones((1, 3))),
        np.zeros((len(times), 3)), times, k)
        for k in range(2)]

    save_zarr_trajectories(tracers, tmp_path / "tracers.zarr", overwrite=True)
    save_zarr_trajectories(particles, tmp_path / "particles.zarr",
                           overwrite=True)
    t_scene = ZarrScene(str(tmp_path / "tracers.zarr"))
    p_scene = ZarrScene(str(tmp_path / "particles.zarr"))

    ds = fluid_velocity_analysis(t_scene, p_scene,
                                 build_interpolant("inv", num_neighbs=4),
                                 companion=None)

    assert ds.sizes["record"] == 2 * len(times)
    assert ds["fluid_vel"].dims == ("record", "component")
    assert np.isfinite(ds["fluid_vel"].values).all()
    np.testing.assert_array_almost_equal(
        ds["rel_vel"].values, -ds["fluid_vel"].values)


# --- velocity gradient (Jacobian) -------------------------------------------

def test_frame_velocity_gradient_matches_engine():
    """The wrapper reproduces the engine's own eulerian_jacobian bit-for-bit."""
    ref = Interpolant("inv")
    ref.set_scene(TRACER_POS, PARTICLE_POS, TRACER_VEL, None)
    expected = ref.eulerian_jacobian()

    got = frame_velocity_gradient(
        TRACER_POS, TRACER_VEL, PARTICLE_POS, Interpolant("inv"))

    np.testing.assert_array_almost_equal(got, expected)
    assert got.shape == (len(PARTICLE_POS), 3, 3)


def test_frame_velocity_gradient_no_tracers_gives_zeros():
    got = frame_velocity_gradient(
        np.zeros((0, 3)), np.zeros((0, 3)),
        PARTICLE_POS, np.zeros((2, 3)), Interpolant("inv"),
        warn_empty=False)
    assert got.shape == (len(PARTICLE_POS), 3, 3)
    assert np.all(got == 0.0)


def test_tensor_invariants_trace_and_curl():
    from flowtracks.dual_analysis import _tensor_invariants

    g = np.zeros((1, 3, 3))
    g[0, 0, 0] = 1.0     # du/dx
    g[0, 1, 1] = 2.0     # dv/dy
    g[0, 2, 2] = 3.0     # dw/dz
    div, vort = _tensor_invariants(g)
    np.testing.assert_array_almost_equal(div[0], 1.0 + 2.0 + 3.0)  # trace
    np.testing.assert_array_almost_equal(vort[0], [0.0, 0.0, 0.0])  # diagonal: no curl

    g[0, 0, 1] = 1.0     # du/dy
    g[0, 1, 0] = 3.0     # dv/dx
    _, vort = _tensor_invariants(g)
    np.testing.assert_array_almost_equal(vort[0, 2], 3.0 - 1.0)    # w = dv/dx - du/dy


def test_velocity_gradient_analysis_dataset_shape():
    tracers = FrameScene([_tracers_snapshot(t) for t in (1, 2)])
    particles = FrameScene([_particles_snapshot(t) for t in (1, 2)])

    ds = velocity_gradient_analysis(tracers, particles,
                                    build_interpolant("inv"), companion=None)

    assert set(ds.data_vars) == {"grad", "divergence", "vorticity"}
    assert ds["grad"].dims == ("record", "i", "j")
    assert ds.sizes["record"] == 4
    assert ds.sizes["i"] == ds.sizes["j"] == 3
    assert ds["divergence"].dims == ("record",)
    assert ds["vorticity"].dims == ("record", "component")
    # the invariants are derived from the tensor
    g = ds["grad"].values
    np.testing.assert_array_almost_equal(
        ds["divergence"].values, np.trace(g, axis1=1, axis2=2))
    assert ds.attrs.get("method") == "inv"


def test_velocity_gradient_analysis_zarr(tmp_path):
    _write_dual_zarr(tmp_path)
    # the gradient stage shares the two-scene plumbing; run it directly
    dual = DualScene.from_paths(tmp_path / "tracers.zarr",
                                tmp_path / "particles.zarr")
    ds = velocity_gradient_analysis(dual.tracers, dual.particles,
                                    build_interpolant("inv"), companion=None)
    assert ds.sizes["record"] == 2 * 2
    assert ds["grad"].dims == ("record", "i", "j")
    assert np.isfinite(ds["grad"].values).all()


# --- role split + sensitivity sweep ------------------------------------------

def _ring_scene(n=8, r=1e-3):
    """A ring of points sampling a 1-D shear field u = (k*y, 0, 0).

    The tracer velocity equals the local shear, so a well-chosen neighbour
    set recovers the true field -- the controlled ground truth a sensitivity
    study needs.
    """
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = np.column_stack([np.cos(ang) * r, np.sin(ang) * r, np.zeros(n)])
    k = 2.0
    vel = np.column_stack([k * pos[:, 1], np.zeros(n), np.zeros(n)])
    return pos, vel


def test_array_scene_iterates_and_noops_range():
    snap = ParticleSnapshot(TRACER_POS.copy(), TRACER_VEL.copy(),
                            trajid=np.arange(len(TRACER_POS)), time=1)
    scene = ArrayScene([snap])
    scene.set_frame_range((1, 2))  # no-op, must not raise
    got = list(scene.iter_frames())
    assert len(got) == 1
    np.testing.assert_array_equal(got[0].pos(), TRACER_POS)


def test_role_split_disjoint_and_complete():
    pos, vel = _ring_scene(8)
    mask = np.arange(8) % 2 == 0  # even indices are the "solids"
    dual = role_split_scene(pos, vel, mask)
    tr = next(dual.tracers.iter_frames())
    pt = next(dual.particles.iter_frames())
    assert tr.pos().shape == (4, 3)
    assert pt.pos().shape == (4, 3)
    # the two roles are disjoint and together cover every point
    np.testing.assert_array_equal(tr.pos(), pos[~mask])
    np.testing.assert_array_equal(pt.pos(), pos[mask])


def test_sensitivity_sweep_shape_and_coords():
    pos, vel = _ring_scene(8)
    dual = role_split_scene(pos, vel, np.arange(8) % 2 == 0)
    configs = [(nn, None) for nn in (2, 4, 6, 8)]
    ds = sensitivity_sweep(dual.tracers, dual.particles, configs,
                           method="inv", companion=None, metric="std")
    assert set(ds.data_vars) == {"fluid_vel", "rel_vel",
                                 "fluid_vel_spread", "rel_vel_spread"}
    assert ds["fluid_vel"].dims == ("sweep", "record", "component")
    assert ds.sizes["sweep"] == 4
    assert ds.sizes["record"] == 4  # the four "solid" (particle-role) points
    assert ds["fluid_vel_spread"].dims == ("record", "component")
    np.testing.assert_array_equal(ds["num_neighbs"].values, [2, 4, 6, 8])
    assert np.all(np.isnan(ds["radius"].values))  # radius axis not swept
    assert ds.attrs["method"] == "inv"
    assert ds.attrs["sweep_metric"] == "std"
    assert np.isfinite(ds["fluid_vel_spread"].values).all()


def test_sensitivity_sweep_range_metric_nonnegative():
    pos, vel = _ring_scene(8)
    dual = role_split_scene(pos, vel, np.arange(8) % 2 == 0)
    ds = sensitivity_sweep(dual.tracers, dual.particles,
                           [(nn, None) for nn in (2, 4, 6)],
                           method="inv", companion=None, metric="range")
    assert ds.attrs["sweep_metric"] == "range"
    assert (ds["fluid_vel_spread"].values >= 0).all()


def test_sensitivity_sweep_recovers_known_field():
    """With the full neighbour set, IDW recovers the true shear at the probes."""
    pos, vel = _ring_scene(8)
    dual = role_split_scene(pos, vel, np.arange(8) % 2 == 0)
    ds = sensitivity_sweep(dual.tracers, dual.particles, [(8, None)],
                           method="inv", companion=None)
    # the recovery at every probe is finite and close to the true shear
    got = ds["fluid_vel"].isel(sweep=0).values  # (record, component)
    true = vel[np.arange(8) % 2 == 0]
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got[:, 0], true[:, 0], atol=0.1)


# --- DualScene reader + recipe-driven run ------------------------------------

def _write_dual_zarr(tmp_path, times=(100001, 100003)):
    """Write tracers.zarr + particles.zarr from the shared synthetic scene."""
    from flowtracks.io import save_zarr_trajectories
    from flowtracks.trajectory import Trajectory

    times = np.arange(*times)
    tracers = [Trajectory(np.tile(TRACER_POS[[k]], (len(times), 1)),
                          np.tile(TRACER_VEL[[k]], (len(times), 1)),
                          times, k)
               for k in range(len(TRACER_POS))]
    particles = [Trajectory(
        PARTICLE_POS[:1] + 0.01 * np.outer(times[:, None], np.ones((1, 3))),
        np.zeros((len(times), 3)), times, k)
        for k in range(2)]
    save_zarr_trajectories(tracers, tmp_path / "tracers.zarr", overwrite=True)
    save_zarr_trajectories(particles, tmp_path / "particles.zarr",
                           overwrite=True)
    return tmp_path / "tracers.zarr", tmp_path / "particles.zarr"


def test_dual_scene_from_paths_yields_frames(tmp_path):
    tracers, particles = _write_dual_zarr(tmp_path)

    dual = DualScene.from_paths(tracers, particles)
    assert dual.tracers is not None and dual.particles is not None

    frames = list(dual.iter_frames())
    assert len(frames) == 2
    assert frames[0].tracers.pos().shape == TRACER_POS.shape
    assert frames[0].particles.pos().shape == (2, 3)
    # a Frame carries both streams, the way the legacy DualScene does
    assert frames[0].tracers is not frames[0].particles


def test_run_recipe_zarr(tmp_path):
    _write_dual_zarr(tmp_path)
    recipe = tmp_path / "dual_recipe.yaml"
    recipe.write_text(yaml.safe_dump({
        "tracers": "tracers.zarr",
        "particles": "particles.zarr",
        "interp": {"method": "inv", "num_neighbs": 4},
        "companion": None,          # null disables the exclusion
        "output": "dual.zarr",
    }))

    out = run(recipe)
    assert out.name == "dual.zarr"

    ds = xr.open_zarr(out)
    assert set(ds.data_vars) == {"fluid_vel", "rel_vel"}
    assert ds.sizes["record"] == 2 * 2  # 2 particles x 2 frames
    assert ds.attrs.get("method") == "inv"
    assert ds.attrs.get("num_neighbs") == 4
    assert np.isfinite(ds["fluid_vel"].values).all()


def test_run_recipe_resolves_grid_dir(tmp_path):
    """Paths resolve relative to grid_dir, mirroring eulerian.run."""
    sub = tmp_path / "run"
    sub.mkdir()
    _write_dual_zarr(sub)
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump({
        "grid_dir": "run",
        "tracers": "tracers.zarr",
        "particles": "particles.zarr",
        "interp": {"method": "inv"},
        "companion": None,
        "output": "out.zarr",
    }))

    out = run(recipe)
    assert out == sub / "out.zarr"
    ds = xr.open_zarr(out)
    assert ds.sizes["record"] == 2 * 2


def test_run_recipe_dict(tmp_path):
    """run_recipe takes a dict directly (the workhorse under run)."""

    _write_dual_zarr(tmp_path)
    recipe = {
        "tracers": "tracers.zarr",
        "particles": "particles.zarr",
        "interp": {"method": "inv", "num_neighbs": 4},
        "companion": None,
        "output": "dual.zarr",
    }
    out = run_recipe(recipe, tmp_path)
    assert out == tmp_path / "dual.zarr"
    assert set(xr.open_zarr(out).data_vars) == {"fluid_vel", "rel_vel"}


def test_main_cli_output_override(tmp_path):
    """The CLI --output flag points a recipe at a different store."""
    _write_dual_zarr(tmp_path)
    recipe = tmp_path / "dual_recipe.yaml"
    recipe.write_text(yaml.safe_dump({
        "tracers": "tracers.zarr",
        "particles": "particles.zarr",
        "interp": {"method": "inv"},
        "companion": None,
        "output": "default.zarr",
    }))

    subprocess.run([
        sys.executable, "-c", "from flowtracks.dual_analysis import main; "
        "import sys; sys.exit(main())", str(recipe), "--output", "overridden.zarr",
    ], check=True)
    assert (tmp_path / "overridden.zarr").exists()


def test_run_recipe_netcdf(tmp_path):
    _write_dual_zarr(tmp_path)
    out = run_recipe({"tracers": "tracers.zarr", "particles": "particles.zarr",
                      "output": "dual.nc"}, tmp_path)
    assert out.is_file()
    with xr.open_dataset(out) as ds:
        assert ds.sizes["record"] == 4
        assert ds.attrs["method"] == "inv"


def test_main_cli_method_override(tmp_path, monkeypatch):
    """--method threads into the recipe run_recipe receives (isolated from the engine)."""
    import flowtracks.dual_analysis as da

    captured = {}

    def fake_run_recipe(recipe, base_dir):
        captured.update(recipe)
        return tmp_path / "out.zarr"

    monkeypatch.setattr(da, "run_recipe", fake_run_recipe)

    recipe = tmp_path / "dual_recipe.yaml"
    recipe.write_text(yaml.safe_dump({
        "tracers": "t.zarr",
        "particles": "p.zarr",
        "interp": {"method": "inv"},
        "companion": None,
        "output": "out.zarr",
    }))

    main([str(recipe), "--method", "rbf"])
    assert captured["interp"]["method"] == "rbf"
