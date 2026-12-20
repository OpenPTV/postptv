# SPDX-License-Identifier: BSD-3-Clause
# SPDX-FileCopyrightText: Alex Liberzon
"""Dual-scene fluid-velocity analysis as pure array -> Dataset stages.

xarray re-expression of the legacy :func:`flowtracks.analysis.analysis` /
:class:`flowtracks.analysis.FluidVelocitiesAnalyser` imperative scripts: the
domain math is one interpolation per frame (the undisturbed fluid velocity a
particle *sees*, interpolated from nearby tracers, and the particle's relative
velocity through that fluid); everything else is the data contract.

Two deliberate deltas from the legacy ``analysis()``:

* It iterates every frame the particle is present (``iter_frames``) rather than
  only the frames whose trajectory *continues* (``iter_segments``). Fluid
  velocity at a particle's position is well-defined at its last frame too, so
  the new default is strictly more complete; the legacy behaviour is recoverable
  by filtering the output.
* A ``companion`` property on the particle snapshot is auto-detected (as the
  legacy did); pass ``companion=None`` to disable the exclusion.

The interpolation engine is injected (a :class:`flowtracks.interpolation`
``Interpolant`` or any object exposing ``set_scene``/``interpolate``), so this
module is license-neutral (BSD-3): the GPL core is an optional dependency, not a
module-level import.
"""

import warnings
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

COMPONENTS = ("x", "y", "z")


def _companion_indices(trids, companions):
    """Map each particle's companion *trajectory id* to a tracer row index.

    Pure-numpy port of :func:`flowtracks.analysis.companion_indices` (kept
    local so this module does not import the GPL core). Returns -1 where a
    companion id is not present among the tracers.
    """
    comp = np.full_like(np.asarray(companions), -1)
    if len(trids) == 0 or len(companions) == 0:
        return comp

    sort_ix = np.argsort(trids)
    sorted_trids = trids[sort_ix]

    locs = np.searchsorted(sorted_trids, companions)
    valid = locs < len(sorted_trids)
    matched = valid.copy()
    if matched.any():
        matched[valid] = sorted_trids[locs[valid]] == companions[valid]

    comp[matched] = sort_ix[locs[matched]]
    return comp


def frame_fluid_velocity(tracer_pos, tracer_vel, particle_pos, particle_vel,
                         interp, companions=None, warn_empty=True):
    """Interpolate the undisturbed fluid velocity at each particle, one frame.

    Bit-for-bit re-expression of
    :meth:`flowtracks.analysis.FluidVelocitiesAnalyser.analyse` on bare arrays.

    ``interp`` is the engine (an ``Interpolant`` or anything with
    ``set_scene(tracer_pos, interp_points, data, companionship)`` +
    ``interpolate()``). ``companions`` are already-resolved tracer *row
    indices* to exclude (a companion tracer for a particle, e.g. one that the
    particle started from); ``None`` excludes nothing.

    Returns
    -------
    fluid_vel - (p, 3) interpolated undisturbed fluid velocity at each particle.
    rel_vel   - (p, 3) ``particle_vel - fluid_vel`` (the slip of the particle
        through the local fluid).

    A frame with no tracers yields ``fluid_vel`` = 0 (matching the legacy
    ``Interpolant`` contract, which warns); ``rel_vel`` then equals the
    particle's own velocity.
    """
    tracer_pos = np.asarray(tracer_pos, dtype=float)
    particle_pos = np.asarray(particle_pos, dtype=float)
    particle_vel = np.asarray(particle_vel, dtype=float)

    if tracer_pos.shape[0] == 0:
        if warn_empty:
            warnings.warn(
                "No tracers in frame; fluid velocity returned as zeros.")
        fluid_vel = np.zeros_like(particle_pos)
        return fluid_vel, particle_vel - fluid_vel

    comp = np.asarray(companions) if companions is not None else None
    interp.set_scene(tracer_pos, particle_pos, tracer_vel, comp)
    fluid_vel = np.asarray(interp.interpolate(), dtype=float)
    rel_vel = particle_vel - fluid_vel
    return fluid_vel, rel_vel


def _resolve_companion(tracer_frame, particle_frame, companion):
    """Resolve a per-frame companion tracer-index array, or None.

    ``companion`` is the name of a particle-snapshot property holding each
    particle's companion *trajectory id*; it is mapped to a tracer row index via
    :func:`_companion_indices`. Returns None when disabled or absent.
    """
    if companion is None or particle_frame is None:
        return None
    has_prop = getattr(particle_frame, "has_property", None)
    if has_prop is None or not has_prop(companion):
        return None
    companion_ids = getattr(particle_frame, companion)()
    if len(companion_ids) == 0:
        return None
    return _companion_indices(np.asarray(tracer_frame.trajid()), companion_ids)


def _engine_attrs(interp):
    """Pull provenance attrs off an interpolation engine (best effort).

    Records the method and search parameters (num_neighbs, radius) when the
    engine exposes them, so the result Dataset is self-describing.
    """
    out = {}
    for prop, key in (("_method", "method"),
                      ("num_neighbs", "num_neighbs"),
                      ("radius", "radius")):
        getter = getattr(interp, prop, None)
        value = getter() if callable(getter) else getter
        if isinstance(value, (int, float, str)):
            out[key] = value
    return out


def _paired_frames(tracers, particles):
    """Pair ordered snapshots by frame number, keeping every particle frame."""
    tracer_frames = iter(tracers.iter_frames())
    tracer = next(tracer_frames, None)
    for particle in particles.iter_frames():
        time = particle.time()
        while tracer is not None and tracer.time() < time:
            tracer = next(tracer_frames, None)
        if tracer is not None and tracer.time() == time:
            yield tracer, particle
        else:
            from flowtracks.trajectory import ParticleSnapshot

            yield ParticleSnapshot(np.empty((0, 3)), np.empty((0, 3)), time,
                                   np.empty(0, dtype=np.int64)), particle


class DualScene:
    """New-track reader for a coordinated tracers/particles dual scene.

    BSD-3 counterpart to :class:`flowtracks.scene.DualScene`: instead of two
    HDF5 files plus an INI config, it wraps two already-open scenes (a
    :class:`flowtracks.zarr_scene.ZarrScene`, a :class:`flowtracks.scene.Scene`,
    or anything exposing ``iter_frames``). ``Frame`` and ``open_scene`` are
    imported lazily so this module stays importable without the GPL core.
    """
    def __init__(self, tracers, particles, frame_range=None):
        self._tracers = tracers
        self._particles = particles
        self._rng = frame_range
        if frame_range is not None:
            self.set_frame_range(frame_range)

    @classmethod
    def from_paths(cls, tracers, particles, frame_range=None):
        """Open two stores (Zarr or HDF5, via ``open_scene``) as a dual scene."""
        from flowtracks.scene import open_scene

        return cls(open_scene(tracers), open_scene(particles), frame_range)

    @property
    def tracers(self):
        return self._tracers

    @property
    def particles(self):
        return self._particles

    def set_frame_range(self, frame_range):
        """Apply a ``(first, last)`` frame range to both scenes if supported."""
        self._rng = frame_range
        for scene in (self._tracers, self._particles):
            if hasattr(scene, "set_frame_range"):
                scene.set_frame_range(frame_range)

    def frame_range(self):
        return self._rng

    def iter_frames(self):
        """Yield one ``Frame`` (``.tracers`` + ``.particles``) per frame.

        Frames are paired by frame number. Missing tracer frames are empty.
        """
        from flowtracks.trajectory import Frame

        for tr, pt in _paired_frames(self._tracers, self._particles):
            frame = Frame()
            frame.tracers = tr
            frame.particles = pt
            yield frame


class ArrayScene:
    """Minimal in-memory scene reader for synthetic / one-shot data.

    The license-neutral, on-memory counterpart to the on-disk ``Scene`` /
    ``ZarrScene``: it wraps a list of
    :class:`flowtracks.trajectory.ParticleSnapshot` (lazy-imported, so this module
    stays importable without the GPL core) and exposes the duck-typed
    ``iter_frames`` / ``set_frame_range`` surface that
    :func:`fluid_velocity_analysis` and :class:`DualScene` already accept. One
    snapshot is one frame.
    """
    def __init__(self, snapshots):
        self._snapshots = list(snapshots)

    def set_frame_range(self, frame_range):
        """No-op: an in-memory scene has no frame window to restrict."""

    def iter_frames(self):
        return iter(self._snapshots)


def role_split_scene(pos, vel, solids_mask, trajid=None, time=0,
                     companion=None):
    """Split one point cloud into a tracers/particles ``DualScene`` by role.

    This is the "interchangeably" mechanism: the *same* points can play the
    *tracer* role (sampling the undisturbed fluid) or the *solid* role (the
    inertial / probe object). ``solids_mask`` (a boolean array of length ``n``)
    selects the solids -- the probe/particle role; its complement is the
    tracer pool. The two roles are disjoint, so a solid is never in the tracer
    pool and the companion exclusion is off by default (``companion=None``).
    "Interchangeably" is achieved simply by re-calling with a different mask.

    ``ArrayScene`` (and hence ``ParticleSnapshot``) is built lazily, so this
    stays importable without the GPL core. Returns a
    :class:`DualScene` over the two role subsets.
    """
    from flowtracks.trajectory import ParticleSnapshot

    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)
    mask = np.asarray(solids_mask, dtype=bool)
    if trajid is None:
        trajid = np.arange(pos.shape[0])
    trajid = np.asarray(trajid)

    def snapshot(idx):
        kw = dict(pos=pos[idx], velocity=vel[idx],
                  trajid=trajid[idx], time=time)
        if companion is not None:
            kw["companion"] = np.asarray(companion)[idx]
        return ParticleSnapshot(**kw)

    tracers = ArrayScene([snapshot(~mask)])
    particles = ArrayScene([snapshot(mask)])
    return DualScene(tracers, particles)


def fluid_velocity_analysis(tracers, particles, interp,
                            companion="companion", frame_range=None,
                            components=COMPONENTS, warn_empty=True,
                            *, mask_empty=False,
                            **attrs) -> xr.Dataset:
    """Analyse a dual scene: per-particle undisturbed fluid velocity + slip.

    ``tracers`` and ``particles`` are two coordinated scenes (a
    :class:`flowtracks.scene.Scene` or :class:`flowtracks.zarr_scene.ZarrScene`,
    or any object with ``iter_frames`` yielding snapshots in frame order).
    Frames are paired by frame number.

    The result is a self-describing Dataset:

    * dims ``("record", "component")`` with ``component`` = (x, y, z);
    * coords ``trajid`` and ``frame`` along ``record`` (one row per
      particle-presence event);
    * data vars ``fluid_vel`` (interpolated undisturbed fluid velocity) and
      ``rel_vel`` (the particle's slip through that fluid);
    * attrs recording the interpolation engine and anything in ``attrs``.

    Arguments
    ---------
    companion - property name holding each particle's companion trajectory id,
        auto-detected as the legacy did; pass ``None`` to disable the exclusion.
    frame_range - optional ``(first, last)`` applied to both scenes via
        ``set_frame_range`` (if supported).
    components - the 3-vector coordinate labels.
    mask_empty - use NaN for frames without tracers instead of legacy zeros.
    """
    if frame_range is not None:
        for scene in (tracers, particles):
            if hasattr(scene, "set_frame_range"):
                scene.set_frame_range(frame_range)

    trids, frames, fluid, rel = [], [], [], []
    for tframe, pframe in _paired_frames(tracers, particles):
        if len(pframe) == 0:
            continue
        comp = _resolve_companion(tframe, pframe, companion)
        fluid_v, rel_v = frame_fluid_velocity(
            tframe.pos(), tframe.velocity(),
            pframe.pos(), pframe.velocity(),
            interp, companions=comp, warn_empty=warn_empty)
        if mask_empty and len(tframe) == 0:
            fluid_v.fill(np.nan)
            rel_v.fill(np.nan)
        trids.append(np.asarray(pframe.trajid()))
        frames.append(np.full(len(pframe), pframe.time(), dtype=np.int64))
        fluid.append(fluid_v)
        rel.append(rel_v)

    out_attrs = {**_engine_attrs(interp), **attrs}

    if not trids:
        empty = np.zeros((0, 3), dtype=float)
        return xr.Dataset(
            {"fluid_vel": (("record", "component"), empty),
             "rel_vel": (("record", "component"), empty.copy())},
            coords={"trajid": ("record", np.empty((0,), dtype=np.int64)),
                    "frame": ("record", np.empty((0,), dtype=np.int64)),
                    "component": list(components)},
            attrs=out_attrs,
        )

    trajid = np.concatenate(trids).astype(np.int64)
    frame_arr = np.concatenate(frames).astype(np.int64)
    fluid_arr = np.concatenate(fluid, axis=0)
    rel_arr = np.concatenate(rel, axis=0)

    return xr.Dataset(
        {"fluid_vel": (("record", "component"), fluid_arr),
         "rel_vel": (("record", "component"), rel_arr)},
        coords={"trajid": ("record", trajid),
                "frame": ("record", frame_arr),
                "component": list(components)},
        attrs=out_attrs,
    )


def frame_velocity_gradient(tracer_pos, tracer_vel, particle_pos,
                            interp, companions=None, warn_empty=True):
    """Per-particle gradient du_i/dx_j of the interpolated fluid velocity, frame.

    Re-expression of the IDW engine's ``eulerian_jacobian``
    (:meth:`flowtracks.interpolation.InverseDistanceWeighter.eulerian_jacobian`)
    on bare arrays: it wraps the engine's own Jacobian (analytic for IDW,
    finite-difference for RBF/corrfun) so the GPL core stays the engine and this
    module only assembles. Returns an ``(m, 3, 3)`` array, ``[i, j]`` =
    ``du_i/dx_j`` (i = output component, j = spatial derivative). A frame with no
    tracers yields zeros, matching :func:`frame_fluid_velocity`.
    """
    tracer_pos = np.asarray(tracer_pos, dtype=float)
    particle_pos = np.asarray(particle_pos, dtype=float)
    m = particle_pos.shape[0]

    if tracer_pos.shape[0] == 0:
        if warn_empty:
            warnings.warn(
                "No tracers in frame; velocity gradient returned as zeros.")
        return np.zeros((m, 3, 3), dtype=float)

    comp = np.asarray(companions) if companions is not None else None
    interp.set_scene(tracer_pos, particle_pos, tracer_vel, comp)
    fluid_vel = interp.interpolate()
    jac = interp.eulerian_jacobian(local_interp=fluid_vel)
    return np.asarray(jac, dtype=float).reshape(m, 3, 3)


def _tensor_invariants(grad):
    """Divergence (trace) and vorticity (curl) of a ``(..., 3, 3)`` tensor.

    ``grad[..., i, j]`` is ``du_i/dx_j``; divergence is the trace, vorticity the
    curl of the velocity (a 3-vector stacked on the last axis).
    """
    div = np.trace(grad, axis1=-2, axis2=-1)
    vort = np.stack([
        grad[..., 2, 1] - grad[..., 1, 2],
        grad[..., 0, 2] - grad[..., 2, 0],
        grad[..., 1, 0] - grad[..., 0, 1],
    ], axis=-1)
    return div, vort


def velocity_gradient_analysis(tracers, particles, interp,
                               companion="companion", frame_range=None,
                               components=COMPONENTS, warn_empty=True,
                               **attrs) -> xr.Dataset:
    """Analyse a dual scene for the per-particle velocity gradient + invariants.

    The Lagrangian counterpart to :func:`fluid_velocity_analysis`: instead of the
    interpolated fluid velocity, it returns the velocity *gradient* a particle
    samples, plus its divergence and vorticity (the natural consumers of a
    gradient tensor). The two scenes are paired by frame number.

    The result is a self-describing Dataset:

    * ``grad`` on dims ``("record", "i", "j")`` -- ``du_i/dx_j``;
    * ``divergence`` on ``("record",)`` -- the trace;
    * ``vorticity`` on ``("record", "component")`` -- the curl vector;
    * coords ``trajid``/``frame`` along ``record`` and ``i``/``j``/``component``
      = (x, y, z); attrs from the interpolation engine and ``attrs``.
    """
    if frame_range is not None:
        for scene in (tracers, particles):
            if hasattr(scene, "set_frame_range"):
                scene.set_frame_range(frame_range)

    trids, frames, grads = [], [], []
    for tframe, pframe in _paired_frames(tracers, particles):
        if len(pframe) == 0:
            continue
        comp = _resolve_companion(tframe, pframe, companion)
        grad = frame_velocity_gradient(
            tframe.pos(), tframe.velocity(),
            pframe.pos(),
            interp, companions=comp, warn_empty=warn_empty)
        trids.append(np.asarray(pframe.trajid()))
        frames.append(np.full(len(pframe), pframe.time(), dtype=np.int64))
        grads.append(grad)

    out_attrs = {**_engine_attrs(interp), **attrs}
    comps = list(components)

    if not trids:
        return xr.Dataset(
            {"grad": (("record", "i", "j"), np.zeros((0, 3, 3))),
             "divergence": (("record",), np.zeros((0,))),
             "vorticity": (("record", "component"), np.zeros((0, 3)))},
            coords={"trajid": ("record", np.empty((0,), dtype=np.int64)),
                    "frame": ("record", np.empty((0,), dtype=np.int64)),
                    "i": comps, "j": comps, "component": comps},
            attrs=out_attrs,
        )

    trajid = np.concatenate(trids).astype(np.int64)
    frame_arr = np.concatenate(frames).astype(np.int64)
    grad_arr = np.concatenate(grads, axis=0)
    div, vort = _tensor_invariants(grad_arr)

    return xr.Dataset(
        {"grad": (("record", "i", "j"), grad_arr),
         "divergence": (("record",), div),
         "vorticity": (("record", "component"), vort)},
        coords={"trajid": ("record", trajid),
                "frame": ("record", frame_arr),
                "i": comps, "j": comps, "component": comps},
        attrs=out_attrs,
    )


def sensitivity_sweep(tracers, particles, configs, method="inv", param=None,
                      companion="companion", frame_range=None,
                      components=COMPONENTS, metric="std", **attrs) -> xr.Dataset:
    """Sweep the interpolation hyperparameters; report per-probe sensitivity.

    The natural "how sensitive is the analysis" question: run
    :func:`fluid_velocity_analysis` once per ``(num_neighbs, radius)`` config and
    stack the results on a new ``sweep`` dimension, then summarise each probe's
    sensitivity to the sweep with a *spread* variable.

    ``configs`` is an iterable of ``(num_neighbs, radius)`` tuples; pass
    ``None`` for the axis you are not sweeping (``radius`` takes precedence over
    ``num_neighbs`` when both are set, as in :func:`build_interpolant`). For a
    pure neighbour sweep use ``[(2, None), (4, None), ...]``; for a distance
    sweep, ``[(None, 0.001), (None, 0.002), ...]``.

    The result is a self-describing Dataset:

    * ``fluid_vel`` / ``rel_vel`` on dims ``("sweep", "record", "component")`` --
      the per-config recovery, so the sensitivity can be plotted directly;
    * ``fluid_vel_spread`` / ``rel_vel_spread`` on ``("record", "component")`` --
      the per-probe sensitivity, ``metric`` over the ``sweep`` axis
      (``"std"`` or ``"range"``), the headline number of the study;
    * coords ``num_neighbs`` / ``radius`` on ``sweep`` (NaN where that axis is
      not swept), plus the usual ``trajid``/``frame``/``component``;
    * attrs recording ``method`` and ``sweep_metric``.

    A config that finds no neighbours (e.g. a radius too small for a probe)
    leaves that probe's value NaN at that sweep point; the spread is computed
    with ``skipna`` so one unreliable config does not poison the summary.
    """
    configs = list(configs)
    if not configs:
        raise ValueError("Provide at least one sensitivity sweep configuration.")
    if metric not in {"std", "range"}:
        raise ValueError("Sensitivity metric must be 'std' or 'range'.")
    dss = []
    nn_arr = np.full(len(configs), np.nan, dtype="float64")
    r_arr = np.full(len(configs), np.nan, dtype="float64")

    for i, (nn, r) in enumerate(configs):
        interp = build_interpolant(method, num_neighbs=nn if r is None else None,
                                   radius=r, param=param)
        ds = fluid_velocity_analysis(
            tracers, particles, interp, companion=companion,
            frame_range=frame_range, components=components, warn_empty=False,
            mask_empty=True)
        dss.append(ds.assign_coords(sweep=i))
        if nn is not None:
            nn_arr[i] = nn
        if r is not None:
            r_arr[i] = r

    stacked = xr.concat(dss, dim="sweep")

    def _spread(var):
        if metric == "range":
            return var.max(dim="sweep", skipna=True) - var.min(dim="sweep", skipna=True)
        return var.std(dim="sweep", skipna=True)

    out = xr.Dataset(
        {"fluid_vel": stacked["fluid_vel"],
         "rel_vel": stacked["rel_vel"],
         "fluid_vel_spread": _spread(stacked["fluid_vel"]),
         "rel_vel_spread": _spread(stacked["rel_vel"])},
        coords={"num_neighbs": ("sweep", nn_arr),
                "radius": ("sweep", r_arr)},
        attrs={"method": method, "sweep_metric": metric, **attrs},
    )
    return out


def build_interpolant(method="inv", num_neighbs=None, radius=None,
                      param=None):
    """Build the GPL-core interpolation engine used by the analysis.

    Imported lazily so the BSD core of this module stays importable without the
    GPL core. ``method`` is one of ``'inv'`` (inverse-distance weighting),
    ``'rbf'`` (gaussian radial basis) or ``'corrfun'`` (correlation function,
    needs ``param`` as an NPZ filename).
    """
    from flowtracks.interpolation import interpolant

    if param is not None and method in {"inv", "rbf"}:
        param = float(param)
    return interpolant(method, num_neighbs, radius, param)


def save_dataset(ds: xr.Dataset, path) -> Path:
    """Save the analysis Dataset as NetCDF or chunked Zarr (the default).

    The per-particle output is not a regular grid, so no CF grid metadata is
    applied; the Dataset's own attrs (engine, units) travel with it.
    """
    from flowtracks.eulerian import NETCDF_SUFFIXES

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in NETCDF_SUFFIXES:
        ds.to_netcdf(path)
    else:
        ds.to_zarr(path, mode="w")
    return path


def run_recipe(recipe, base_dir="."):
    """Run the dual-scene analysis from a recipe *dict* (the workhorse of :func:`run`).

    Recipe keys (paths resolve relative to ``grid_dir``, default ``.``)::

        tracers:   tracers.zarr          # store, opened via open_scene
        particles: particles.zarr
        interp:    {method: inv, num_neighbs: 4, [radius: ..], [param: ..]}
        frame_range: [first, last]       # optional, applied to both scenes
        companion: companion             # optional property name; null disables
        output:    dual_analysis.zarr
        grid_dir:  .

    ``companion`` defaults to ``"companion"`` (auto-detect, as
    :func:`fluid_velocity_analysis` does); set it to ``null`` to disable. The
    result is saved via :func:`save_dataset` (Zarr unless ``output`` ends in
    ``.nc``).
    """
    base = Path(base_dir) / recipe.get("grid_dir", ".")

    dual = DualScene.from_paths(base / recipe["tracers"],
                                base / recipe["particles"])

    interp_cfg = dict(recipe.get("interp") or {})
    method = interp_cfg.pop("method", "inv")
    interp = build_interpolant(method, **interp_cfg)

    out = fluid_velocity_analysis(
        dual.tracers, dual.particles, interp,
        companion=recipe.get("companion", "companion"),
        frame_range=recipe.get("frame_range"),
        components=recipe.get("components", COMPONENTS),
    )

    out_path = base / recipe["output"]
    save_dataset(out, out_path)
    print(f"[dual_analysis] Saved {list(out.data_vars)} "
          f"({out.sizes.get('record', 0)} records) to {out_path}")
    return out_path


def run(recipe_path) -> Path:
    """Run the dual-scene analysis from a YAML recipe (new-track entry point).

    Loads ``recipe_path`` and delegates to :func:`run_recipe`. Mirrors
    :func:`flowtracks.eulerian.run` / :func:`flowtracks.phase_average.run` for
    the dual-scene capability. See :func:`run_recipe` for the recipe schema.
    """
    recipe = yaml.safe_load(Path(recipe_path).read_text())
    return run_recipe(recipe, Path(recipe_path).parent)


def main(argv=None):
    """CLI entry (``postptv-dual``): run a recipe, with optional overrides.

    ``--output`` and ``--method`` override the recipe so a single recipe can be
    pointed at different stores or engines without editing it.
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="postptv-dual",
        description="Run the dual-scene fluid-velocity analysis "
                    "from a YAML recipe.")
    parser.add_argument("recipe", help="YAML recipe (paths relative to its dir "
                                       "or its grid_dir).")
    parser.add_argument("--output", help="Override the recipe's output path.")
    parser.add_argument("--method", choices=["inv", "rbf", "corrfun"],
                        help="Override the recipe's interpolation method.")
    args = parser.parse_args(argv)

    recipe = yaml.safe_load(Path(args.recipe).read_text())
    if args.output:
        recipe["output"] = args.output
    if args.method:
        recipe.setdefault("interp", {})["method"] = args.method
    run_recipe(recipe, Path(args.recipe).parent)


if __name__ == "__main__":
    main()
