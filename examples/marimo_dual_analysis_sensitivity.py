# /// script
# dependencies = [
#     "marimo",
#     "numpy",
#     "plotly",
# ]
# requires-python = ">=3.11"
# ///
#
# Run inside the flowtracks environment (the demo imports the package):
#     uv run marimo run examples/marimo_dual_analysis_sensitivity.py

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import warnings

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go

    from flowtracks.dual_analysis import role_split_scene, sensitivity_sweep

    return go, mo, np, role_split_scene, sensitivity_sweep, warnings


@app.cell
def _(mo):
    mo.md("""
    # Dual-scene analysis — role swap & sensitivity sweep

    One point cloud, two roles: some points are the **tracers** that sample the
    undisturbed fluid, and a re-designatable subset are the **solids** (the
    probe objects — the inertial "solid spheres" of a two-phase flow). Move the
    *solids fraction* slider to swap points between the two roles and watch how
    the recovered fluid velocity, and its **sensitivity** to the interpolation
    hyperparameters, changes.

    The ground truth is analytic: the **potential flow of a uniform stream past
    a solid sphere**, so the recovered velocity can be checked against the exact
    field. Everything is `flowtracks.dual_analysis`: `role_split_scene` (the role
    swap) and `sensitivity_sweep` (the hyperparameter sweep + per-probe spread).
    """)
    return


@app.cell
def _(mo):
    grid = mo.ui.slider(start=3, stop=8, step=1, value=5,
                        label="Lattice per axis", show_value=True)
    obst = mo.ui.slider(start=0.1, stop=0.4, step=0.05, value=0.2,
                        label="Obstacle radius / box half-size", show_value=True)
    solids = mo.ui.slider(start=0.0, stop=0.6, step=0.05, value=0.3,
                          label="Solids fraction (re-designate tracers↔solids)",
                          show_value=True)
    nn_max = mo.ui.slider(start=2, stop=12, step=2, value=8,
                          label="Neighbours sweep up to", show_value=True)
    radius_max = mo.ui.slider(start=0.2, stop=1.0, step=0.1, value=0.6,
                              label="Radius sweep up to (box units)",
                              show_value=True)
    metric = mo.ui.radio(["std", "range"], "std",
                         label="Sensitivity metric")
    mo.vstack([grid, obst, solids, nn_max, radius_max, metric])
    return grid, metric, nn_max, obst, radius_max, solids


@app.cell
def _(grid, mo, np, obst):
    """Analytic potential flow of a uniform +x stream past a solid sphere.

    The lattice is sampled in the box shell ``a < r`` (outside the solid), so
    every point is in the physically valid region; ``vel`` is the exact field
    and ``spacing`` is the lattice spacing (used to size the radius sweep so its
    large end guarantees neighbour coverage).
    """
    _n = int(grid.value)
    _R = float(obst.value)
    _U = 1.0
    a = _R * 0.5  # box half-size is 0.5, so the obstacle radius in box units

    _ax = np.linspace(-0.5, 0.5, _n)
    _gx, _gy, _gz = np.meshgrid(_ax, _ax, _ax, indexing="ij")
    pos = np.column_stack([_gx.ravel(), _gy.ravel(), _gz.ravel()])
    _r = np.linalg.norm(pos, axis=1)
    _keep = _r > a
    pos = pos[_keep]
    _r = _r[_keep]

    _r2 = _r ** 2
    _f = (a ** 3) / (2.0 * _r2 ** 1.5)  # a^3 / (2 r^3)
    _ux = _U * (1.0 + _f * (1.0 - 3.0 * pos[:, 0] ** 2 / _r2))
    _uy = _U * (_f * (-3.0 * pos[:, 0] * pos[:, 1] / _r2))
    _uz = _U * (_f * (-3.0 * pos[:, 0] * pos[:, 2] / _r2))
    vel = np.column_stack([_ux, _uy, _uz])
    spacing = 1.0 / (_n - 1)  # lattice spacing, in box units
    return a, pos, spacing, vel


@app.cell
def _(a, mo, np, pos, solids):
    """Role mask: the inner shell (closest to the obstacle) is the solids pool.

    Those points sit where the field changes fastest, so the sensitivity signal
    is strongest there. The slider re-designates how many of them are solids;
    the rest stay tracers.
    """
    _n = int(np.round(float(solids.value) * len(pos)))
    order = np.argsort(np.linalg.norm(pos, axis=1))  # closest-to-obstacle first
    mask = np.zeros(len(pos), dtype=bool)
    mask[order[:_n]] = True
    mo.md(f"**{int(mask.sum())} solids** / **{int((~mask).sum())} tracers** "
          f"of {len(pos)} points (obstacle radius {a:.3f}).")
    return mask


@app.cell
def _(metric, nn_max, np, pos, radius_max, mask, role_split_scene,
      sensitivity_sweep, spacing, vel, warnings):
    """Build the role-swapped dual scene and run the two sensitivity sweeps.

    ``inv`` (inverse-distance weighting) is the standard, robust engine for the
    undisturbed-fluid-velocity recovery; ``sensitivity_sweep`` also accepts
    ``method="rbf"``/``"corrfun"`` for real data. The radius sweep is sized from
    the lattice spacing so its large end guarantees neighbour coverage.
    """
    dual = role_split_scene(pos, vel, mask)
    nn_configs = [(int(nn), None) for nn in range(2, int(nn_max.value) + 1, 2)]
    # radius sweep from a sub-coverage radius (probes with no neighbour in range
    # read NaN -- the "undefined" signal) up to radius_max, monotonic in x.
    radii = [round(float(x), 4) for x in
             np.linspace(spacing * 0.5, float(radius_max.value), 5)]
    r_configs = [(None, rr) for rr in radii]

    # a radius smaller than a probe's nearest-neighbour distance leaves it with
    # no neighbours -> NaN (the "undefined" signal); skipna handles it, so the
    # benign numpy warnings are suppressed here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds_nn = sensitivity_sweep(dual.tracers, dual.particles, nn_configs,
                                  method="inv", companion=None,
                                  metric=metric.value)
        ds_r = sensitivity_sweep(dual.tracers, dual.particles, r_configs,
                                 method="inv", companion=None,
                                 metric=metric.value)
    return ds_nn, ds_r


@app.cell
def _(a, go, mask, np, pos):
    """3D scene: tracers as points, solids as spheres, the obstacle as a shell."""
    theta = np.linspace(0, 2 * np.pi, 30)
    phi = np.linspace(0, np.pi, 15)
    th, ph = np.meshgrid(theta, phi)
    fig_scene = go.Figure()
    fig_scene.add_trace(go.Surface(
        x=a * np.sin(ph) * np.cos(th),
        y=a * np.sin(ph) * np.sin(th),
        z=a * np.cos(ph),
        opacity=0.15, colorscale="Gray", showscale=False,
        showlegend=False, hoverinfo="skip", name="obstacle"))
    fig_scene.add_trace(go.Scatter3d(
        x=pos[~mask, 0], y=pos[~mask, 1], z=pos[~mask, 2],
        mode="markers", marker=dict(size=2, color="steelblue", opacity=0.7),
        name="tracers"))
    fig_scene.add_trace(go.Scatter3d(
        x=pos[mask, 0], y=pos[mask, 1], z=pos[mask, 2],
        mode="markers", marker=dict(size=6, color="red", symbol="square"),
        name="solids (probes)"))
    fig_scene.update_layout(
        scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z",
                   aspectmode="data"),
        title=f"Role-swap scene — {int(mask.sum())} solids, "
              f"{int((~mask).sum())} tracers, obstacle r={a:.3f}",
        height=600, margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig_scene


@app.cell
def _(ds_nn, go, np, warnings):
    """Sensitivity to the neighbour count: recovered |fluid_vel| vs num_neighbs.

    Lines are the five most-sensitive probes (highest per-probe spread across the
    sweep); the dotted line is the field mean. A line that flattens out has
    converged; a probe left undefined (no neighbour in range) shows a gap.
    """
    _x = np.nan_to_num(ds_nn["num_neighbs"].values, nan=0.0)
    _speed = np.linalg.norm(ds_nn["fluid_vel"].values, axis=2)  # (sweep, record)
    _spread = np.linalg.norm(ds_nn["fluid_vel_spread"].values, axis=1)
    _top = np.argsort(_spread)[::-1][:5]
    with warnings.catch_warnings():
        # a sweep point with no neighbour in range is all-NaN -> "undefined"; the
        # field mean there is simply NaN (a gap), so silence numpy's pedantry.
        warnings.simplefilter("ignore")
        _field_mean = np.nanmean(_speed, axis=1)
    fig_nn = go.Figure()
    for _j in _top:
        fig_nn.add_trace(go.Scatter(
            x=_x, y=_speed[:, _j], mode="lines+markers", connectgaps=False,
            name=f"probe {int(ds_nn['trajid'].values[_j])}"))
    fig_nn.add_trace(go.Scatter(
        x=_x, y=_field_mean, mode="lines",
        line=dict(dash="dot"), name="field mean"))
    fig_nn.update_layout(
        title=f"Sensitivity to the number of neighbours "
              f"({ds_nn.attrs['sweep_metric']} spread across sweep)",
        xaxis_title="num_neighbs", yaxis_title="recovered |fluid_vel|",
        height=400, margin=dict(l=40, r=10, t=40, b=40))
    return fig_nn


@app.cell
def _(ds_r, go, np, warnings):
    """Sensitivity to the search distance: recovered |fluid_vel| vs radius.

    Same as the neighbour plot, but the x-axis is the search radius; small radii
    leave some probes undefined (a gap) until they find a neighbour.
    """
    _x = ds_r["radius"].values
    _speed = np.linalg.norm(ds_r["fluid_vel"].values, axis=2)  # (sweep, record)
    _spread = np.linalg.norm(ds_r["fluid_vel_spread"].values, axis=1)
    _top = np.argsort(_spread)[::-1][:5]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _field_mean = np.nanmean(_speed, axis=1)
    fig_r = go.Figure()
    for _j in _top:
        fig_r.add_trace(go.Scatter(
            x=_x, y=_speed[:, _j], mode="lines+markers", connectgaps=False,
            name=f"probe {int(ds_r['trajid'].values[_j])}"))
    fig_r.add_trace(go.Scatter(
        x=_x, y=_field_mean, mode="lines",
        line=dict(dash="dot"), name="field mean"))
    fig_r.update_layout(
        title=f"Sensitivity to the search distance "
              f"({ds_r.attrs['sweep_metric']} spread across sweep)",
        xaxis_title="radius [box units]", yaxis_title="recovered |fluid_vel|",
        height=400, margin=dict(l=40, r=10, t=40, b=40))
    return fig_r


@app.cell
def _(ds_nn, go, np, vel):
    """Recovery: recovered |fluid_vel| at the solids vs the exact field."""
    last = int(ds_nn.sizes["sweep"] - 1)
    recovered = np.linalg.norm(ds_nn["fluid_vel"].isel(sweep=last).values,
                               axis=1)
    trajids = ds_nn["trajid"].values  # original point index of each solid
    true_at = np.linalg.norm(vel[trajids], axis=1)
    nn_at_last = int(ds_nn["num_neighbs"].isel(sweep=last).values)
    fig_recovery = go.Figure()
    fig_recovery.add_trace(go.Scatter(
        x=true_at, y=recovered, mode="markers",
        marker=dict(color=recovered, colorscale="Viridis", size=6,
                    showscale=True, colorbar=dict(title="|recovered|")),
        name=f"recovered @ {nn_at_last} nn"))
    fig_recovery.add_hline(y=0, line_dash="dash", line_color="gray")
    fig_recovery.add_trace(go.Scatter(
        x=np.array([true_at.min(), true_at.max()]),
        y=np.array([true_at.min(), true_at.max()]),
        mode="lines", line=dict(color="gray", dash="dash"),
        showlegend=False, name="identity"))
    fig_recovery.update_layout(
        title="Recovered vs true speed at the solids (finest-neighbour point)",
        xaxis_title="true |u|", yaxis_title="recovered |u|",
        height=400, margin=dict(l=40, r=10, t=40, b=40),
    )
    return fig_recovery


@app.cell
def _(mo):
    mo.md("""
    ## Reading the sensitivity

    * **Role swap** (solids fraction) re-designates the inner-shell points
      between the tracer and solid roles; the recovered field and its
      sensitivity move with it.
    * **Neighbours** and **radius** are the two hyperparameters the analysis
      depends on. The per-probe *spread* (std or range of the recovered
      velocity across the sweep) is the headline sensitivity: a high spread at a
      probe means its local fluid velocity is **not yet converged** with respect
      to that parameter, and the curves shrink as the search grows — a too-small
      radius simply reads "undefined" (no neighbour in range).
    * **Recovery** (the recovered-vs-true scatter) is a *coarse* sanity check,
      not a promise. The probes are the high-gradient inner shell mixed with the
      easy outer flow, so the single correlation number need not improve as the
      grid is refined -- it is genuinely non-monotone. Read the recovery
      per-probe, not as one figure.
    """)
    return


if __name__ == "__main__":
    app.run()
