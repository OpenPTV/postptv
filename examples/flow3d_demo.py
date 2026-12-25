"""An invented swirling flow in the 3D window. Press m to start and stop a film."""

import numpy as np
import xarray as xr

from flowtracks.flow3d import view
from flowtracks.writers import write_eulerian_series

x = y = np.linspace(-0.012, 0.012, 25)  # metres
z = np.linspace(-0.02, 0.02, 41)
phase = np.arange(4)
P, X, Y, Z = np.meshgrid(phase, x, y, z, indexing="ij")
r = np.hypot(X, Y) / 0.01
strength = 1 + 0.5 * np.sin(2 * np.pi * P / 4)


def field(values, units):
    """Data only inside a tube; NaN means no data."""
    return ("phase", "x", "y", "z"), np.where(r < 1, values, np.nan), {"units": units}


ds = xr.Dataset(
    {
        "u_ins_mean": field(-60 * Y * strength, "m s-1"),
        "v_ins_mean": field(60 * X * strength, "m s-1"),
        "w_ins_mean": field((1 - r**2) * strength, "m s-1"),
        "TKE": field(50 * r**2 * (1 - r**2) * strength, "J m-3"),
    },
    coords={"phase": phase, "x": x, "y": y, "z": z},
)
write_eulerian_series(ds, "flow3d_demo", keep_nan=True)

if __name__ == "__main__":
    view("flow3d_demo")
