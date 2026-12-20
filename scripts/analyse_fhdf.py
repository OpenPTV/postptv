#! /usr/bin/python
# -*- coding: utf-8 -*-
"""
Run a dual-scene (tracer/inertial-particle) analysis on two FHDF files.

New-track entry point: the analysis is the xarray re-expression in
``flowtracks.dual_analysis`` (per-particle undisturbed fluid velocity and slip,
optionally the velocity gradient and its invariants). The legacy
``flowtracks.analysis.analysis`` / ``FluidVelocitiesAnalyser`` imperative path
has been retired in favour of this. The INI configuration is still read via
``read_dual_scene`` (two coordinated ``Scene`` backends + frame range); only
the analysis and output changed.

Created on Sun Aug 10 17:22:04 2014

@author: yosef, alex
"""

if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from flowtracks.dual_analysis import (
        build_interpolant,
        fluid_velocity_analysis,
        save_dataset,
        velocity_gradient_analysis,
    )
    from flowtracks.scene import read_dual_scene

    parser = argparse.ArgumentParser(
        description="Analyse a dual scene of tracers + inertial particles "
                    "(flowtracks.dual_analysis).")
    parser.add_argument('config', help="INI configuration file (read_dual_scene).")
    parser.add_argument('output',
        help="Output path for the analysis Dataset (Zarr or .nc/.nc4/.netcdf).")
    parser.add_argument("--method", choices=['inv', 'rbf', 'corrfun'],
        default='inv', help="Interpolation method (inv, rbf, corrfun).")
    parser.add_argument("--neighbs", type=int,
        help="Number of closest neighbours from which to interpolate.",
        default=4)
    parser.add_argument('--param', '-p',
        help="Interpolation adjustment parameter: inverse power (inv), "
             "epsilon (rbf), NPZ filename (corrfun).")
    parser.add_argument("--gradient", action='store_true',
        help="Also output the per-particle velocity gradient + invariants "
             "(gradient, divergence, vorticity).")
    args = parser.parse_args()

    interp = build_interpolant(args.method, args.neighbs, param=args.param)
    scene = read_dual_scene(args.config)
    tracers, particles = scene.get_tracers(), scene.get_particles()
    frame_range = scene.get_range()

    ds = fluid_velocity_analysis(tracers, particles, interp,
                                 frame_range=frame_range)
    save_dataset(ds, args.output)
    print(f"[analyse_fhdf] Saved {list(ds.data_vars)} "
          f"({ds.sizes.get('record', 0)} records) to {args.output}")

    if args.gradient:
        output = Path(args.output)
        grad_path = output.with_name(f"{output.stem}_gradient{output.suffix}")
        gd = velocity_gradient_analysis(tracers, particles, interp,
                                        frame_range=frame_range)
        save_dataset(gd, grad_path)
        print(f"[analyse_fhdf] Saved {list(gd.data_vars)} "
              f"to {grad_path}")
